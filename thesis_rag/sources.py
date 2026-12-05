"""Source-only projection, bounded snapshot selection and reversible chunks."""

import hashlib
import heapq
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


STOPWORDS = frozenset("the and for are was were with from that this what which how does did has have had its into when where why who can should would could about each their there these those than then also according between under over current requested used use all any per please".split())
WORD = re.compile(r"\w+", re.UNICODE)
HEADING = re.compile(r"^\s*(?:#{1,6}\s+|h[1-6]\.\s+)(.+?)\s*$", re.MULTILINE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def query_tokens(text, minimum_length=3):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return set(token for token in WORD.findall(normalized) if len(token) >= minimum_length and token not in STOPWORDS)


def runtime_questions(path, question_ids):
    """Discard evaluation fields at the boundary of the released question file."""
    projected = {}
    for row in read_jsonl(path):
        question_id = row["question_id"]
        if question_id in question_ids:
            if question_id in projected:
                raise ValueError("duplicate question identity")
            projected[question_id] = {"question_id": question_id, "question": row["question"], "history": row.get("history", [])}
    if set(projected) != set(question_ids):
        raise ValueError("requested questions are missing")
    return [projected[question_id] for question_id in question_ids]


def artifact_directory(root, config, kind):
    if kind not in ("corpus", "indexes"):
        raise ValueError("unsupported T2 artifact kind")
    family = config.get("artifact_family", "t2")
    if family not in ("t2", "t3", "final"):
        raise ValueError("invalid artifact family")
    if family == "final" and (config.get("corpus_variant") != "study-001" or config.get("final_approval", {}).get("approver") != "local-owner"):
        raise ValueError("final artifacts require the exact approved final namespace")
    base = Path(root) / kind / family
    variant = config.get("corpus_variant")
    if variant:
        if not re.fullmatch(r"[a-z0-9-]+", variant):
            raise ValueError("invalid corpus variant")
        return base / variant
    return base


def materialize_sources(archive, selected):
    records = []
    for path in sorted(selected):
        if not path.endswith(".txt") or ".." in PurePosixPath(path).parts or PurePosixPath(path).is_absolute():
            raise ValueError("invalid source selection path")
        raw = archive.read(path)
        text = raw.decode("utf-8")
        source_hash = digest(raw)
        source_id = digest(path.encode() + b"\0" + bytes.fromhex(source_hash))
        title = next((line.strip() for line in text.splitlines() if line.strip()), "")[:256]
        records.append({
            "source_id": source_id,
            "archive_path": path,
            "sha256": source_hash,
            "source_type": path.split("/")[0],
            "title": title,
            "text": text,
            "derived": False,
        })
    return records


def offer(heap, item, limit):
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def select_snapshot(archive_path, questions, selection, candidate_plan=None):
    """Select using public question text and source bytes, with stable ties."""
    query_sets = [query_tokens(row["question"], selection["minimum_query_token_length"]) for row in questions]
    vocabulary = set().union(*query_sets)
    query_heaps = [[] for _ in questions]
    sample_heap = []
    inspected = 0
    with zipfile.ZipFile(archive_path) as archive:
        if candidate_plan is not None:
            selected = candidate_plan["source_paths"]
            if len(selected) != len(set(selected)) or len(selected) > selection["max_documents"]:
                raise ValueError("candidate source count is invalid")
            records = materialize_sources(archive, selected)
            return records, {
                "selected_sources": len(records),
                "selection": selection,
                "question_text_hashes": {row["question_id"]: digest(row["question"].encode()) for row in questions},
                "gold_fields_used": [],
            }
        for info in archive.infolist():
            path = info.filename
            if not path.endswith(".txt"):
                continue
            if ".." in PurePosixPath(path).parts or PurePosixPath(path).is_absolute():
                raise ValueError("unsafe archive member")
            path_hash = int(digest(path.encode()), 16)
            offer(sample_heap, (-path_hash, path), selection["hash_sample"])
            text = archive.read(info).decode("utf-8")
            matched = set(WORD.findall(unicodedata.normalize("NFKC", text).casefold())) & vocabulary
            for terms, heap in zip(query_sets, query_heaps):
                score = len(matched & terms)
                if score:
                    offer(heap, (score, -path_hash, path), selection["per_question"])
            inspected += 1
            if inspected % 100000 == 0:
                print(json.dumps({"stage": "source_scan", "documents": inspected}), flush=True)
        selected = {item[-1] for heap in query_heaps for item in heap}
        selected.update(item[-1] for item in sample_heap)
        if len(selected) > selection["max_documents"]:
            raise ValueError("document allowance exceeded")
        records = materialize_sources(archive, selected)
    return records, {
        "inspected_sources": inspected,
        "selected_sources": len(records),
        "selection": selection,
        "question_text_hashes": {row["question_id"]: digest(row["question"].encode()) for row in questions},
        "gold_fields_used": [],
    }


def section_before(text, offset):
    headings = [match.group(1) for match in HEADING.finditer(text[:offset])]
    return headings[-1] if headings else ""


def make_chunks(sources, tokenizer, settings):
    chunks = []
    for source in sources:
        text = source["text"]
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        offsets = encoded["offset_mapping"]
        step = settings["body_tokens"] - settings["overlap_tokens"]
        if step <= 0:
            raise ValueError("chunk overlap must be smaller than its body")
        for token_start in range(0, len(offsets), step):
            token_end = min(token_start + settings["body_tokens"], len(offsets))
            start, end = offsets[token_start][0], offsets[token_end - 1][1]
            body = text[start:end]
            section = section_before(text, start)
            prefix = f"Source type: {source['source_type']}\nTitle: {source['title']}\nSection: {section}\n"
            for representation in ("flat", "structured"):
                rendered = HEADING.sub(lambda match: match.group(1), body) if representation == "flat" else prefix + body
                token_count = len(tokenizer.encode(rendered, add_special_tokens=True))
                if token_count > settings["embedding_max_tokens"]:
                    # Shorten metadata only. The original body is always retained.
                    prefix = f"Source type: {source['source_type']}\n"
                    rendered = prefix + body if representation == "structured" else rendered
                    token_count = len(tokenizer.encode(rendered, add_special_tokens=True))
                if token_count > settings["embedding_max_tokens"]:
                    raise ValueError("embedding input exceeds its declared budget")
                identity = f"{source['source_id']}:{start}:{end}:{representation}"
                chunks.append({
                    "chunk_id": digest(identity.encode()),
                    "source_id": source["source_id"],
                    "archive_path": source["archive_path"],
                    "source_sha256": source["sha256"],
                    "start": start,
                    "end": end,
                    "body_sha256": digest(body.encode()),
                    "representation": representation,
                    "text": rendered,
                    "embedding_tokens": token_count,
                    "derived": source.get("derived", False),
                })
            if token_end == len(offsets):
                break
    return chunks


def validate_spans(sources, chunks):
    by_id = {row["source_id"]: row for row in sources}
    source_hashes = {}
    for chunk in chunks:
        source = by_id[chunk["source_id"]]
        body = source["text"][chunk["start"]:chunk["end"]]
        if digest(body.encode()) != chunk["body_sha256"]:
            raise ValueError("chunk source offset mismatch")
        if chunk["source_id"] not in source_hashes:
            source_hashes[chunk["source_id"]] = digest(source["text"].encode())
        if source_hashes[chunk["source_id"]] != chunk["source_sha256"]:
            raise ValueError("source byte hash mismatch")
    flat = {(row["source_id"], row["start"], row["end"]) for row in chunks if row["representation"] == "flat"}
    structured = {(row["source_id"], row["start"], row["end"]) for row in chunks if row["representation"] == "structured"}
    if flat != structured:
        raise ValueError("representation coverage mismatch")
    return len(chunks)


def diagnose_selection(archive_path, questions, selection):
    """Compare source-only selection rules without reference or inference inputs."""
    import numpy as np

    terms = sorted(set().union(*(query_tokens(row["question"]) for row in questions)))
    term_positions = {term: index for index, term in enumerate(terms)}
    query_positions = [[term_positions[term] for term in sorted(query_tokens(row["question"]))] for row in questions]
    paths = []
    types = []
    sample_heap = []
    with zipfile.ZipFile(archive_path) as archive:
        infos = [info for info in archive.infolist() if info.filename.endswith(".txt")]
        frequencies = np.zeros((len(infos), len(terms)), dtype=np.uint16)
        lengths = np.zeros(len(infos), dtype=np.uint32)
        for index, info in enumerate(infos):
            text = archive.read(info).decode("utf-8")
            words = WORD.findall(unicodedata.normalize("NFKC", text).casefold())
            counts = Counter(words)
            lengths[index] = len(words)
            for term in counts.keys() & term_positions.keys():
                frequencies[index, term_positions[term]] = min(counts[term], 65535)
            paths.append(info.filename)
            types.append(info.filename.split("/")[0])
            offer(sample_heap, (-int(digest(info.filename.encode()), 16), info.filename), selection["hash_sample"])
            if (index + 1) % 100000 == 0:
                print(json.dumps({"stage": "selection_diagnostic", "documents": index + 1}), flush=True)
    count = len(paths)
    df = (frequencies > 0).sum(axis=0)
    idf = np.log(1 + (count - df + 0.5) / (df + 0.5))
    average_length = float(lengths.mean())
    length_scale = 1.5 * (0.25 + 0.75 * lengths.astype(np.float64) / average_length)
    path_hashes = [digest(path.encode()) for path in paths]
    sample = {row[-1] for row in sample_heap}
    plans = {}
    source_types = sorted(set(types))
    type_positions = {kind: np.array([index for index, value in enumerate(types) if value == kind]) for kind in source_types}
    for limit in (32, 64, 128):
        plans[f"bm25-{limit}"] = set(sample)
        plans[f"length-normalized-{limit}"] = set(sample)
    plans["bm25-type-diversity"] = set(sample)
    for positions in query_positions:
        tf = frequencies[:, positions].astype(np.float64)
        scores = (idf[positions] * tf * 2.5 / (tf + length_scale[:, None])).sum(axis=1)
        overlap = (tf > 0).sum(axis=1)
        normalized = overlap / np.sqrt(np.maximum(lengths, 1))
        ranked = np.lexsort((np.array(path_hashes), -scores))
        normalized_ranked = np.lexsort((np.array(path_hashes), -normalized))
        for limit in (32, 64, 128):
            plans[f"bm25-{limit}"].update(paths[index] for index in ranked[:limit] if scores[index] > 0)
            plans[f"length-normalized-{limit}"].update(paths[index] for index in normalized_ranked[:limit] if normalized[index] > 0)
        diversified = set(ranked[:32])
        for indices in type_positions.values():
            order = np.lexsort((np.array(path_hashes)[indices], -scores[indices]))
            diversified.update(indices[order[:8]])
        # Eight per source type plus the top 32 stays below the approved 128 ceiling.
        if len(diversified) > 128:
            raise ValueError("diagnostic candidate allowance exceeded")
        plans["bm25-type-diversity"].update(paths[index] for index in diversified if scores[index] > 0)
    return {
        "scope": "Source-only development selector diagnostic; no generation",
        "documents_scanned": count,
        "query_terms": len(terms),
        "average_source_words": average_length,
        "hash_sample": selection["hash_sample"],
        "plans": {name: {"documents": len(selected), "source_paths": sorted(selected)} for name, selected in plans.items()},
    }
