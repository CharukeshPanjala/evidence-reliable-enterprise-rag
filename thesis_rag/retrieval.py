"""Deterministic dense and hybrid retrieval over a fixed source snapshot."""

import json
import heapq
import operator
import re
import time
from pathlib import Path

from thesis_rag.sources import WORD, HEADING, section_before, artifact_directory, read_jsonl, write_json, query_tokens, digest


QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def question_facets(question, contextual=False):
    """Deterministic query-only views; never consult source IDs or reference text."""
    cleaned = re.sub(r"\([^)]*\)", " ", question)
    parts = [p.strip(" ,:?.\n") for p in re.split(r"\band\b|[;?]", cleaned, flags=re.IGNORECASE)]
    segments = []
    for part in parts:
        if not query_tokens(part):
            continue
        if len(query_tokens(part)) < 3 and segments:
            segments[-1] += " and " + part
        else:
            segments.append(part)
    views = [question]
    for segment in segments:
        if len(query_tokens(segment)) >= 3 and segment.casefold() not in {v.casefold() for v in views}:
            views.append(segment)
    if contextual:
        words=WORD.findall(cleaned)
        anchors=list(dict.fromkeys(w for i,w in enumerate(words) if i and (w.isupper() or w[:1].isupper()) and w.casefold() in query_tokens(question)))
        if anchors:
            for segment in reversed(segments):
                view=' '.join(anchors)+' '+segment
                if len(query_tokens(segment))>=3 and view.casefold() not in {v.casefold() for v in views}:
                    views.append(view)
    return views[:5]


def document_pool(ranking, rows, limit, max_per_source=2):
    """Pool two best rank contributions per source; permit multiple useful spans."""
    if limit < 1 or max_per_source < 1:
        raise ValueError("positive selection limits required")
    groups = {}
    for rank, index in enumerate(ranking, 1):
        groups.setdefault(rows[index]['source_id'], []).append((rank, index))
    order = sorted(groups, key=lambda key: (-sum(1/(60+r) for r,_ in groups[key][:2]), key))
    # Three sources can jointly contribute at k=5; a known answer source is never inserted.
    primary = order[:min(limit, 3)]
    selected=[]
    for round_number in range(max_per_source):
        for source in primary:
            entries=groups[source]
            if round_number < len(entries):
                selected.append(entries[round_number][1])
                if len(selected)==limit:return selected
    for source in order[len(primary):]:
        for _,index in groups[source][:max_per_source]:
            selected.append(index)
            if len(selected)==limit:return selected
    return selected


def expand_context(selected, chunks, sources, neighbor_chunks=1):
    """Add contiguous neighboring source bytes after ranking, retaining parent IDs."""
    by_source={s['source_id']:s for s in sources}
    positions={}
    for c in chunks:
        positions.setdefault((c['source_id'],c['representation']),[]).append(c)
    for values in positions.values():values.sort(key=lambda c:(c['start'],c['end']))
    result=[]
    for passage in selected:
        values=positions[(passage['source_id'],passage['representation'])]
        at=next(i for i,c in enumerate(values) if c['chunk_id']==passage['chunk_id'])
        neighbors=values[max(0,at-neighbor_chunks):at+neighbor_chunks+1]
        start=min(c['start'] for c in neighbors);end=max(c['end'] for c in neighbors)
        source=by_source[passage['source_id']]
        body=source['text'][start:end]
        prefix=f"Source type: {source['source_type']}\nTitle: {source['title']}\nSection: {section_before(source['text'],start)}\n" if passage['representation']=='structured' else ''
        rendered=prefix+body if prefix else HEADING.sub(lambda m:m.group(1),body)
        expanded=dict(passage,start=start,end=end,text=rendered,body_sha256=digest(body.encode()),
            retrieval_parent_chunk_ids=[passage['chunk_id']],
            retrieval_parent_embedding_tokens=passage.get('embedding_tokens'),
            chunk_id=digest(f"{passage['source_id']}:{start}:{end}:{passage['representation']}:expanded".encode()),
            expansion_scope='post-retrieval contiguous source context; vector/rank belongs to parent chunk')
        expanded.pop('embedding_tokens',None)
        overlapping=next((p for p in result if p['source_id']==expanded['source_id'] and p['representation']==expanded['representation'] and p['start']<=end and start<=p['end']),None)
        if overlapping:
            lo=min(start,overlapping['start']);hi=max(end,overlapping['end'])
            prefix=f"Source type: {source['source_type']}\nTitle: {source['title']}\nSection: {section_before(source['text'],lo)}\n" if passage['representation']=='structured' else ''
            body=source['text'][lo:hi]
            rendered=prefix+body if prefix else HEADING.sub(lambda m:m.group(1),body)
            overlapping.update(start=lo,end=hi,text=rendered,body_sha256=digest(body.encode()),
                chunk_id=digest(f"{passage['source_id']}:{lo}:{hi}:{passage['representation']}:expanded".encode()))
            overlapping['retrieval_parent_chunk_ids'].append(passage['chunk_id'])
        else:result.append(expanded)
    return [dict(p,citation_id=f'S{i}') for i,p in enumerate(result,1)]


def embed(texts, model_path, batch_size=16):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(17)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False).to(device).eval()
    outputs = []
    peak_driver_bytes = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(batch, padding=True, truncation=False, return_tensors="pt").to(device)
            if inputs["input_ids"].shape[1] > 512:
                raise ValueError("embedding input overflow")
            vectors = model(**inputs).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            outputs.append(vectors.cpu().numpy().astype(np.float32))
            if device == "mps":
                torch.mps.synchronize()
                peak_driver_bytes = max(peak_driver_bytes, torch.mps.driver_allocated_memory())
                del inputs, vectors
                torch.mps.empty_cache()
            if start % 512 == 0:
                print(json.dumps({
                    "stage": "embedding",
                    "completed": start + len(batch),
                    "total": len(texts),
                    "device": device,
                    "peak_driver_bytes": peak_driver_bytes,
                }), flush=True)
    return np.concatenate(outputs), {
        "seconds": time.perf_counter() - started,
        "device": device,
        "batch_size": batch_size,
        "dimension": int(outputs[0].shape[1]),
        "pooling": "normalized_cls",
        "query_instruction": QUERY_INSTRUCTION,
        "sampled_peak_driver_bytes": peak_driver_bytes,
    }


def build_index(root, config, snapshot="clean"):
    import numpy as np

    root = Path(root)
    corpus = artifact_directory(root, config, "corpus")
    target = artifact_directory(root, config, "indexes")
    if snapshot != "clean":
        corpus = corpus / snapshot
        target = target / snapshot
    chunks = read_jsonl(corpus / "chunks.jsonl")
    questions = read_jsonl(corpus / "questions.runtime.jsonl")
    texts = [row["text"] for row in chunks]
    texts.extend(QUERY_INSTRUCTION + row["question"] for row in questions)
    query_views=[]
    if config['retrieval'].get('query_policy') in ('facets-v1','facets-v2-context'):
        query_views=[{'question_id':q['question_id'],'views':question_facets(q['question'],config['retrieval']['query_policy']=='facets-v2-context')} for q in questions]
        texts.extend(QUERY_INSTRUCTION+view for row in query_views for view in row['views'])
    vectors, measurements = embed(texts, root / "models/t2/embedding", config["retrieval"]["batch_size"])
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "passage-vectors.npy", vectors[:len(chunks)], allow_pickle=False)
    np.save(target / "query-vectors.npy", vectors[len(chunks):len(chunks)+len(questions)], allow_pickle=False)
    if query_views:
        np.save(target/'facet-vectors.npy',vectors[len(chunks)+len(questions):],allow_pickle=False)
        write_json(target/'query-views.json',query_views)
    write_json(target / "manifest.json", {
        "chunk_ids": [row["chunk_id"] for row in chunks],
        "question_ids": [row["question_id"] for row in questions],
        "measurements": measurements,
        "settings": config["retrieval"],
        "model": config["models"]["embedding"],
    })
    return measurements


def stable_ranks(scores, rows, limit):
    limit = operator.index(limit)
    if limit < 0:
        limit = max(0, len(rows) + limit)
    return heapq.nsmallest(limit, range(len(rows)), key=lambda index: (-float(scores[index]), rows[index]["chunk_id"]))


def fuse_ranks(dense_ranks, lexical_ranks, constant):
    scores = {}
    for ranking in (dense_ranks, lexical_ranks):
        for rank, index in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (constant + rank)
    return scores


def select_candidates(ranking, rows, limit, policy="ranked", max_per_source=2):
    """Select indices without altering scores, source identity or candidate ranks."""
    if limit < 1 or max_per_source < 1:
        raise ValueError("selection limits must be positive")
    if policy == "ranked":
        return list(ranking[:limit])
    if policy == "document_pool":
        return document_pool(ranking,rows,limit,max_per_source)
    if policy != "source_first":
        raise ValueError("unknown selection policy")
    selected, seen_chunks, counts = [], set(), {}
    for unique_sources in (True, False):
        for index in ranking:
            row = rows[index]
            source = row["source_id"]
            count = counts.get(source, 0)
            if row["chunk_id"] in seen_chunks or count >= (1 if unique_sources else max_per_source):
                continue
            selected.append(index)
            seen_chunks.add(row["chunk_id"])
            counts[source] = count + 1
            if len(selected) == limit:
                return selected
    return selected


def retrieve_all(root, config, snapshot="clean"):
    import numpy as np
    from rank_bm25 import BM25Okapi

    root = Path(root)
    corpus = artifact_directory(root, config, "corpus")
    index = artifact_directory(root, config, "indexes")
    if snapshot != "clean":
        corpus = corpus / snapshot
        index = index / snapshot
    chunks = read_jsonl(corpus / "chunks.jsonl")
    questions = read_jsonl(corpus / "questions.runtime.jsonl")
    vectors = np.load(index / "passage-vectors.npy", allow_pickle=False)
    queries = np.load(index / "query-vectors.npy", allow_pickle=False)
    manifest = json.loads((index / "manifest.json").read_text())
    if manifest["chunk_ids"] != [row["chunk_id"] for row in chunks] or manifest["question_ids"] != [row["question_id"] for row in questions]:
        raise ValueError("index identity mismatch")
    results = []
    settings = config["retrieval"]
    facet_by_id={}
    if settings.get('query_policy') in ('facets-v1','facets-v2-context'):
        view_rows=json.loads((index/'query-views.json').read_text())
        facet_vectors=np.load(index/'facet-vectors.npy',allow_pickle=False);cursor=0
        for question,row in zip(questions,view_rows):
            if row!={'question_id':question['question_id'],'views':question_facets(question['question'],settings['query_policy']=='facets-v2-context')}:
                raise ValueError('query facet identity changed')
            facet_by_id[row['question_id']]=(row['views'],facet_vectors[cursor:cursor+len(row['views'])]);cursor+=len(row['views'])
        if cursor!=len(facet_vectors) or len(view_rows)!=len(questions):raise ValueError('facet index mismatch')
    sources=read_jsonl(corpus/'sources.jsonl') if settings.get('context_neighbor_chunks') else None
    for representation in ("flat", "structured"):
        positions = [index for index, row in enumerate(chunks) if row["representation"] == representation]
        rows = [chunks[index] for index in positions]
        representation_vectors = vectors[positions]
        lexical = BM25Okapi([WORD.findall(row["text"].casefold()) for row in rows])
        for question, query in zip(questions, queries):
            started = time.perf_counter()
            # The native BLAS kernel can leave floating-point flags set while
            # returning finite scores. Validate its outputs explicitly.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                dense_scores = representation_vectors @ query
            if not np.isfinite(dense_scores).all():
                raise ValueError("nonfinite dense retrieval scores")
            lexical_scores = lexical.get_scores(WORD.findall(question["question"].casefold()))
            dense_ranks = stable_ranks(dense_scores, rows, settings["candidate_depth"])
            lexical_ranks = stable_ranks(lexical_scores, rows, settings["candidate_depth"])
            hybrid_scores = fuse_ranks(dense_ranks, lexical_ranks, settings["rrf_constant"])
            hybrid_ranks = sorted(hybrid_scores, key=lambda index: (-hybrid_scores[index], rows[index]["chunk_id"]))
            if facet_by_id:
                views,view_vectors=facet_by_id[question['question_id']]
                dense_lists=[];lexical_lists=[]
                for view,vector in zip(views,view_vectors):
                    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):view_scores=representation_vectors@vector
                    if not np.isfinite(view_scores).all():raise ValueError('nonfinite facet scores')
                    dense_lists.append(stable_ranks(view_scores,rows,settings['candidate_depth']))
                    lexical_lists.append(stable_ranks(lexical.get_scores(WORD.findall(view.casefold())),rows,settings['candidate_depth']))
                dense_fused={}
                for ranking in dense_lists:
                    for rank,i in enumerate(ranking,1):dense_fused[i]=dense_fused.get(i,0)+1/(settings['rrf_constant']+rank)
                dense_ranks=sorted(dense_fused,key=lambda i:(-dense_fused[i],rows[i]['chunk_id']))[:settings['candidate_depth']]
                hybrid_scores={}
                for ranking in dense_lists+lexical_lists:
                    for rank,i in enumerate(ranking,1):hybrid_scores[i]=hybrid_scores.get(i,0)+1/(settings['rrf_constant']+rank)
                hybrid_ranks=sorted(hybrid_scores,key=lambda i:(-hybrid_scores[i],rows[i]['chunk_id']))[:settings['candidate_depth']]
            methods = [("D", dense_ranks)] if representation == "flat" else []
            methods.append(("H" if representation == "flat" else "HS", hybrid_ranks))
            for method, ranking in methods:
                supplied = []
                candidate_ranks = {index: rank for rank, index in enumerate(ranking, 1)}
                selected = select_candidates(ranking, rows, settings["k"], settings.get("selection_policy", "ranked"), settings.get("max_per_source", 2))
                for rank, index in enumerate(selected, 1):
                    supplied.append(dict(rows[index], citation_id=f"S{rank}", rank=rank, selected_rank=rank, candidate_rank=candidate_ranks[index], dense_score=float(dense_scores[index]), lexical_score=float(lexical_scores[index]), fusion_score=hybrid_scores.get(index, 0.0)))
                if sources is not None:
                    supplied=expand_context(supplied,chunks,sources,settings['context_neighbor_chunks'])
                results.append({
                    "question_id": question["question_id"],
                    "condition": snapshot,
                    "configuration": method,
                    "question": question["question"],
                    "history": question["history"],
                    "ranked_candidates": [{"chunk_id": rows[index]["chunk_id"], "rank": rank} for rank, index in enumerate(ranking, 1)],
                    "retrieved": supplied,
                    "selection_policy": settings.get("selection_policy", "ranked"),
                    "retrieval_seconds": time.perf_counter() - started,
                })
    return results
