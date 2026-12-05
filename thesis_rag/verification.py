"""Parse factual units and apply a separate, bounded local NLI verifier."""

import json
import re
import time
from pathlib import Path

from thesis_rag.release import ABSTENTION, ClaimVerdict, decide_release
from thesis_rag.sources import digest, write_json


CITATION = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
SPLITTER_VERSION = "citation-boundaries-v3"
# A citation after sentence punctuation belongs to the preceding sentence.
# Keep the existing capitalized-sentence heuristic; this is not an atomic-fact parser.
SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])(?P<citations>(?:[ \t]*\[S\d+(?:\s*[,;]\s*S\d+)*\])*)"
    r"(?P<gap>[ \t]+)(?=[A-Z])"
)


def factual_sentences(content):
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(content):
        yield content[start:boundary.start("gap")]
        start = boundary.end()
    yield content[start:]


def response_diagnostics(raw):
    text = raw.decode("utf-8", errors="strict")
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
             for line in text.splitlines() if line.strip()]
    markers = sum(line == "ABSTAIN" for line in lines)
    return {
        "rubric_version": "t2-repair-v2",
        "exact_generator_abstention": text.strip() == "ABSTAIN",
        "standalone_abstain_markers": markers,
        "mixed_answer_and_abstain": markers > 0 and any(line != "ABSTAIN" for line in lines),
    }


def factual_units(raw):
    text = raw.decode("utf-8", errors="strict")
    units = []
    for match in re.finditer(r"[^\n]+", text):
        content = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", match.group())
        if not content.strip() or content.strip() == "ABSTAIN":
            continue
        search_from = match.start()
        for sentence in factual_sentences(content):
            sentence = sentence.strip()
            if not sentence:
                continue
            start = text.find(sentence, search_from, match.end())
            if start < 0:
                raise ValueError("factual unit offset mismatch")
            search_from = start + len(sentence)
            citations = []
            citation_spans = []
            for citation in CITATION.finditer(sentence):
                citations.extend(re.split(r"\s*[,;]\s*", citation.group(1)))
                citation_spans.append([start + citation.start(), start + citation.end()])
            claim = CITATION.sub("", sentence).strip()
            if not claim:
                raise ValueError("citation-only factual unit")
            if claim == "ABSTAIN":
                raise ValueError("citation attached to a control marker")
            units.append({
                "text": claim,
                "raw_text": sentence,
                "start": start,
                "end": start + len(sentence),
                "byte_start": len(text[:start].encode()),
                "byte_end": len(text[:start + len(sentence)].encode()),
                "citations": list(dict.fromkeys(citations)),
                "citation_spans": citation_spans,
                "compound_review_required": bool(re.search(r"\band\b|;", claim, re.IGNORECASE)),
            })
    return units


def cited_union(unit, supplied):
    """Resolve each cited identity to one nonempty passage, or fail closed."""
    by_id = {}
    ambiguous = set()
    for row in supplied:
        citation = row["citation_id"]
        if citation in by_id:
            ambiguous.add(citation)
        by_id[citation] = row
    if not unit["citations"] or any(
        citation not in by_id or citation in ambiguous
        or not isinstance(by_id[citation].get("text"), str)
        or not by_id[citation]["text"].strip()
        for citation in unit["citations"]
    ):
        return None
    return "\n\n".join(f"[{citation}]\n{by_id[citation]['text']}" for citation in unit["citations"])


def load_verifier(model_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True, trust_remote_code=False, attn_implementation="eager", reference_compile=False).eval()
    labels = {int(index): label.lower() for index, label in model.config.id2label.items()}
    if set(labels.values()) != {"entailment", "neutral", "contradiction"}:
        raise ValueError("unsupported verifier label mapping")
    return tokenizer, model, labels


def score_union(premise, claim, verifier, max_tokens):
    import torch

    tokenizer, model, labels = verifier
    inputs = tokenizer(premise, claim, truncation=False, return_tensors="pt")
    tokens = int(inputs["input_ids"].shape[1])
    if tokens > max_tokens:
        return {"status": "unusable", "reason": "verifier_token_overflow", "tokens": tokens, "scores": None}
    with torch.inference_mode():
        values = model(**inputs).logits.softmax(dim=-1)[0].tolist()
    return {"status": "usable", "tokens": tokens, "scores": {labels[index]: float(value) for index, value in enumerate(values)}}


def verify_fixture_labels(verifier, settings):
    cases = [("The package is blue.", "The package is blue.", "entailment"), ("The package is blue.", "The package is not blue.", "contradiction"), ("The package is blue.", "The package weighs ten kilograms.", "neutral")]
    results = []
    for premise, claim, expected in cases:
        score = score_union(premise, claim, verifier, settings["max_tokens"])
        actual = max(score["scores"], key=score["scores"].get)
        results.append({"expected": expected, "actual": actual, "scores": score["scores"], "passed": expected == actual})
    joint_premise = "Ava owns the blue package. Rui owns the red package."
    joint_claim = "Ava owns the blue package and Rui owns the red package."
    joint = score_union(joint_premise, joint_claim, verifier, settings["max_tokens"])
    joint_actual = max(joint["scores"], key=joint["scores"].get)
    results.append({
        "expected": "entailment",
        "actual": joint_actual,
        "scores": joint["scores"],
        "passed": joint_actual == "entailment",
        "kind": "joint_support",
    })
    return {
        "fixtures": results,
        "passed": all(row["passed"] for row in results),
        "scope": "synthetic label interpretation and joint-support fixtures",
    }


def verify_answers(root, config, run_dir):
    root, run_dir = Path(root), Path(run_dir)
    load_started = time.perf_counter()
    verifier = load_verifier(root / "models/t2/verifier")
    if config.get("artifact_family") == "final" or config.get("development_repair"):
        write_json(run_dir / "verifier-load.json", {"seconds": time.perf_counter() - load_started, "model": config["models"]["verifier"], "scope": "fresh-worker verifier loading; not a controlled cold-cache benchmark"})
    fixture_path = run_dir / "verifier-fixtures.json"
    fixtures = json.loads(fixture_path.read_text()) if fixture_path.exists() else verify_fixture_labels(verifier, config["verification"])
    if not fixture_path.exists():
        write_json(fixture_path, fixtures)
    if not fixtures["passed"]:
        raise ValueError("verifier label interpretation fixtures failed")
    answer_root = run_dir / "answers"
    answer_dirs = sorted(answer_root.iterdir()) if answer_root.exists() else []
    for answer_dir in answer_dirs:
        request = json.loads((answer_dir / "input.json").read_text())
        if request["configuration"] != "HS":
            continue
        target = answer_dir / "verification.json"
        if target.exists():
            continue
        result = json.loads((answer_dir / "result.json").read_text())
        started = time.perf_counter()
        if result["status"] != "generated":
            write_json(target, {
                "state": result["status"],
                "raw_hs_sha256": result.get("raw_sha256"),
                "units": [],
                "verification_seconds": time.perf_counter() - started,
            })
            continue
        raw = (answer_dir / "answer.bin").read_bytes()
        if digest(raw) != result["raw_sha256"]:
            raise ValueError("saved HS bytes failed integrity check")
        try:
            units = factual_units(raw)
        except (ValueError, UnicodeError) as error:
            write_json(target, {
                "state": "pipeline_failure",
                "reason": type(error).__name__,
                "raw_hs_sha256": digest(raw),
                "units": [],
                "verification_seconds": time.perf_counter() - started,
            })
            continue
        verdicts = []
        for unit in units:
            premise = cited_union(unit, request["supplied"])
            if premise is None:
                score = {"status": "unusable", "reason": "missing_or_unknown_citations", "scores": None}
            else:
                score = score_union(premise, unit["text"], verifier, config["verification"]["max_tokens"])
            unit["verifier"] = score
            scores = score["scores"]
            verdicts.append(ClaimVerdict(premise is not None, scores["entailment"] if scores else None, scores is not None and scores["contradiction"] >= config["verification"]["contradiction_threshold"]))
        decision = decide_release(raw, tuple(verdicts), threshold=config["verification"]["release_threshold"])
        released_path = answer_dir / "released.bin"
        if released_path.exists():
            if released_path.read_bytes() != decision.output:
                raise ValueError("existing released output differs from the verified decision")
        else:
            with released_path.open("xb") as stream:
                stream.write(decision.output)
        state = "released" if decision.output == raw else "verifier_rejection"
        verification = {
            "state": state,
            "release_reason": str(decision.status),
            "raw_hs_sha256": decision.raw_hs_sha256,
            "output_sha256": digest(decision.output),
            "byte_exact_release": decision.output == raw if state == "released" else None,
            "units": units,
            "verification_seconds": time.perf_counter() - started,
            "settings": config["verification"],
            "scope": config["verification"]["scope"],
            "response_diagnostics": response_diagnostics(raw),
        }
        write_json(target, verification)
        print(json.dumps({"stage": "verification", "request_id": request["request_id"], "state": state, "reason": str(decision.status)}), flush=True)
