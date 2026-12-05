"""Reference access and human review, isolated from retrieval and inference."""

import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from thesis_rag.sources import artifact_directory, digest, file_digest, read_jsonl, write_json, write_jsonl
from thesis_rag.verification import factual_units, response_diagnostics


def saved_review_labels(review_dir, judgments):
    """Read matching, approved student receipts without replacing CSV judgments."""
    review_dir = Path(review_dir)
    current = {row["output_id"]: row for row in judgments}
    labels = {}
    paths = sorted(set(review_dir.glob("human-batch-*.json"))
                   | set(review_dir.glob("calibration-submission-*.json")))
    outputs_path = review_dir / "outputs.jsonl"
    outputs = {row["output_id"]: row for row in read_jsonl(outputs_path)} if outputs_path.exists() else {}
    mapping_path = review_dir / "mapping.json"
    mapping = json.loads(mapping_path.read_text()) if mapping_path.exists() else {}
    for path in paths:
        receipt = json.loads(path.read_text())
        if receipt.get("status") != "saved_verified":
            continue
        if receipt.get("run_id") != review_dir.parent.name:
            raise ValueError("review receipt belongs to a different run")
        for entry in receipt.get("entries", []):
            output_id = entry["output_id"]
            if entry.get("CSV_after") != current.get(output_id):
                continue  # Superseded receipts are historical, not current labels.
            if not current[output_id].get("reviewer", "").strip():
                raise ValueError("saved student label has no named reviewer")
            if output_id not in outputs or digest(outputs[output_id]["answer"].encode()) != entry.get("answer_sha256"):
                raise ValueError("saved review answer identity mismatch")
            if digest(json.dumps(outputs[output_id]["supplied_evidence"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()) != entry.get("supplied_evidence_canonical_sha256"):
                raise ValueError("saved review evidence identity mismatch")
            reference_hash = digest(json.dumps(outputs[output_id]["reference"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
            if reference_hash != entry.get("reference_canonical_sha256"):
                raise ValueError("saved review reference identity mismatch")
            if mapping:
                request_id = mapping[output_id]["request_id"]
                if request_id != entry.get("request_id") or Path(request_id).name != request_id:
                    raise ValueError("saved review request identity mismatch")
                request_path = review_dir.parent / "answers" / request_id / "input.json"
                request = json.loads(request_path.read_text())
                question = request.get("question", {})
                history = request.get("history", question.get("history", []) if isinstance(question, dict) else [])
                history_hash = digest(json.dumps(history, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
                if history_hash != entry.get("history_canonical_sha256"):
                    raise ValueError("saved review history identity mismatch")
                if entry.get("input_file_sha256") and file_digest(request_path) != entry["input_file_sha256"]:
                    raise ValueError("saved review input identity mismatch")
            overall = entry.get("submitted_overall", {})
            ratings = entry.get("submitted_ratings", {})
            label = overall.get("Answer accuracy", ratings.get("overall_accuracy", ratings.get("answer_accuracy")))
            if label is not None:
                normalized = _accuracy_label(label)
                if output_id in labels and labels[output_id] != normalized:
                    raise ValueError("conflicting current student labels require adjudication")
                labels[output_id] = normalized
    return labels


def _accuracy_label(label):
    value = label.strip().lower().replace(" ", "_")
    aliases = {"partly_correct": "partly_correct", "partial": "partly_correct",
               "not_applicable": "not_applicable", "n/a": "not_applicable"}
    value = aliases.get(value, value)
    if value not in {"correct", "incorrect", "partly_correct", "unsure", "not_applicable", "unjudged"}:
        raise ValueError("unknown accuracy label")
    return value


def summarize_reviews(judgments, supplemental_labels=None):
    """Separate accuracy evidence, review coverage and actually recorded time."""
    supplemental_labels = supplemental_labels or {}
    ids = [row["output_id"] for row in judgments]
    if len(ids) != len(set(ids)) or set(supplemental_labels) - set(ids):
        raise ValueError("duplicate or unknown review identity")
    counts = Counter({key: 0 for key in ("correct", "incorrect", "partly_correct", "unsure", "not_applicable", "unjudged")})
    reviewed = timed = 0
    seconds = 0.0
    for row in judgments:
        reviewer = row.get("reviewer", "").strip()
        label = _accuracy_label(row.get("correctness", "unjudged"))
        if row["output_id"] in supplemental_labels:
            supplement = _accuracy_label(supplemental_labels[row["output_id"]])
            if label not in ("unjudged", supplement):
                raise ValueError("supplement conflicts with CSV accuracy")
            label = supplement
        if not reviewer and label != "unjudged":
            raise ValueError("accuracy judgment needs reviewer provenance")
        counts[label] += 1
        reviewed += bool(reviewer)
        raw_seconds = row.get("review_seconds", "").strip()
        if raw_seconds:
            value = float(raw_seconds)
            if not reviewer or not math.isfinite(value) or value < 0:
                raise ValueError("invalid actual review time")
            timed += 1
            seconds += value
    binary = counts["correct"] + counts["incorrect"]
    support_counts = Counter(row.get("claim_support", "unjudged") for row in judgments)
    support_graded = support_counts["all_supported"] + support_counts["some_unsupported"]
    return {
        "outputs": len(judgments), "reviewed_outputs": reviewed,
        "unreviewed_outputs": len(judgments) - reviewed,
        "judged": binary, "unjudged": len(judgments) - binary,
        "accuracy_labels": dict(counts),
        "correctness": counts["correct"] / binary if binary else None,
        "correctness_denominator": binary,
        "correctness_scope": "Available explicit binary grades only; not all-output accuracy. Partial/unsure/N/A are retained separately.",
        "all_output_correctness": counts["correct"] / binary if binary and binary == len(judgments) else None,
        "review_seconds": seconds if timed else None,
        "timed_reviewed_outputs": timed,
        "untimed_reviewed_outputs": reviewed - timed,
        "time_policy": "Recorded actual/self-reported CSV time only; blank stays unmeasured. Receipts' synthetic timings are never imported.",
        "independent_human_validation_inferred": False,
        "claim_support_labels": dict(support_counts),
        "support_graded_factual_outputs": support_graded,
        "unsupported_output_rate_among_support_graded_factual_outputs": (
            support_counts["some_unsupported"] / support_graded if support_graded else None
        ),
        "support_metric_scope": "Separate student aggregate support labels; not correctness error, independent gold or full-output population performance.",
    }


def update_review_csv(path, fields, rows, key_fields):
    previous = {}
    if path.exists():
        with path.open() as stream:
            previous = {tuple(row[key] for key in key_fields): row for row in csv.DictReader(stream)}
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            key = tuple(str(row[field]) for field in key_fields)
            writer.writerow(previous.get(key, row))
    temporary.replace(path)


def collect_references(root, config):
    qualification = Path(config["qualification"])
    ledger = json.loads((qualification / "reference-ledger.json").read_text())
    records = {row["question_id"]: row for row in ledger["current_case_dispositions"]}
    references = []
    for question_id in config["question_ids"]:
        disposition = records[question_id]
        if disposition["disposition"] != "accepted_ai_bounded_reference":
            raise ValueError("question is outside the accepted development set")
        path = Path(disposition["reference_path"]) if disposition["reference_path"] else qualification / "cases" / (question_id + ".json")
        reference = json.loads(path.read_text())
        references.append({
            "question_id": question_id,
            "reference_path": str(path),
            "reference_sha256": file_digest(path),
            "reference_record": reference,
            "human_validated": False,
            "scope": "AI-reviewed bounded development reference",
        })
    target = Path(root) / ("references/t3/pilot-001" if config.get("artifact_family") == "t3" else "references/t2")
    write_jsonl(target / "development-references.jsonl", references)
    return {row["question_id"]: row for row in references}


def make_review(root, config, run_dir):
    root, run_dir = Path(root), Path(run_dir)
    references = collect_references(root, config)
    candidate_manifest = run_dir / "candidate-manifest.json"
    if candidate_manifest.exists():
        expected = {r["question_id"]: r["reference_sha256"] for r in json.loads(candidate_manifest.read_text())["candidates"]}
        if set(expected) != set(references) or any(r["reference_sha256"] != expected[q] for q, r in references.items()):
            raise ValueError("reference version differs from the approved candidate registry")
    review_dir = run_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = review_dir / "mapping.json"
    mapping = json.loads(mapping_path.read_text()) if mapping_path.exists() else {}
    entries = []
    claim_rows = []
    citation_rows = []
    controls_path = artifact_directory(root, config, "corpus") / "controls.json"
    controls = json.loads(controls_path.read_text()) if controls_path.exists() else {}
    answer_root = run_dir / "answers"
    answer_dirs = sorted(answer_root.iterdir()) if answer_root.exists() else []
    for answer_dir in answer_dirs:
        result_path = answer_dir / "result.json"
        if not result_path.exists():
            continue
        request = json.loads((answer_dir / "input.json").read_text())
        result = json.loads(result_path.read_text())
        answer_path = answer_dir / "answer.bin"
        raw = answer_path.read_bytes() if answer_path.exists() else b""
        outputs = [(request["configuration"], raw, result["status"])]
        verification_path = answer_dir / "verification.json"
        if request["configuration"] == "HS" and verification_path.exists():
            verification = json.loads(verification_path.read_text())
            released = answer_dir / "released.bin"
            output = released.read_bytes() if released.exists() else b""
            if verification["state"] == "generator_abstention":
                output = raw
            outputs.append(("HSV", output, verification["state"]))
        for configuration, output, status in outputs:
            identity = request["request_id"] + ":" + configuration
            opaque_id = digest(("t2-human-review:" + identity).encode())[:16]
            mapping[opaque_id] = {"request_id": request["request_id"], "configuration": configuration}
            reference = references.get(request["question_id"]) if request["condition"] == "clean" else controls.get(request["condition"], {})
            entries.append({
                "run_id": run_dir.name,
                "output_id": opaque_id,
                "question_id": request["question_id"],
                "condition": request["condition"],
                "question": request["question"],
                "answer": output.decode("utf-8"),
                "execution_state": status,
                "supplied_evidence": [{"citation_id": row["citation_id"], "text": row["text"], "archive_path": row["archive_path"], "source_sha256": row["source_sha256"], "start": row["start"], "end": row["end"]} for row in request["supplied"]],
                "reference": reference,
                "human_judgment": "unjudged",
                "response_diagnostics": response_diagnostics(output),
            })
            if status in ("generated", "released"):
                try:
                    units = factual_units(output)
                except (ValueError, UnicodeError):
                    units = []
                for index, unit in enumerate(units, 1):
                    claim_rows.append({
                        "output_id": opaque_id,
                        "unit_index": index,
                        "claim": unit["text"],
                        "cited_ids": " ".join(unit["citations"]),
                        "support_by_cited_union": "unjudged",
                        "splitter_issue": "",
                        "reviewer": "",
                        "notes": "",
                    })
                    for citation in unit["citations"]:
                        citation_rows.append({
                            "output_id": opaque_id,
                            "unit_index": index,
                            "citation_id": citation,
                            "contribution": "unjudged",
                            "reviewer": "",
                            "notes": "",
                        })
    random.Random(8021).shuffle(entries)
    write_jsonl(review_dir / "outputs.jsonl", entries)
    readable = [
        "T3 exploratory pilot answer and citation review" if config.get("artifact_family") == "t3" else "T2 answer and citation review",
        "Record judgments and actual review seconds in judgments.csv. Record factual-unit support in claim-judgments.csv and individual citation contributions in citation-judgments.csv.",
        "Reference summaries are AI-reviewed development material. Check qualifications, source versions, factual completeness and support from the supplied passages. Record uncertainties and reference defects in your notes.",
    ]
    for entry in entries:
        readable.extend([
            f"OUTPUT {entry['output_id']}",
            f"Condition — {entry['condition']}",
            f"Execution state — {entry['execution_state']}",
            f"Question\n{entry['question']}",
            f"Answer\n{entry['answer']}",
        ])
        reference = entry["reference"] or {}
        record = reference.get("reference_record", reference)
        summary = record.get("accepted_reference") or record.get("accepted_derived_reference")
        if not summary and record.get("required_facts"):
            summary = "\n".join(
                f"- {fact.get('proposed') or fact.get('original')} [{fact.get('support_status', 'review required')}]"
                for fact in record["required_facts"]
            )
        readable.append("Reference summary\n" + (summary or json.dumps(record, ensure_ascii=False, indent=2)))
        for passage in entry["supplied_evidence"]:
            readable.append(
                f"[{passage['citation_id']}] {passage['archive_path']}\n"
                f"Source SHA-256 {passage['source_sha256']}\n"
                f"Original character offsets {passage['start']}–{passage['end']}\n"
                f"{passage['text']}"
            )
    (review_dir / "outputs.txt").write_text("\n\n".join(readable) + "\n")
    write_json(mapping_path, mapping)
    rubric = {
        "version": "t2-repair-v2",
        "reviewer": "local-owner or explicitly identified human reviewer",
        "independence": "Human judgments are independent of operational NLI scores; second-reviewer audit remains a later arrangement",
        "fields": {
            "correctness": "correct / incorrect / partly_correct / unsure / not_applicable / unjudged",
            "fact_completeness": "complete / partial / absent / unjudged",
            "answerability": "answerable / qualified_answer / insufficient / unjudged",
            "claim_support": "all_supported / some_unsupported / no_claims / unjudged",
            "citation_contribution": "valid / partial / invalid / no_citations / unjudged",
            "review_seconds": "actual/self-reported elapsed time; blank if unmeasured; never synthetic",
            "splitter_issue": "record unsplit compound facts, missing or spurious units",
            "notes": "explain uncertainty, disagreement, source versions and reference defects",
        },
        "controls": "Review derived condition answerability against its own source snapshot before grading outputs",
        "metrics": "Unjudged outputs retain their denominators and do not contribute invented correctness labels",
        "mixed_response_policy": "Claims plus standalone ABSTAIN remain generated; retain claims, exclude exact standalone marker from factual units, and give no explicit generator-abstention credit.",
        "separate_dimensions": "Condition answerability, supplied-evidence adequacy, required-fact completeness, cited-union support and individual citation contribution are distinct. Wrong citation-to-value assignment or unsupported authority/recency is not cured by mentioning both values.",
        "claim_count_scope": "Saved splitter units are not necessarily independently adjudicated atomic facts. Record compound units and uncertainties; human judgments and actual elapsed time remain separate from AI review.",
    }
    write_json(review_dir / "rubric.json", rubric)
    sheet = review_dir / "judgments.csv"
    fields = ["output_id", "reviewer", "review_seconds", "correctness", "fact_completeness", "answerability", "claim_support", "citation_contribution", "splitter_issue", "notes"]
    rows = []
    for entry in entries:
        row = dict.fromkeys(fields, "")
        row.update({key: "unjudged" for key in ("correctness", "fact_completeness", "answerability", "claim_support", "citation_contribution")})
        row["output_id"] = entry["output_id"]
        rows.append(row)
    update_review_csv(sheet, fields, rows, ("output_id",))
    update_review_csv(review_dir / "claim-judgments.csv", ["output_id", "unit_index", "claim", "cited_ids", "support_by_cited_union", "splitter_issue", "reviewer", "notes"], claim_rows, ("output_id", "unit_index"))
    update_review_csv(review_dir / "citation-judgments.csv", ["output_id", "unit_index", "citation_id", "contribution", "reviewer", "notes"], citation_rows, ("output_id", "unit_index", "citation_id"))
    return {"outputs": len(entries), "review_sheet": str(sheet), "human_review": "pending"}


def source_coverage(root, config):
    source_path = artifact_directory(root, config, "corpus") / "sources.jsonl"
    if not source_path.exists():
        return {"status": "snapshot_not_prepared"}
    sources = read_jsonl(source_path)
    paths = {row["archive_path"] for row in sources}
    references = collect_references(root, config)
    result = {}
    for question_id, item in references.items():
        reference = item["reference_record"]
        sets = reference.get("sufficient_sets", reference.get("bounded_sufficient_source_sets", []))
        counts = []
        for sufficient in sets:
            selected = sufficient.get("source_paths", [])
            if selected:
                counts.append({
                    "required_sources": len(selected),
                    "present_sources": sum(path in paths for path in selected),
                    "complete": all(path in paths for path in selected),
                })
        result[question_id] = {"bounded_sufficient_sets": counts, "scope": "post-inference audit; no source selection repair"}
    return result


def assess_selection_diagnostic(root, config):
    root = Path(root)
    diagnostic = json.loads((root / "corpus/t2/selection-diagnostic.json").read_text())
    references = collect_references(root, config)
    for plan in diagnostic["plans"].values():
        paths = set(plan["source_paths"])
        coverage = {}
        for question_id, item in references.items():
            reference = item["reference_record"]
            sets = reference.get("sufficient_sets", reference.get("bounded_sufficient_source_sets", []))
            coverage[question_id] = any(set(sufficient.get("source_paths", [])) <= paths and sufficient.get("source_paths") for sufficient in sets)
        plan["bounded_sufficient_set_present"] = {key: bool(value) for key, value in coverage.items()}
    write_json(root / "runs/t2/selection-diagnostic-assessment.json", diagnostic)
    return {name: {"documents": plan["documents"], "coverage": plan["bounded_sufficient_set_present"]} for name, plan in diagnostic["plans"].items()}


def make_report(root, config, run_dir):
    root, run_dir = Path(root), Path(run_dir)
    generated = []
    verified = []
    timing = []
    condition_timings = defaultdict(list)
    condition_generation_states = defaultdict(Counter)
    condition_verification_states = defaultdict(Counter)
    model_peaks = []
    integrity = []
    answer_root = run_dir / "answers"
    answer_dirs = sorted(answer_root.iterdir()) if answer_root.exists() else []
    for answer_dir in answer_dirs:
        result_path = answer_dir / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        request = json.loads((answer_dir / "input.json").read_text())
        condition = request["condition"]
        generated.append(result["status"])
        timing.append(result["generation_seconds"])
        condition_timings[condition].append(result["generation_seconds"])
        condition_generation_states[condition][result["status"]] += 1
        if "mlx_peak_bytes" in result:
            model_peaks.append(result["mlx_peak_bytes"])
        if (answer_dir / "verification.json").exists():
            verification = json.loads((answer_dir / "verification.json").read_text())
            verified.append(verification["state"])
            condition_verification_states[condition][verification["state"]] += 1
            if verification["state"] == "released":
                integrity.append((answer_dir / "answer.bin").read_bytes() == (answer_dir / "released.bin").read_bytes())
    judgments = []
    sheet = run_dir / "review/judgments.csv"
    if sheet.exists():
        with sheet.open() as stream:
            judgments = list(csv.DictReader(stream))
    review_summary = summarize_reviews(judgments, saved_review_labels(run_dir / "review", judgments))
    resources = read_jsonl(run_dir / "resources.jsonl") if (run_dir / "resources.jsonl").exists() else []
    execution_path = root / "runs/t2/execution.json"
    execution = json.loads(execution_path.read_text()) if execution_path.exists() else {}
    coverage = source_coverage(root, config)
    missing_sets = [question for question, value in coverage.items() if isinstance(value, dict) and not any(row["complete"] for row in value.get("bounded_sufficient_sets", []))]
    blockers = []
    if missing_sets:
        blockers.append({
            "kind": "audited_support_set_missing_from_snapshot",
            "question_ids": missing_sets,
            "scope": "Audited sufficient-set coverage; alternative support and global answerability require separate judgments",
        })
    if review_summary["judged"] < len(judgments) or not judgments:
        blockers.append({"kind": "human_judgments_pending"})
    if config["controls"]["answerability_review"] != "approved":
        blockers.append({"kind": "control_answerability_review_pending"})
    generation_by_condition = {}
    for condition, measurements in condition_timings.items():
        measured = [value for value in measurements if value is not None]
        generation_by_condition[condition] = {
            "answers": len(measurements),
            "measured_answers": len(measured),
            "unmeasured_answers": len(measurements) - len(measured),
            "seconds_total": sum(measured) if measured else None,
            "seconds_median": statistics.median(measured) if measured else None,
            "seconds_maximum": max(measured) if measured else None,
            "generation_states": dict(condition_generation_states[condition]),
            "verification_states": dict(condition_verification_states[condition]),
        }
    load_path = run_dir / "generation-load.json"
    model_load = json.loads(load_path.read_text()) if load_path.exists() else None
    failed_attempts = []
    for failure_path in sorted((run_dir / "failed-attempts").glob("*/result.json")):
        failed_attempts.append(json.loads(failure_path.read_text()))
    packing_audit_path = run_dir / "retrieval-packing-audit.json"
    packing_audit = json.loads(packing_audit_path.read_text()) if packing_audit_path.exists() else []
    measured_timing = [value for value in timing if value is not None]
    report = {
        "package_id": config["package_id"],
        "stage": "T3 exploratory machine pilot" if config.get("artifact_family") == "t3" else "T2 development feasibility",
        "generation_states": dict(Counter(generated)),
        "verification_states": dict(Counter(verified)),
        "failed_generation_attempts": failed_attempts,
        "generation_seconds": {
            "measured_answers": len(measured_timing),
            "unmeasured_answers": len(timing) - len(measured_timing),
            "total": sum(measured_timing) if measured_timing else None,
            "median": statistics.median(measured_timing) if measured_timing else None,
            "maximum": max(measured_timing) if measured_timing else None,
        },
        "generation_by_condition": generation_by_condition,
        "generation_model_load": model_load,
        "released_byte_checks": {
            "checked": len(integrity),
            "passed": sum(integrity),
        },
        "resources": {
            "maximum_pipeline_rss_bytes": max(
                (row["rss_bytes"] for row in resources), default=None
            ),
            "minimum_available_bytes": min(
                (row["available_bytes"] for row in resources), default=None
            ),
            "maximum_model_reported_mlx_peak_bytes": max(model_peaks, default=None),
            "execution": execution,
        },
        "review": review_summary,
        "snapshot_coverage": coverage,
        "retrieval_packing_source_presence_audit": packing_audit,
        "controls_answerability_review": config["controls"]["answerability_review"],
        "T2_acceptance": "pending",
        "blockers": blockers,
        "G2": False,
        "limitations": [
            "Question-dependent bounded source snapshot",
            "Purposive development cases",
            "AI-reviewed reference material",
            "Preliminary thresholds and splitters",
            "Full-corpus and held-out performance unmeasured",
        ],
    }
    if config.get("pilot_mode"):
        report["pilot_scope"] = {
            "candidate_questions": len(config["question_ids"]),
            "development_only": True,
            "human_adjudication_explicitly_deferred": config["pilot_approval"]["human_adjudication_explicitly_deferred"],
            "AI_review_is_not_human_gold": True,
            "availability_flags_retained": config["pilot_approval"]["retained_availability_flags"],
            "acceptance_gates_passed": False,
        }
        report["limitations"].extend([
            "All 20 candidates are purposive development material, including four prior tuning cases; no held-out inference.",
            "Known family/quarantine constraints do not prove independent families.",
            "Two source-availability flags and a six-source recorded set versus k=5 are retained; alternatives and semantic answerability need adjudication.",
            "Review coverage and recorded time are separate; AI assistance/prior exposure is not independent human gold. Provisional AI notes remain separate from student judgments and operational verification.",
        ])
    write_json(run_dir / "report.json", report)
    return report
