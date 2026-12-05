"""Evaluation-only mechanical guards; these do not establish semantic gold.

Keep reference spans, family labels and answerability judgments out of retrieval
and inference. Call these helpers only in evaluation/protocol preparation.
"""

from copy import deepcopy
import random


def _span(row):
    start, end = row["start"], row["end"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("invalid Unicode character span")
    if not row.get("archive_path") or not row.get("source_sha256"):
        raise ValueError("span needs exact source identity and hash")
    return (row["archive_path"], row["source_sha256"]), start, end


def assess_evidence_sets(required_sets, supplied, *, tokens=None, budget=None):
    """Any recorded alternative may match; correct-document presence is insufficient."""
    if (tokens is None) != (budget is None):
        raise ValueError("supply both token measurement and budget")
    if tokens is not None and (type(tokens) is not int or type(budget) is not int or tokens < 0 or budget < 0):
        raise ValueError("invalid token measurement or budget")
    available = {}
    for row in supplied:
        key, start, end = _span(row)
        available.setdefault(key, []).append((start, end))
    results = []
    for required in required_sets:
        if not required:
            raise ValueError("empty set is not evidence for a factual answer")
        complete = True
        for row in required:
            key, start, end = _span(row)
            cursor = start
            for lo, hi in sorted(available.get(key, [])):
                if lo > cursor:
                    break
                cursor = max(cursor, hi)
                if cursor >= end:
                    break
            complete &= cursor >= end
        results.append(bool(complete))
    fits = tokens is None or tokens <= budget
    return {"recorded_set_span_coverage": results,
            "any_recorded_set_span_complete": any(results),
            "within_budget": fits,
            "complete_and_within_budget": any(results) and fits,
            "semantic_sufficiency_established": False}


def family_components(question_ids, must_links):
    ids = list(question_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ID")
    parent = {qid: qid for qid in ids}

    def find(qid):
        while parent[qid] != qid:
            parent[qid] = parent[parent[qid]]
            qid = parent[qid]
        return qid

    for left, right in must_links:
        if left not in parent or right not in parent:
            raise ValueError("must-link endpoint outside manifest")
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {qid: find(qid) for qid in sorted(ids)}


def validate_split(groups, development, held_out):
    development, held_out = set(development), set(held_out)
    if not development or not held_out:
        raise ValueError("both development and held-out sets are required")
    if (development | held_out) - groups.keys():
        raise ValueError("split has unregistered question")
    if development & held_out or {groups[q] for q in development} & {groups[q] for q in held_out}:
        raise ValueError("question/family leakage across split")
    return True


def paired_grouped_summary(rows, *, bootstrap_replicates=0, seed=0):
    """Paired H-D correctness; resample entire recorded families, never claims."""
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 0:
        raise ValueError("invalid bootstrap replicate count")
    groups, identities, question_groups = {}, set(), {}
    missing = 0
    for row in rows:
        identity = (row["question_id"], row.get("condition", "clean"))
        if identity in identities:
            raise ValueError("duplicate question-condition pair")
        identities.add(identity)
        qid, group = row["question_id"], row["group_id"]
        if not qid or not group:
            raise ValueError("question and group identities are required")
        if qid in question_groups and question_groups[qid] != group:
            raise ValueError("variants of one question must share a family")
        question_groups[qid] = group
        for key in ("D", "H"):
            if row[key] is not None and row[key] not in (0, 1):
                raise ValueError("correctness must be binary or missing")
        if row["D"] is None or row["H"] is None:
            missing += 1
        else:
            groups.setdefault(group, []).append(row["H"] - row["D"])
    count = sum(map(len, groups.values()))
    result = {"attempted_pairs": len(rows), "complete_pairs": count,
              "missing_pairs": missing, "complete_group_count": len(groups),
              "H_minus_D": None, "group_bootstrap_interval": None,
              "grouping_semantically_validated": False}
    if missing or not count:
        return result  # No concealed complete-case primary accuracy estimate.
    result["H_minus_D"] = sum(map(sum, groups.values())) / count
    if bootstrap_replicates and len(groups) >= 2:
        rng = random.Random(seed)
        values = [groups[key] for key in sorted(groups)]
        samples = []
        for _ in range(bootstrap_replicates):
            picked = [rng.choice(values) for _ in values]
            samples.append(sum(map(sum, picked)) / sum(map(len, picked)))
        samples.sort()
        result["group_bootstrap_interval"] = [samples[int(.025 * (len(samples) - 1))], samples[int(.975 * (len(samples) - 1))]]
    return result


def intervene_corpus(corpus, *, kind, targets=(), additions=None):
    """Construct a separate source snapshot; semantic condition gold stays external."""
    if kind not in ("distractor", "conflict", "remove"):
        raise ValueError("unknown intervention")
    additions = additions or {}
    if kind == "remove":
        if not targets or additions or len(targets) != len(set(targets)) or set(targets) - corpus.keys():
            raise ValueError("invalid removal targets")
    elif targets or not additions or corpus.keys() & additions.keys():
        raise ValueError("added sources must have fresh distinct identities")
    result = deepcopy(corpus)
    if kind == "remove":
        for target in targets:
            del result[target]
    else:
        result.update(deepcopy(additions))
    return result, {"kind": kind, "removed_ids": sorted(targets),
                    "added_ids": sorted(additions), "index_rebuild_required": True,
                    "alternatives_and_visible_history_review_required": True,
                    "condition_answerability_review_required": True,
                    "semantic_condition_established": False}
