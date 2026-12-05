"""Synthetic checks for evidence, split, annotation and analysis validity."""

import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from thesis_rag.evaluation import saved_review_labels, summarize_reviews
from thesis_rag.protocol import (
    assess_evidence_sets, family_components, intervene_corpus,
    paired_grouped_summary, validate_split,
)
from thesis_rag.sources import digest


def span(path="a", start=10, end=20, sha="hash-a"):
    return {"archive_path": path, "source_sha256": sha, "start": start, "end": end}


class ProtocolTests(unittest.TestCase):
    def test_correct_document_with_wrong_passage_is_not_complete_evidence(self):
        result = assess_evidence_sets([[span()]], [span(start=30, end=40)])
        self.assertFalse(result["complete_and_within_budget"])
        self.assertFalse(result["semantic_sufficiency_established"])

    def test_any_valid_alternative_can_complete_recorded_spans(self):
        result = assess_evidence_sets([[span()], [span("b", sha="hash-b")]], [span("b", sha="hash-b")])
        self.assertEqual(result["recorded_set_span_coverage"], [False, True])
        self.assertTrue(result["complete_and_within_budget"])

    def test_joint_spans_need_all_sources_and_preserve_exact_source_hash(self):
        required = [[span(), span("b", sha="hash-b")]]
        first = span(start=5, end=15)
        second = span(start=15, end=25)
        other = span("b", sha="hash-b")
        self.assertTrue(assess_evidence_sets(required, [first, second, other])["complete_and_within_budget"])
        self.assertFalse(assess_evidence_sets(required, [first, second])["complete_and_within_budget"])
        self.assertFalse(assess_evidence_sets(required, [first, second, {**other, "source_sha256": "different"}])["complete_and_within_budget"])

    def test_source_presence_does_not_override_token_budget_or_span_gap(self):
        self.assertFalse(assess_evidence_sets([[span()]], [span(start=10, end=14), span(start=15, end=20)])["complete_and_within_budget"])
        overflow = assess_evidence_sets([[span()]], [span()], tokens=101, budget=100)
        self.assertTrue(overflow["any_recorded_set_span_complete"])
        self.assertFalse(overflow["complete_and_within_budget"])
        self.assertTrue(assess_evidence_sets([[span()]], [span()], tokens=100, budget=100)["complete_and_within_budget"])

    def test_empty_or_invalid_required_sets_cannot_get_evidence_credit(self):
        self.assertFalse(assess_evidence_sets([], [span()])["complete_and_within_budget"])
        for required in ([[]], [[span(start=20, end=10)]], [[span(start=True)]]):
            with self.assertRaises(ValueError):
                assess_evidence_sets(required, [span()])
        with self.assertRaises(ValueError):
            assess_evidence_sets([[span()]], [span()], tokens=1)

    def test_transitive_families_and_splits_ignore_input_order(self):
        links = [("a", "b"), ("b", "c")]
        groups = family_components(["d", "b", "a", "c"], links)
        self.assertEqual(groups, family_components(["a", "c", "b", "d"], list(reversed(links))))
        self.assertEqual(len(set(groups.values())), 2)
        self.assertTrue(validate_split(groups, ["a"], ["d"]))
        for development, held_out in [(["a"], ["c"]), (["a"], ["a"]), (["a"], []), (["unknown"], ["d"])]:
            with self.assertRaises(ValueError):
                validate_split(groups, development, held_out)
        with self.assertRaises(ValueError):
            family_components(["a"], [("a", "unknown")])

    def test_grouped_analysis_does_not_treat_variants_as_independent_families(self):
        rows = [{"question_id": "a", "condition": "clean", "group_id": "one", "D": 0, "H": 1},
                {"question_id": "a", "condition": "removed", "group_id": "one", "D": 0, "H": 1},
                {"question_id": "b", "condition": "clean", "group_id": "two", "D": 1, "H": 0}]
        result = paired_grouped_summary(rows, bootstrap_replicates=100, seed=7)
        self.assertEqual(result["complete_group_count"], 2)
        self.assertAlmostEqual(result["H_minus_D"], 1 / 3)
        self.assertEqual(result, paired_grouped_summary(rows, bootstrap_replicates=100, seed=7))
        self.assertIsNotNone(result["group_bootstrap_interval"])
        with self.assertRaises(ValueError):
            paired_grouped_summary(rows + [rows[0]])
        with self.assertRaises(ValueError):
            paired_grouped_summary([rows[0], {**rows[1], "group_id": "other"}])

    def test_missing_pairs_and_zero_denominators_do_not_become_perfect_accuracy(self):
        self.assertIsNone(paired_grouped_summary([])["H_minus_D"])
        missing = paired_grouped_summary([{"question_id": "a", "group_id": "one", "D": None, "H": 1}])
        self.assertIsNone(missing["H_minus_D"])
        self.assertEqual(missing["missing_pairs"], 1)
        single = paired_grouped_summary([{"question_id": "a", "group_id": "one", "D": 0, "H": 1}], bootstrap_replicates=100)
        self.assertIsNone(single["group_bootstrap_interval"])

    def test_corpus_interventions_are_isolated_and_require_new_index_and_judgment(self):
        original = {"a": {"text": "Blue parcel.", "metadata": {"version": 1}}}
        snapshot = deepcopy(original)
        for kind in ("distractor", "conflict"):
            changed, manifest = intervene_corpus(original, kind=kind, additions={"b": {"text": "Red parcel."}})
            self.assertEqual(set(changed), {"a", "b"})
            self.assertTrue(manifest["index_rebuild_required"])
            self.assertTrue(manifest["condition_answerability_review_required"])
            self.assertFalse(manifest["semantic_condition_established"])
            changed["a"]["metadata"]["version"] = 2
            self.assertEqual(original, snapshot)
        changed, manifest = intervene_corpus(original, kind="remove", targets=["a"])
        self.assertEqual(changed, {})
        self.assertTrue(manifest["alternatives_and_visible_history_review_required"])
        self.assertEqual(original, snapshot)
        with self.assertRaises(ValueError):
            intervene_corpus(original, kind="conflict", additions={"a": {"text": "collision"}})

    def test_removal_does_not_imply_unanswerable_when_alternative_or_history_remains(self):
        alternatives = [[span()], [span("b", sha="hash-b")]]
        self.assertTrue(assess_evidence_sets(alternatives, [span("b", sha="hash-b")])["complete_and_within_budget"])
        visible_history = [span()]
        self.assertTrue(assess_evidence_sets([[span()]], visible_history)["complete_and_within_budget"])

    def test_evaluation_gold_helpers_are_not_imported_by_inference_modules(self):
        root = Path(__file__).resolve().parents[1] / "thesis_rag"
        for name in ("generation.py", "retrieval.py", "sources.py", "verification.py", "release.py"):
            tree = ast.parse((root / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ("thesis_rag.protocol", "thesis_rag.evaluation"))

    def receipt_fixture(self, directory):
        review = Path(directory) / "pilot-001/review"
        review.mkdir(parents=True)
        row = {"output_id": "a", "reviewer": "Student", "correctness": "unjudged", "review_seconds": ""}
        output = {"output_id": "a", "answer": "Café [S1].", "supplied_evidence": [{"citation_id": "S1", "text": "Café."}], "reference": {"scope": "synthetic"}}
        (review / "outputs.jsonl").write_text(json.dumps(output) + "\n")
        request_id = "synthetic-clean-HS"
        (review / "mapping.json").write_text(json.dumps({"a": {"request_id": request_id}}))
        request_path = review.parent / "answers" / request_id / "input.json"
        request_path.parent.mkdir(parents=True)
        request = {"history": [{"role": "user", "text": "original history"}]}
        request_path.write_text(json.dumps(request))
        canonical = lambda value: digest(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        entry = {"output_id": "a", "request_id": request_id, "CSV_after": row,
                 "answer_sha256": digest(output["answer"].encode()),
                 "supplied_evidence_canonical_sha256": canonical(output["supplied_evidence"]),
                 "reference_canonical_sha256": canonical(output["reference"]),
                 "history_canonical_sha256": canonical(request["history"]),
                 "submitted_overall": {"Answer accuracy": "Partly correct"},
                 "submitted_time": {"synthetically_adjusted": True, "total": 9999}}
        (review / "calibration-submission-001.json").write_text(json.dumps({"status": "saved_verified", "run_id": "pilot-001", "entries": [entry]}))
        return review, row, request_path

    def test_receipts_preserve_partial_labels_without_importing_synthetic_time(self):
        with tempfile.TemporaryDirectory() as directory:
            review, row, _ = self.receipt_fixture(directory)
            labels = saved_review_labels(review, [row])
            summary = summarize_reviews([row], labels)
            self.assertEqual(summary["accuracy_labels"]["partly_correct"], 1)
            self.assertIsNone(summary["review_seconds"])
            self.assertEqual(saved_review_labels(review, [{**row, "review_seconds": "1"}]), {})

    def test_review_receipts_are_bound_to_history_evidence_and_run(self):
        with tempfile.TemporaryDirectory() as directory:
            review, row, request_path = self.receipt_fixture(directory)
            request_path.write_text(json.dumps({"history": []}))
            with self.assertRaisesRegex(ValueError, "history identity"):
                saved_review_labels(review, [row])
        with tempfile.TemporaryDirectory() as directory:
            review, row, _ = self.receipt_fixture(directory)
            output = json.loads((review / "outputs.jsonl").read_text())
            output["supplied_evidence"][0]["text"] = "changed"
            (review / "outputs.jsonl").write_text(json.dumps(output) + "\n")
            with self.assertRaisesRegex(ValueError, "evidence identity"):
                saved_review_labels(review, [row])
        with tempfile.TemporaryDirectory() as directory:
            review, row, _ = self.receipt_fixture(directory)
            path = review / "calibration-submission-001.json"
            receipt = json.loads(path.read_text())
            receipt["run_id"] = "different-run"
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "different run"):
                saved_review_labels(review, [row])


if __name__ == "__main__":
    unittest.main()
