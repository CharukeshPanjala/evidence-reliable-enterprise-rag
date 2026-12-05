from hashlib import sha256
import unittest

from thesis_rag.release import (
    ABSTENTION,
    ClaimVerdict,
    ReleaseStatus,
    decide_release,
)


class ReleasePolicyTests(unittest.TestCase):
    raw_hs = "Café closes at 18:00 [S1].  \r\n".encode("utf-8")

    def test_release_preserves_raw_bytes_and_hash_at_threshold_equality(self):
        decision = decide_release(
            self.raw_hs,
            (ClaimVerdict(True, 0.75), ClaimVerdict(True, 0.9)),
            threshold=0.75,
        )

        self.assertEqual(decision.status, ReleaseStatus.RELEASED)
        self.assertEqual(decision.output, self.raw_hs)
        self.assertEqual(decision.raw_hs_sha256, sha256(self.raw_hs).hexdigest())

    def test_weakest_claim_below_threshold_causes_explicit_abstention(self):
        decision = decide_release(
            self.raw_hs,
            (ClaimVerdict(True, 0.9), ClaimVerdict(True, 0.4)),
            threshold=0.75,
        )

        self.assertEqual(decision.status, ReleaseStatus.BELOW_THRESHOLD)
        self.assertEqual(decision.output, ABSTENTION)
        self.assertEqual(decision.raw_hs_sha256, sha256(self.raw_hs).hexdigest())

    def test_ineligible_claims_abstain_even_at_zero_threshold(self):
        for verdicts in (
            (),
            (ClaimVerdict(False, 0.0),),
            (ClaimVerdict(True, None),),
            (ClaimVerdict(True, float("nan")),),
            (ClaimVerdict(True, 1.1),),
        ):
            with self.subTest(verdicts=verdicts):
                decision = decide_release(self.raw_hs, verdicts, threshold=0.0)
                self.assertEqual(decision.status, ReleaseStatus.INELIGIBLE)
                self.assertEqual(decision.output, ABSTENTION)

    def test_blocking_contradiction_prevents_release_despite_high_score(self):
        decision = decide_release(
            self.raw_hs,
            (ClaimVerdict(True, 0.95, blocking_contradiction=True),),
            threshold=0.75,
        )

        self.assertEqual(decision.status, ReleaseStatus.BLOCKING_CONTRADICTION)
        self.assertEqual(decision.output, ABSTENTION)

    def test_invalid_threshold_is_a_configuration_error(self):
        for threshold in (-0.1, 1.1, float("nan")):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    decide_release(self.raw_hs, (), threshold=threshold)

    def test_blank_generated_answer_is_a_pipeline_error(self):
        with self.assertRaises(ValueError):
            decide_release(b" \n", (), threshold=0.0)
