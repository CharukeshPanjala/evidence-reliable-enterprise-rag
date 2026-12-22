"""Synthetic regression checks for new saved-score replay; no model calls."""
import unittest
from thesis_rag.saved_score_replay import replay
from thesis_rag.release import ClaimVerdict
class ReplayTests(unittest.TestCase):
 def sample(self,score=.8,valid=True):return {'raw':b'Invented fixture [S1].','verdicts':[ClaimVerdict(valid,score)]}
 def test_zero_coverage_undefined(self):
  x=replay([self.sample()],labels=[False],thresholds=[1])[0];self.assertIsNone(x['risk']);self.assertIsNone(x['error_upper'])
 def test_unknown_not_zero_or_error(self):
  x=replay([self.sample()],thresholds=[.8])[0];self.assertEqual(x['released'],1);self.assertEqual(x['unknown'],1);self.assertIsNone(x['risk']);self.assertEqual((x['error_lower'],x['error_upper']),(0,1))
 def test_ineligible_at_zero(self):self.assertEqual(replay([self.sample(None,False)],thresholds=[0])[0]['released'],0)
 def test_equality_passes_and_labels_do_not_change_release(self):
  a=replay([self.sample()],labels=[True],thresholds=[.8])[0];b=replay([self.sample()],labels=[False],thresholds=[.8])[0];self.assertEqual(a['released'],b['released']);self.assertEqual((a['risk'],b['risk']),(0,1))
 def test_rejects_bad_label_and_reference_fields(self):
  with self.assertRaises(ValueError):replay([self.sample()],labels=[0])
  r=self.sample();r['gold']='forbidden'
  with self.assertRaises(ValueError):replay([r])

 def test_section_demo_uses_real_section_metadata_and_unknown_labels(self):
  from examples.offline_demo import section_example
  value=section_example();self.assertGreater(value['chunk_count'],0);self.assertTrue(all(isinstance(x,list) for x in value['section_paths']));self.assertIsNone(value['unknown_label_replay'][0]['risk'])
