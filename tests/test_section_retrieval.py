"""Synthetic cached-vector checks; no encoder, generator or verifier is called."""
import unittest
import importlib.util
try:
    import numpy as np
except ModuleNotFoundError:
    np = None
from thesis_rag.retrieval import question_facets
from thesis_rag.section_aware import make_section_chunks
from thesis_rag.section_retrieval import retrieve_section_aware
from thesis_rag.sources import digest
from test_section_aware import CharTokenizer


@unittest.skipUnless(np is not None and importlib.util.find_spec('rank_bm25') is not None, 'Optional cached-vector tests need existing numpy/rank_bm25; no install performed')
class AdapterTests(unittest.TestCase):
    def setUp(self):
        text = '# Parent\nalpha policy ' * 6 + '\n## Child\nbeta details ' * 6
        self.source = dict(source_id='s', archive_path='synthetic.txt', text=text, sha256=digest(text.encode()), title='Synthetic', source_type='test')
        self.chunks = make_section_chunks([self.source], CharTokenizer(), dict(body_tokens=40, overlap_tokens=5, embedding_max_tokens=512))
        self.question = dict(question_id='synthetic', question='What is the policy?', history=[])
        self.pv = np.ones((len(self.chunks), 2), dtype=np.float32)
        self.qv = np.ones((len(question_facets(self.question['question'], True)), 2), dtype=np.float32)
        self.settings = dict(query_policy='facets-v2-context', selection_policy='document_pool', candidate_depth=200,
                             rrf_constant=60, k=5, max_per_source=2, context_neighbor_chunks=1)

    def call(self, **kwargs):
        args = dict(question=self.question, chunks=self.chunks, sources=[self.source], passage_vectors=self.pv, query_vectors=self.qv, settings=self.settings)
        args.update(kwargs);return retrieve_section_aware(**args)

    def test_deterministic_ranking_and_section_local_supplied_evidence(self):
        a, b = self.call(), self.call()
        self.assertEqual(a['ranked_candidates'], b['ranked_candidates'])
        self.assertEqual(a['retrieved'], b['retrieved'])
        self.assertLessEqual(len(a['retrieved']), 5)
        self.assertTrue(all(r['section_start'] <= r['start'] < r['end'] <= r['section_end'] for r in a['retrieved']))
        self.assertEqual(a['configuration'], 'HS-S')

    def test_reference_fields_are_rejected(self):
        with self.assertRaises(ValueError):self.call(question=dict(self.question, gold_answer='forbidden'))

    def test_wrong_vector_shape_is_rejected(self):
        with self.assertRaises(ValueError):self.call(passage_vectors=np.zeros((1, 3)))

    def test_nonfinite_vectors_are_rejected(self):
        bad = self.pv.copy();bad[0, 0] = np.nan
        with self.assertRaises(ValueError):self.call(passage_vectors=bad)


if __name__ == '__main__':unittest.main()
