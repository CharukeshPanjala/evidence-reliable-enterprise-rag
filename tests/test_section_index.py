"""Synthetic index-integrity tests. No experimental models are loaded."""
import json
from pathlib import Path
import tempfile
import unittest
try:
    import numpy as np
except ModuleNotFoundError:
    np = None
from thesis_rag.retrieval import QUERY_INSTRUCTION, question_facets
from thesis_rag.section_aware import POLICY
from thesis_rag.section_index import load_section_index
from thesis_rag.sources import file_digest


@unittest.skipUnless(np is not None, 'Optional index tests need existing numpy; no install performed')
class IndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name).resolve()
        self.q = dict(question_id='synthetic', question='What is the policy?', history=[])
        self.encoder = dict(repo='synthetic-encoder', revision='fixed')
        self.chunks = self.root/'chunks.jsonl'
        self.chunks.write_text(json.dumps(dict(chunk_id='one', section_policy=POLICY))+'\n')
        views = question_facets(self.q['question'], True)
        np.save(self.root/'passages.npy', np.zeros((1, 2), dtype=np.float32))
        np.save(self.root/'query.npy', np.zeros((len(views), 2), dtype=np.float32))
        self.manifest = dict(schema='hs-s-index-v1', section_policy=POLICY, query_instruction=QUERY_INSTRUCTION,
            encoder=self.encoder, source_snapshot_sha256='source', chunks_sha256=file_digest(self.chunks), chunk_ids=['one'], dimension=2,
            passage_vectors=dict(path='passages.npy', sha256=file_digest(self.root/'passages.npy')),
            queries={'synthetic': dict(path='query.npy', sha256=file_digest(self.root/'query.npy'), views=views)})

    def tearDown(self):self.tmp.cleanup()

    def call(self):
        (self.root/'manifest.json').write_text(json.dumps(self.manifest))
        return load_section_index(self.root, self.chunks, self.q, self.encoder, 'source')

    def test_exact_cache_manifest_loads_readonly(self):
        _, p, q = self.call();self.assertEqual(p.shape, (1, 2));self.assertFalse(p.flags.writeable)

    def test_reordered_or_foreign_rows_fail(self):
        self.manifest['chunk_ids'] = ['other']
        with self.assertRaises(ValueError):self.call()

    def test_wrong_encoder_revision_fails(self):
        self.manifest['encoder'] = dict(self.encoder, revision='changed')
        with self.assertRaises(ValueError):self.call()

    def test_changed_vector_file_fails(self):
        np.save(self.root/'passages.npy', np.ones((1, 2), dtype=np.float32))
        with self.assertRaises(ValueError):self.call()

    def test_vector_path_escape_fails(self):
        self.manifest['passage_vectors']['path'] = '../outside.npy'
        with self.assertRaises((ValueError, FileNotFoundError)):self.call()


if __name__ == '__main__':unittest.main()
