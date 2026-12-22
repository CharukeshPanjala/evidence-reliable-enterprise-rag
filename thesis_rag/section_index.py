"""Read an explicitly built HS-S index after validating its immutable identities."""
import json
from pathlib import Path

from thesis_rag.retrieval import QUERY_INSTRUCTION, question_facets
from thesis_rag.section_aware import POLICY
from thesis_rag.sources import file_digest, read_jsonl


def load_section_index(directory, chunk_path, question, expected_encoder, expected_source_sha256):
    import numpy as np
    root = Path(directory).resolve(strict=True)
    if set(question) != {'question_id', 'question', 'history'}:
        raise ValueError('Require a runtime-only question projection')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('schema') != 'hs-s-index-v1' or manifest.get('section_policy') != POLICY:
        raise ValueError('Wrong index schema or section policy')
    if manifest.get('query_instruction') != QUERY_INSTRUCTION:
        raise ValueError('Query instruction changed')
    for field in ('repo', 'revision'):
        if manifest['encoder'].get(field) != expected_encoder[field]:
            raise ValueError('Encoder identity mismatch')
    if manifest['source_snapshot_sha256'] != expected_source_sha256 or manifest['chunks_sha256'] != file_digest(chunk_path):
        raise ValueError('Source/chunk snapshot identity mismatch')
    chunks = read_jsonl(chunk_path)
    if manifest['chunk_ids'] != [r['chunk_id'] for r in chunks] or len(set(manifest['chunk_ids'])) != len(chunks):
        raise ValueError('Vector row/chunk order mismatch')
    if any(r.get('section_policy') != POLICY for r in chunks):
        raise ValueError('Foreign chunk policy')
    def array(record):
        path = (root / record['path']).resolve(strict=True)
        if not path.is_relative_to(root) or path.suffix != '.npy':
            raise ValueError('Vector path leaves its registered index namespace')
        if file_digest(path) != record['sha256']:
            raise ValueError('Vector file hash mismatch')
        value = np.load(path, allow_pickle=False, mmap_mode='r')
        if value.ndim != 2 or value.dtype != np.dtype('float32') or not np.isfinite(value).all():
            raise ValueError('Invalid vector array')
        return value
    passages = array(manifest['passage_vectors'])
    record = manifest['queries'][question['question_id']]
    if record['views'] != question_facets(question['question'], contextual=True):
        raise ValueError('Query views changed')
    queries = array(record)
    if passages.shape != (len(chunks), manifest['dimension']) or queries.shape != (len(record['views']), manifest['dimension']):
        raise ValueError('Vector dimensions mismatch')
    return chunks, passages, queries
