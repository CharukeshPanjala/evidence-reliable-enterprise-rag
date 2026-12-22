"""Deterministic HS-S checks with a synthetic tokenizer; no model inference."""
import copy
import unittest
from thesis_rag.sources import digest
from thesis_rag.section_aware import sections, make_section_chunks, expand_section_context, validate_section_chunks


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text) + ([0, 0] if add_special_tokens else [])
    def __call__(self, text, **kwargs):
        return {'offset_mapping': [(i, i+1) for i in range(len(text))]}


def source(text):
    return dict(source_id='s', archive_path='synthetic.txt', sha256=digest(text.encode()), text=text, title='Synthetic', source_type='test')


class SectionTests(unittest.TestCase):
    def setUp(self):
        self.t = CharTokenizer();self.settings = dict(body_tokens=24, overlap_tokens=5, embedding_max_tokens=512)

    def test_hierarchy_preamble_and_exact_partition(self):
        text = 'preamble\n# Parent\nbody\n## Child\nchild\n# Other\nend\n'
        rows = sections(text)
        self.assertEqual(''.join(text[r['start']:r['end']] for r in rows), text)
        self.assertEqual([r['path'] for r in rows], [[], ['Parent'], ['Parent', 'Child'], ['Other']])

    def test_fenced_heading_is_content(self):
        rows = sections('# Real\n```python\n# code comment\n```\ntext\n## Next\nend')
        self.assertEqual([r['path'] for r in rows], [['Real'], ['Real', 'Next']])

    def test_setext_and_h_notation(self):
        rows = sections('Title\n=====\nbody\nSubtitle\n-----\ntext\nh3. Detail\nend')
        self.assertEqual([r['path'] for r in rows], [['Title'], ['Title', 'Subtitle'], ['Title', 'Subtitle', 'Detail']])

    def test_no_heading_fallback_and_empty_source(self):
        self.assertTrue(sections('ordinary prose')[0]['fallback'])
        self.assertEqual(make_section_chunks([source('')], self.t, self.settings), [])

    def test_unicode_bytes_coverage_and_no_section_crossing(self):
        s = source('# Café\n' + 'αβ text ' * 14 + '\n## Zweite\n' + 'end ' * 20)
        rows = make_section_chunks([s], self.t, self.settings)
        self.assertTrue(validate_section_chunks([s], rows, self.t, self.settings))
        self.assertTrue(all(r['body_tokens'] <= 24 for r in rows))
        self.assertEqual(rows[0]['start'], 0);self.assertEqual(rows[-1]['end'], len(s['text']))
        self.assertEqual(rows, make_section_chunks([s], self.t, self.settings))

    def test_full_metadata_is_never_silently_truncated(self):
        s = source('# ' + 'heading ' * 80 + '\nbody')
        with self.assertRaisesRegex(ValueError, 'metadata'):
            make_section_chunks([s], self.t, self.settings)

    def test_invalid_overlap_and_changed_source_fail(self):
        with self.assertRaises(ValueError):
            make_section_chunks([source('abc')], self.t, dict(self.settings, overlap_tokens=24))
        s = source('abc');s['text'] = 'edited'
        with self.assertRaises(ValueError):make_section_chunks([s], self.t, self.settings)

    def test_whitespace_is_preserved(self):
        s = source('   \n\t   \n');rows = make_section_chunks([s], self.t, self.settings)
        self.assertEqual(rows[0]['start'], 0);self.assertEqual(rows[-1]['end'], len(s['text']))

    def test_expansion_cannot_cross_into_sibling_section(self):
        s = source('# A\n' + 'a' * 80 + '\n# B\n' + 'b' * 80)
        rows = make_section_chunks([s], self.t, self.settings)
        selected = [next(r for r in rows if r['section_path'] == ['A'])]
        expanded = expand_section_context(selected, rows, [s], neighbor_chunks=20)
        self.assertNotIn('# B', expanded[0]['text'])
        self.assertLessEqual(expanded[0]['end'], selected[0]['section_end'])
        self.assertNotIn('embedding_tokens', expanded[0])

    def test_expansion_merges_inside_section_and_preserves_parent_ids(self):
        s = source('# A\n' + 'a' * 100);rows = make_section_chunks([s], self.t, self.settings)
        result = expand_section_context(rows[:2], rows, [s])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['retrieval_parent_chunk_ids'], [r['chunk_id'] for r in rows[:2]])
        self.assertEqual(result[0]['citation_id'], 'S1')

    def test_missing_source_bytes_or_tampered_body_fail(self):
        s = source('ordinary body ' * 20);rows = make_section_chunks([s], self.t, self.settings)
        changed = copy.deepcopy(rows);changed[0]['text'] += '!'
        with self.assertRaises(ValueError):validate_section_chunks([s], changed, self.t, self.settings)
        with self.assertRaises(ValueError):validate_section_chunks([s], rows[1:], self.t, self.settings)


if __name__ == '__main__':unittest.main()
