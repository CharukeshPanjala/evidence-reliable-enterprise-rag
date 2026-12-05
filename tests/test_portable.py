"""Model-free checks for the portable source package."""
import json
from pathlib import Path
import tempfile
import unittest
from examples.offline_demo import FixtureTokenizer,demonstrate,fixtures
from thesis_rag.sources import make_chunks,validate_spans,digest,runtime_questions
from thesis_rag.retrieval import expand_context,question_facets
from thesis_rag.generation import build_prompt,pack_evidence
from thesis_rag.verification import factual_units,cited_union


class PortablePackageTests(unittest.TestCase):
    def test_synthetic_replay_releases_exact_bytes_and_rejects_bad_verdict(self):
        result=demonstrate()
        self.assertTrue(result['release_is_byte_exact'])
        self.assertEqual(result['passing_verdict_state'],'released')
        self.assertEqual(result['rejecting_verdict_state'],'below_threshold')

    def test_structured_context_retains_true_source_spans_and_parent_ids(self):
        sources=fixtures();chunks=make_chunks(sources,FixtureTokenizer(),dict(body_tokens=6,overlap_tokens=2,embedding_max_tokens=512))
        validate_spans(sources,chunks)
        parent=next(c for c in chunks if c['representation']=='structured')
        expanded=expand_context([dict(parent,citation_id='S1')],chunks,sources,1)[0]
        source=next(s for s in sources if s['source_id']==expanded['source_id'])
        self.assertEqual(expanded['body_sha256'],digest(source['text'][expanded['start']:expanded['end']].encode()))
        self.assertIn(parent['chunk_id'],expanded['retrieval_parent_chunk_ids'])
        self.assertNotIn('embedding_tokens',expanded)

    def test_projection_excludes_reference_fields(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'questions.jsonl'
            path.write_text(json.dumps(dict(question_id='example',question='Synthetic question',history=[],gold_answer='not runtime',answer_facts=['not runtime'],expected_doc_ids=['not runtime']))+'\n')
            row=runtime_questions(path,['example'])[0]
            self.assertEqual(set(row),{'question_id','question','history'})

    def test_sentence_citation_cannot_silently_support_an_uncited_neighbor(self):
        units=factual_units(b'The box is blue. [S1] The lid is red.')
        supplied=[dict(citation_id='S1',text='The box is blue.')]
        self.assertIsNotNone(cited_union(units[0],supplied))
        self.assertIsNone(cited_union(units[1],supplied))

    def test_ambiguous_or_empty_cited_source_is_unusable(self):
        unit=factual_units(b'The box is blue [S1].')[0]
        self.assertIsNone(cited_union(unit,[dict(citation_id='S1',text='')]))
        self.assertIsNone(cited_union(unit,[dict(citation_id='S1',text='blue'),dict(citation_id='S1',text='red')]))

    def test_evidence_packing_and_prompt_are_bounded_and_do_not_render_gold(self):
        tokenizer=FixtureTokenizer();record=dict(question='Synthetic?',history=[],retrieved=[dict(citation_id='S1',chunk_id='one',text='blue box')],gold_answer='DO_NOT_RENDER')
        prompt,supplied,packing=build_prompt(record,tokenizer,dict(evidence_tokens=100,prompt_tokens=4000,prompt_policy='explicit_evidence_decisions_v1'))
        self.assertEqual(len(supplied),1);self.assertNotIn('DO_NOT_RENDER',prompt)
        self.assertLessEqual(packing['evidence_tokens'],100)
        selected,_,_,omitted=pack_evidence(record['retrieved'],tokenizer,1)
        self.assertEqual(selected,[]);self.assertEqual(len(omitted),1)



if __name__=='__main__':unittest.main()
