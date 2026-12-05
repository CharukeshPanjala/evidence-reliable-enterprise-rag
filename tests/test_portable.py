"""Model-free checks for the portable source package."""
import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from thesis_rag import evaluation, generation, retrieval, sources, verification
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

    def test_request_ids_are_checked_before_any_output_is_written(self):
        good = dict(question_id='example', condition='clean', configuration='D', condition_valid=False)
        for field in ('question_id', 'condition', 'configuration'):
            for value in ('../../escaped', '/absolute', 'folder\\child'):
                with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as name:
                    root = Path(name)
                    run = root / 'run'
                    if value == '/absolute':
                        value = str(root / 'absolute')
                    bad = dict(good, **{field: value})
                    sources.write_json(root / 'runs/t2/warmup.json', {})
                    sources.write_jsonl(run / 'retrieval.jsonl', [good, bad])
                    before = set(root.rglob('*'))
                    with self.assertRaisesRegex(ValueError, 'request ID'):
                        generation.generate_answers(root, dict(artifact_family='final', generation={'max_calls': 0}), run)
                    self.assertEqual(set(root.rglob('*')), before)

    def test_retry_rejects_an_unsafe_request_id_without_creating_files(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with self.assertRaisesRegex(ValueError, 'request ID'):
                generation.prepare_retry(root, '../../escaped', {'attempt': 1}, 0, 1)
            self.assertEqual(list(root.iterdir()), [])

    def test_safe_no_call_record_keeps_failure_and_missing_time(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = root / 'run'
            sources.write_json(root / 'runs/t2/warmup.json', {})
            sources.write_jsonl(run / 'retrieval.jsonl', [dict(question_id='example', condition='clean', configuration='D', condition_valid=False)])
            generation.generate_answers(root, dict(artifact_family='final', generation={'max_calls': 0}), run)
            result = json.loads((run / 'answers/example-clean-D/result.json').read_text())
            self.assertEqual(result['status'], 'pipeline_failure')
            self.assertIsNone(result['generation_seconds'])
            self.assertTrue(result['no_model_call'])
            self.assertFalse((root / 'runs/t2/generation-attempts.jsonl').exists())

    def test_reports_keep_unmeasured_times_separate_from_real_zero(self):
        for times in ([None], [None, 0.0, 2.0], []):
            with self.subTest(times=times), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                run = root / 'run'
                for i, seconds in enumerate(times):
                    answer = run / 'answers' / str(i)
                    sources.write_json(answer / 'input.json', {'condition': 'clean', 'configuration': 'D'})
                    sources.write_json(answer / 'result.json', {'status': 'pipeline_failure' if seconds is None else 'generated', 'generation_seconds': seconds})
                with patch.object(evaluation, 'source_coverage', return_value={}):
                    report = evaluation.make_report(root, {'package_id': 'synthetic', 'controls': {'answerability_review': 'approved'}}, run)
                measured = [value for value in times if value is not None]
                self.assertEqual(report['generation_seconds']['measured_answers'], len(measured))
                self.assertEqual(report['generation_seconds']['unmeasured_answers'], len(times) - len(measured))
                self.assertEqual(report['generation_seconds']['total'], sum(measured) if measured else None)
                if times:
                    condition = report['generation_by_condition']['clean']
                    self.assertEqual(condition['answers'], len(times))
                    self.assertEqual(condition['measured_answers'], len(measured))
                    self.assertEqual(condition['unmeasured_answers'], len(times) - len(measured))
                    self.assertEqual(condition['seconds_total'], sum(measured) if measured else None)
                    self.assertEqual(condition['seconds_median'], 1.0 if len(measured) == 2 else None)
                    self.assertEqual(condition['seconds_maximum'], max(measured) if measured else None)

    def verification_fixture(self, directory):
        root = Path(directory)
        run = root / 'run'
        answer = run / 'answers/example-clean-HS'
        raw = b'The box is blue [S1].  \r\n'
        sources.write_json(answer / 'input.json', {'configuration': 'HS', 'request_id': 'example-clean-HS', 'supplied': [{'citation_id': 'S1', 'text': 'The box is blue.'}]})
        sources.write_json(answer / 'result.json', {'status': 'generated', 'raw_sha256': digest(raw)})
        (answer / 'answer.bin').write_bytes(raw)
        config = {'verification': {'max_tokens': 4096, 'release_threshold': .8, 'contradiction_threshold': .5, 'scope': 'synthetic cited evidence'}}
        return root, run, answer, raw, config

    def test_verification_resumes_after_output_precedes_receipt(self):
        with tempfile.TemporaryDirectory() as name:
            root, run, answer, raw, config = self.verification_fixture(name)
            real_write = verification.write_json
            def interrupted_write(path, value):
                if Path(path).name == 'verification.json':
                    raise OSError('synthetic interruption')
                return real_write(path, value)
            with patch.object(verification, 'load_verifier', return_value=None), patch.object(verification, 'verify_fixture_labels', return_value={'passed': True}), patch.object(verification, 'score_union', return_value={'status': 'usable', 'scores': {'entailment': .95, 'contradiction': .01, 'neutral': .04}}):
                with patch.object(verification, 'write_json', side_effect=interrupted_write):
                    with self.assertRaises(OSError):
                        verification.verify_answers(root, config, run)
                self.assertEqual((answer / 'released.bin').read_bytes(), raw)
                self.assertFalse((answer / 'verification.json').exists())
                verification.verify_answers(root, config, run)
                receipt = json.loads((answer / 'verification.json').read_text())
                self.assertEqual(receipt['state'], 'released')
                self.assertTrue(receipt['byte_exact_release'])
                self.assertEqual((answer / 'released.bin').read_bytes(), raw)

    def test_verification_does_not_overwrite_mismatched_existing_output(self):
        with tempfile.TemporaryDirectory() as name:
            root, run, answer, raw, config = self.verification_fixture(name)
            (answer / 'released.bin').write_bytes(b'different output')
            with patch.object(verification, 'load_verifier', return_value=None), patch.object(verification, 'verify_fixture_labels', return_value={'passed': True}), patch.object(verification, 'score_union', return_value={'status': 'usable', 'scores': {'entailment': .95, 'contradiction': .01, 'neutral': .04}}):
                with self.assertRaisesRegex(ValueError, 'existing released'):
                    verification.verify_answers(root, config, run)
            self.assertEqual((answer / 'released.bin').read_bytes(), b'different output')
            self.assertFalse((answer / 'verification.json').exists())

    def test_source_hash_cache_is_local_and_preserves_integrity_checks(self):
        records = fixtures()
        chunks = make_chunks(records, FixtureTokenizer(), dict(body_tokens=6, overlap_tokens=2, embedding_max_tokens=512))
        with patch.object(sources, 'digest', wraps=sources.digest) as hashing:
            self.assertEqual(validate_spans(records, chunks), len(chunks))
        self.assertEqual(hashing.call_count, len(chunks) + len(records))
        for field in ('body_sha256', 'source_sha256'):
            damaged = deepcopy(chunks)
            damaged[0][field] = 'wrong'
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_spans(records, damaged)
        records[0]['text'] += 'Changed after the previous validation.'
        with self.assertRaisesRegex(ValueError, 'source byte hash mismatch'):
            validate_spans(records, chunks)

    def test_bounded_ranking_preserves_ties_and_slice_boundaries(self):
        rows = [{'chunk_id': key} for key in ('z', 'b', 'b', 'a', 'a')]
        scores = [1., 2., 2., 2., 1.]
        expected = [3, 1, 2, 4, 0]
        for limit in (-9, -1, 0, 1, 2, 5, 8):
            with self.subTest(limit=limit):
                self.assertEqual(retrieval.stable_ranks(scores, rows, limit), expected[:limit])
        with self.assertRaises(TypeError):
            retrieval.stable_ranks(scores, rows, 0.0)

    def test_retrieval_reuses_vectors_without_changing_selected_evidence(self):
        class Vectors:
            gathers = 0
            def __getitem__(self, positions):
                self.gathers += 1
                return self
            def __matmul__(self, query):
                return [2., 1.]
        vectors = Vectors()
        chunks = [dict(chunk_id=f'{kind}-{key}', source_id=key, representation=kind, text='Example policy')
                  for kind in ('flat', 'structured') for key in ('a', 'b')]
        questions = [dict(question_id=f'example-{i}', question=f'What does Example policy number {i} require?', history=[]) for i in range(2)]
        views = [{'question_id': q['question_id'], 'views': retrieval.question_facets(q['question'])} for q in questions]
        arrays = {'passage-vectors.npy': vectors, 'query-vectors.npy': ['q1', 'q2'],
                  'facet-vectors.npy': ['facet'] * sum(len(v['views']) for v in views)}
        fake_numpy = SimpleNamespace(load=lambda path, **kwargs: arrays[path.name], errstate=lambda **kwargs: nullcontext(),
                                     isfinite=lambda values: SimpleNamespace(all=lambda: True))
        fake_bm25 = SimpleNamespace(BM25Okapi=lambda words: SimpleNamespace(get_scores=lambda query: [2., 1.]))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            index = root / 'indexes/t2/example'
            sources.write_json(index / 'manifest.json', {'chunk_ids': [c['chunk_id'] for c in chunks], 'question_ids': [q['question_id'] for q in questions]})
            sources.write_json(index / 'query-views.json', views)
            config = {'artifact_family': 't2', 'corpus_variant': 'example', 'retrieval': {'candidate_depth': 200, 'rrf_constant': 60, 'k': 2, 'selection_policy': 'document_pool', 'max_per_source': 2, 'query_policy': 'facets-v1', 'context_neighbor_chunks': 0}}
            records = {'chunks.jsonl': chunks, 'questions.runtime.jsonl': questions}
            with patch.dict(sys.modules, {'numpy': fake_numpy, 'rank_bm25': fake_bm25}), patch.object(retrieval, 'read_jsonl', side_effect=lambda path: records[path.name]):
                answers = retrieval.retrieve_all(root, config)
        self.assertEqual(vectors.gathers, 2)
        self.assertEqual([a['configuration'] for a in answers], ['D', 'H', 'D', 'H', 'HS', 'HS'])
        for answer in answers:
            self.assertEqual([p['source_id'] for p in answer['retrieved']], ['a', 'b'])
            self.assertEqual([p['citation_id'] for p in answer['retrieved']], ['S1', 'S2'])
            self.assertEqual([p['dense_score'] for p in answer['retrieved']], [2., 1.])


if __name__=='__main__':unittest.main()
