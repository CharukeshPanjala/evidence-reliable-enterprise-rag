# Using the code

## First walkthrough

1. Run `python3 -B examples/offline_demo.py` from the repository root.
2. Read the invented question and the fixture ranking orders.
3. Compare the selected flat and structured evidence.
4. Find the cited source text behind the fixed HS example answer.
5. Compare a passing supplied support verdict with a rejecting supplied verdict.
6. Confirm that a release retains the raw bytes and a rejection returns an abstention.

These are deterministic fixture operations. The supplied scores and answer are test inputs, not model predictions or measured research results.

## Model-backed integration

The library exposes the original callable pipeline components. A local application must provide its own data, validated configuration, resource controls and orchestration. The private study runners are deliberately not distributed as general-purpose entry points.

| Step | Callable interface | Required local input |
|---|---|---|
| Source projection | `sources.runtime_questions` | JSONL question IDs, question text and optional history |
| Source selection | `sources.select_snapshot` | Authorized text archive and question-only policy |
| Chunking | `sources.make_chunks`, `validate_spans` | Sources and tokenizer |
| Indexing | `retrieval.build_index` | Paired chunks, runtime questions and pinned local embedding model |
| Retrieval | `retrieval.retrieve_all` | A common index/configuration |
| Evidence/prompt | `generation.pack_evidence`, `build_prompt` | Retrieved passages and generator tokenizer |
| Generation | `generation.generate_answers` | Saved request JSONL, local generator and attempt budget |
| Verification | `verification.verify_answers` | Saved HS inputs/answers and local NLI model |
| Release | `release.decide_release` | Exact HS bytes and unit verdicts |
| Evaluation | `evaluation` and `protocol` helpers | Separately held references and saved traces |

The legacy file layout expected by the model-backed helpers is rooted at the `root` argument:

```text
models/t2/generator/        Local generator files
models/t2/embedding/        Local embedding files
models/t2/verifier/         Local verifier files
corpus/t2/example/          sources.jsonl, chunks.jsonl, questions.runtime.jsonl
indexes/t2/example/         Vector/index manifests and query views
runs/t2/                   Attempt ledger and optional warm-up record
outputs/example/           retrieval.jsonl, answers/ and review records
```

`config/example.json` contains public model revisions and the scientific settings. Its input paths are placeholders. The model-backed helpers do not constitute a complete protected CLI: callers must enforce explicit local disk, memory, execution and attempt limits, set offline environment variables, provision pinned local files, and preserve failed attempts. A first generator invocation without a warm-up record adds a synthetic warm-up call; the example maximum of four calls accounts for that plus D/H/HS. It is not an execution authorization or permission to reset an existing ledger.

No package installation, model download or live model run is performed by the offline demo. The local model workflow has not been validated from a fresh machine as part of this preparation. Do not treat successful fixture tests as evidence that the full environment is installed.

## Input boundaries

Runtime question projection must discard reference answers, answer facts and expected-source fields. Index the source snapshot before using references to check coverage. Keep the same question/history, model, prompt, decoding and budgets when comparing methods. Use saved HS bytes for HSV rather than generating a second answer.

The example tokenizer is intentionally simple and only serves model-free tests. Its counts are not pretrained tokenizer counts. The real model functions must use their pinned tokenizers and enforce their actual input/output budgets.

## Section-aware utilities and saved-score replay

The demo now also uses `examples/section_documents.json`, an invented two-section document. Its character-tokenizer windows test exact offsets and same-section expansion; they are not pretrained token counts or live retrieval results. In an already provisioned environment, use `section_aware.make_section_chunks` with the pinned real tokenizer, then `section_index.load_section_index` and `section_retrieval.retrieve_section_aware` with caller-built manifests/vectors. These optional interfaces need the recorded NumPy/rank_bm25 dependencies; neither tests nor demo install them. Run the same unit-test command using that existing environment to exercise optional vector tests.

The generic verification leaf helpers `factual_units`, `cited_union` and `score_union` can be orchestrated by an authorised application over exact saved bytes. The legacy `verify_answers` dispatcher remains historical HS-only; it is not advertised as an HS-S CLI. The caller must enforce source isolation, limits, failure preservation and saved-byte release. No model run is authorised by a configuration example.

For deterministic evaluation, `saved_score_replay.replay(saved, labels=None)` takes rows containing only `raw` bytes and `verdicts`. Optional separate labels must be True, False or None and cannot affect release decisions. Unknown is never replaced with zero. The default saved-score grid is `(0,.2,.4,.6,.8,.9,1)`; the study operating point remains .8. The helper does not score a model, calibrate or tune a threshold. It handles successful saved answers; callers retain generator abstention and pipeline failure separately.

Historical `evaluation.make_report` outputs retain their original T2/development gate meaning. Current amended closure is documented by the [sanitized results](../results/arep-002-summary.json) and [provenance](RESEARCH-RESULTS.md), rather than rewriting old gates as passed.
