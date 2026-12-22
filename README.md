# Evidence-Reliable Enterprise RAG

Portable research components and synthetic checks for enterprise-style multi-document question answering. Uses pretrained models without task-specific training. The completed six-case record retains negative and unavailable findings under AREP-002; no section-aware verification reliability gain was established.

## Run the synthetic demo and tests

Requires Python 3.11 or newer. From a clone of this repository:

```sh
python3 -B examples/offline_demo.py
python3 -B -m unittest discover -s tests -v
```

The demo uses invented documents, supplied ranking orders, a fixed answer and supplied support verdicts. Its section-aware extension uses a synthetic character tokenizer and preserves unknown evaluation labels. It performs zero model calls, installs or downloads. Model-free tests cover exact-byte release, missing timing, source spans, protocol constraints, section boundaries and saved-score replay. Optional cached-vector tests run only when NumPy/rank_bm25 are already present and report explicit skips otherwise. See [CI checks](docs/CI.md).

## Methods and completed findings

| Method | Meaning |
|---|---|
| D | Dense retrieval over flat passages |
| H | Lexical/dense hybrid over flat passages |
| Historical HS | Metadata-prefixed structured evidence and historical context selection |
| Historical HSV | Verify the exact saved HS answer; release it unchanged or abstain |
| HS-S | Later explicit section-bounded chunking and neighbour expansion |
| Verified HS-S | Apply the unchanged verifier to the saved HS-S answer; reported separately from historical HSV |

Accepted D/H Recall@5 is 0.2333/0.3004 and nDCG@5 is 0.1788/0.2732, with 0/6 complete-correct answers in both arms. H/HS-S effects are mixed: Recall@5 0.3004/0.2670, nDCG@5 0.2732/0.3285 and macro full-support citation precision 0.4099/0.3558. No clean method yields a complete-correct answer.

Historical AI assessment describes one supported but incomplete HSV release. The later section-aware verifier releases one of six answers; existing accepted resolved judgments support none of its six claims or eleven claim-citation pairs. **No reliability gain was established in the section-aware verification comparison.** Historical AI units, resolved inherited-context claims and operational scores remain separate.

All seven original questions close with disclosed limitations under AREP-002; original unmet validation requirements remain unmet. Additional review was waived, not passed. Independent validation and reviewer repeatability are unclaimed. No two-source result, direct contradictory-statement robustness, removal answerability or section-aware perturbation result is established. [Complete findings and provenance](docs/RESEARCH-RESULTS.md) and [aggregate data](results/arep-002-summary.json) provide the denominators and boundaries.

## Dataset and access

Used [EnterpriseRAG-Bench v1.0.0](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0), a simulated-enterprise benchmark. This was a bounded study rather than a full-benchmark replication. Private corpus assets, real questions/reference text, raw answers/prompts, review records, weights, indexes, credentials and manuscripts are excluded. The synthetic examples are separate invented fixtures. Successful tests do not establish full-model reproducibility or academic acceptance.

## Portable components

| Path | Responsibility |
|---|---|
| `thesis_rag/sources.py`, `retrieval.py` | Source identities, original chunking and dense/lexical fusion |
| `thesis_rag/section_aware.py` | Exact section boundaries, hierarchy, windows and section-local expansion |
| `thesis_rag/section_retrieval.py`, `section_index.py` | Retrieval from caller-supplied cached vectors with manifest-bound loading |
| `thesis_rag/generation.py`, `verification.py` | Original model-backed leaf interfaces; orchestration/assets remain caller-owned |
| `thesis_rag/release.py` | Release exact saved bytes or abstain; unknown scores fail eligibility |
| `thesis_rag/saved_score_replay.py` | Deterministic threshold replay with separate evaluation labels and undefined zero-coverage risk |
| `thesis_rag/protocol.py`, `evaluation.py` | Original safeguards and historical trace/report interfaces |
| `examples/`, `tests/`, `config/example.json` | Invented checks and a configuration template, not execution authority |
| `RELEASE-MANIFEST.json` | Selected-file sizes and SHA-256 fingerprints |

Models remain pinned Qwen3-4B-Instruct-2507 (MLX 4-bit), BGE-small-en-v1.5 and ModernBERT-base-nli. Live use requires existing local models, dependencies and caller-provided orchestration/resource controls; the MLX generator targets Apple Silicon macOS. No live model setup or withheld experiment is reproduced by these commands.

## Research questions

| RQ | Question |
|---|---|
| RQ1 | How does hybrid lexical-and-dense retrieval compare with dense-only retrieval in evidence recall, ranking quality and answer correctness for enterprise-style multi-document question answering? |
| RQ2 | To what extent does preserving document headings, section boundaries and source metadata improve evidence retrieval and citation correctness compared with flat text chunking? |
| RQ3 | How do retrieval strategy and document representation affect the completeness of supporting evidence and generated answers as the number of documents required to answer a question increases? |
| RQ4 | To what extent does a lightweight post-generation claim-support check reduce unsupported factual claims and incorrect claim–citation links compared with an otherwise identical RAG pipeline without verification? |
| RQ5 | How does varying an evidence-support threshold affect the trade-off between answer coverage and answer error, particularly for questions with insufficient or conflicting evidence? |
| RQ6 | How robust are the retrieval, structure-preservation and verification configurations to irrelevant distractors, contradictory sources and missing supporting documents? |
| RQ7 | What incremental reliability benefits and computational costs arise from combining hybrid retrieval, structure-preserving representation and claim-support verification with abstention, compared with a standard dense-retrieval RAG baseline? |


## Documentation and CI

[Architecture](docs/ARCHITECTURE.md), [usage](docs/USAGE.md), [code provenance](docs/PROVENANCE.md) and [CI](docs/CI.md) distinguish the frozen research from later portable utilities. Pushes to main and pull requests run offline tests and the synthetic demo; inspect the actual Actions run for the commit being used. CI checks program behavior rather than research accuracy.
