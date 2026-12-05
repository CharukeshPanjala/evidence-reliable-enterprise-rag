# Evidence-Reliable Enterprise RAG

A local research pipeline for answering questions from documents, citing the evidence and checking claim support before releasing an answer. Uses pretrained models without task-specific training.

## Dataset

Used [EnterpriseRAG-Bench v1.0.0](https://github.com/onyx-dot-app/EnterpriseRAG-Bench/releases/tag/v1.0.0), a benchmark of synthetic enterprise documents and questions. Selected subsets were used for retrieval and answer evaluation, without model training or fine-tuning. This was a bounded study, not a full-benchmark replication.

Benchmark assets and private study records are kept outside this repository. The included `examples/` contain separate, invented fixtures for the public demo.

## Run the demo and tests

Requires Git and Python 3.11 or newer. Clone the repository, then run:

```sh
git clone https://github.com/CharukeshPanjala/evidence-reliable-enterprise-rag.git
cd evidence-reliable-enterprise-rag
python3 -B examples/offline_demo.py
python3 -B -m unittest discover -s tests -v
```

Both commands use the Python standard library. The synthetic demo supplies fixed rankings, an answer and support verdicts; it performs no model inference or downloads. The 34 tests check source spans, evidence boundaries, protocol rules, runtime recovery and exact-byte release.

## Workflow

The HS-to-HSV path:

```mermaid
flowchart TD
    A[Documents] --> B[Passages and search indexes]
    B --> C[Retrieve relevant evidence]
    Q[Question] --> C
    C --> D[Generate a cited HS answer]
    D --> E[Check claims against cited passages]
    E -->|Pass| F[Release the exact saved answer]
    E -->|Fail| G[Abstain]
```

| Method | Configuration |
|---|---|
| D | Dense retrieval over flat passages |
| H | Keyword and dense retrieval combined over flat passages |
| HS | Hybrid retrieval over passages preserving document and section metadata |
| HSV | Verify the saved HS answer, then release its exact bytes or abstain |

References are kept outside retrieval and generation. Claim support and answer completeness are evaluated separately.

## Example

```text
Document: Changes require two independent reviewers.
Question: How many reviewers does the example policy require?
Answer:   Changes require two independent reviewers [S1].
```

`[S1]` identifies the supplied policy passage. In the demo, a passing supplied verdict releases the answer unchanged; a failing verdict returns `I cannot answer from the available evidence.`

## Files

| Path | Responsibility |
|---|---|
| `thesis_rag/sources.py` | Source identities, passage offsets and chunking |
| `thesis_rag/retrieval.py` | Indexing, dense/keyword search, rank fusion and context selection |
| `thesis_rag/generation.py` | Evidence budgets, prompts and saved model answers |
| `thesis_rag/verification.py` | Claim parsing, citation resolution and support scoring |
| `thesis_rag/release.py` | Exact-answer release or abstention |
| `thesis_rag/protocol.py`, `thesis_rag/evaluation.py` | Comparison safeguards and evaluation exports |
| `config/example.json` | Model revisions and configuration template |
| `examples/`, `tests/`, `docs/` | Synthetic demo, unit tests and detailed guides |
| `.github/workflows/ci.yml` | Automated tests and demo on GitHub |
| `requirements-t2.in`, `requirements-t2.lock` | Recorded model-runtime dependencies |
| `RELEASE-MANIFEST.json` | Selected-file sizes and SHA-256 fingerprints |

Models: **Qwen3-4B-Instruct-2507** (MLX 4-bit generator), **BGE-small-en-v1.5** (embeddings) and **ModernBERT-base-nli** (support verification). Model-backed use requires local assets and caller-provided orchestration; the MLX generator targets Apple Silicon macOS. See [usage](docs/USAGE.md).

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

### Short answers

These describe the frozen six-case study, using provisional model judgments without independent human validation. They do not establish population-level conclusions.

- **RQ1:** Hybrid improved one source-ranking measure, but dense and hybrid each scored **0/6** strictly complete and correct answers.
- **RQ2:** Structure preservation showed no consistent gain. H and HS each supplied the recorded source set in **2/6** cases; both scored **0/6** complete-correct answers.
- **RQ3:** No source-count trend was established. Recorded sets covered four one-source and two three-source cases, with no two-source group.
- **RQ4:** Verification withheld five answers and released one supported but incomplete answer. Checking claims did not ensure answer completeness.
- **RQ5:** Raising the threshold reduced releases from **5/6** at threshold 0 to **0/6** at threshold 1. No released answer met strict complete-correct criteria.
- **RQ6:** Robustness remains inconclusive: distractors and changed conflict statements did not reach prompts, and removal-case answerability remained unresolved.
- **RQ7:** Timing, memory and storage costs were recorded. No consistent completeness benefit or general speed advantage was demonstrated by the small study.

## Work completed

Reported study results use the preserved frozen implementation. The public copy includes later runtime fixes and equivalent-work optimizations, described in [code provenance](docs/PROVENANCE.md); the experiments and their timing results were not rerun or replaced.

- Implemented matched D/H/HS/HSV comparisons on EnterpriseRAG-Bench v1.0.0, followed by development diagnostics, baseline evaluation, retrieval repair and a frozen six-case study. Study stages remain separate.
- The six-case study retained 42 generation calls and 56 output records across clean cases, controls, perturbations and timing probes. Evaluations covered retrieval, completeness, citations, threshold trade-offs, robustness exposure and resource use.

This repository contains the reusable library and synthetic checks. Private corpus assets, study runners, references, raw runs and model weights are excluded; the commands above reproduce the public checks, not the private experiments.

## CI and documentation

Pushes to `main` and pull requests targeting `main` run the tests and demo on GitHub. Inspect results under **Actions → CI → Offline checks**. CI checks program behavior rather than model accuracy.

Further reading: [architecture](docs/ARCHITECTURE.md), [usage](docs/USAGE.md), [CI guide](docs/CI.md) and [code provenance](docs/PROVENANCE.md).
