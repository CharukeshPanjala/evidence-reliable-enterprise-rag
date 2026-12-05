# Evidence-Reliable Enterprise RAG

A local research implementation for comparing meaning-based retrieval, hybrid retrieval, structure-preserving evidence and post-generation support verification.

| Method | Behavior |
|---|---|
| D | Dense retrieval over flat passages |
| H | Lexical and dense rank fusion over flat passages |
| HS | Hybrid retrieval over passages with document/section metadata |
| HSV | Release the exact saved HS answer or abstain after cited-support checks |

The core preserves source hashes and offsets, selected evidence, citation identities, raw answer bytes and distinct abstention/failure states. Finding a relevant document, supporting a claim and answering a question completely are separate evaluation outcomes.

## Start without model downloads

Python 3.11 or newer is required for the core. The commands below use the standard library only:

```sh
python3 -B -m unittest discover -s tests -v
python3 -B examples/offline_demo.py
```

The demo uses invented documents, supplied ranking fixtures, a fixed example answer and supplied support verdicts. It exercises chunk provenance, rank fusion, context selection, citation parsing and exact-byte release. It performs no neural retrieval, generation or NLI inference and is not an accuracy experiment.

## Layout

```text
thesis_rag/              Reusable research modules
config/example.json     Portable configuration template
examples/               Invented inputs and offline demo
tests/                  Model-free boundary and protocol checks
docs/                   Architecture, usage and release provenance
.github/workflows/ci.yml Automatic model-free checks on GitHub
requirements-t2.in      Recorded direct runtime dependencies
requirements-t2.lock    Recorded dependency versions and hashes
```

See [usage](docs/USAGE.md) for the module workflow and [architecture](docs/ARCHITECTURE.md) for the evidence path. [Provenance](docs/PROVENANCE.md) explains the copied code and the preparation checks.

## Automatic checks

The [CI workflow](.github/workflows/ci.yml) runs the offline tests and synthetic demo on pushes to `main` and pull requests targeting `main`. Open **Actions** on GitHub to inspect the result. The [beginner's guide](docs/CI.md) explains edit, test, commit, push and the green/red checks. This workflow checks the portable code without loading research models or private inputs; it does not deploy an application.

## Local model workflow

The original model-backed generator uses MLX; this backend targets Apple Silicon macOS. Embedding and NLI functions use Transformers/PyTorch. The dependency files and public model revisions in the example configuration record the research environment. They are not a guarantee of compatibility with every Python version or platform. Model-backed execution was not rerun while preparing this copy.

Supply your own authorized documents and local model assets before calling the model-backed functions. No weights, benchmark source documents, study questions, reference answers, private traces or reviewed judgments are included. Public tests and the synthetic demo can be reproduced without those assets; the private experiments cannot be reconstructed from this folder alone.

## Scope

This is a research library and an offline demonstration, not a hosted chat service. Support verification does not guarantee truth or answer completeness. Study-specific private orchestration and approval receipts are excluded; their omission is not a claim that the private experiments are publicly reproducible.

Source-code licensing remains an owner decision. No license grant is added by this preparation copy.
