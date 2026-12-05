# Architecture

```mermaid
flowchart TD
  S[Authorized local documents] --> C[Flat and structured source spans]
  C --> I[Dense vectors and lexical index]
  Q[Question] --> R[Retrieval and document pooling]
  I --> R
  R --> E[Evidence with neighboring context]
  E --> G[Local generator and source citations]
  G --> H[Saved HS answer bytes]
  H --> V[Cited-support verification]
  V -->|Pass| Y[Release exact HS bytes]
  V -->|Fail| N[Abstain]
  G --> A[Separate saved-trace evaluation]
  T[Separately held references] --> A
```

`sources.py` handles source identity, source-only selection and reversible chunk spans. `retrieval.py` implements dense retrieval, lexical/dense reciprocal-rank fusion, question-only facets, source pooling and contiguous context expansion. `generation.py` packs evidence and records matched prompts, decoding and raw answers. `verification.py` parses factual units and evaluates each unit against its cited passage union. `release.py` applies the release policy to already-saved HS bytes.

`protocol.py` provides mechanical evidence-set, grouping and paired-analysis guards. `evaluation.py` exports saved traces and review records. Neither reference text nor judgment labels belong in normal retrieval or generation inputs.

Generator abstention, verifier rejection and pipeline failure remain different events. A released answer must equal the saved HS bytes; the verifier does not rewrite it. Citation boundaries are sentence-based and some parsed units remain compound. A supported sentence can still be part of an incomplete answer.
