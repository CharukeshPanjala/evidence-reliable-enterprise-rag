# Code provenance and preparation scope

The reusable modules originated in the frozen research implementation. `__init__.py`, `protocol.py` and `release.py` remain byte-identical to that baseline. Two initial release-copy strings replace a personal owner marker with `local-owner`: the legacy final-artifact check in `sources.artifact_directory` and the reviewer-label default in `evaluation.make_review`.

Later public-copy updates reject unsafe request filenames before output writes, retain missing timing values explicitly in reports, and resume verification when an existing output matches the recomputed decision. A mismatched output is preserved and rejected. Request filenames accept ASCII letters, digits, underscores, dots and hyphens, starting with a letter or digit.

The same update reuses representation vectors across queries, selects bounded rankings with the standard library while preserving tie order, and caches source hashes within each validation call. Prompts, model revisions, token budgets, score calculations and release thresholds remain unchanged. Synthetic regression checks cover ranking and retrieval equivalence, corruption detection and recovery behavior. The original research implementation, source inputs, saved results and historical timings remain unchanged; published study findings describe that frozen baseline rather than a rerun of this updated copy. End-to-end model speed improvement has not been measured.

The protocol and release-policy test files are unchanged copies. Additional portable tests exercise source provenance, context expansion, prompt/reference separation and citation boundaries with invented inputs. The offline demo supplies rankings, an answer and support verdicts explicitly. None of its scores or output is a model-quality result.

The `final` artifact namespace retains its historical fixed-study shape; the portable example uses `artifact_family=t2` and `corpus_variant=example`. The private orchestrator, native records, real questions, references, judgments, raw outputs, weights, credentials, personal paths and Git history are not distributed. Local preparation evidence is kept outside this folder.

Only the selected text source files, synthetic fixtures, configuration template and documentation belong in this copy. `.gitignore` is an additional convenience; the selected-file manifest and archive inspection establish what was actually packaged. Successful model-free checks do not certify live model setup or public reproduction of withheld experiments.

## AREP-002 integration

The current copy adds the existing source-bound section chunker, cached-vector adapter and manifest-bound index loader, with applicable synthetic tests. A small model-free saved-score replay helper retains unknown semantic labels and undefined zero-coverage risk. The original research modules, inputs and all historical results/timings remain preserved privately. No study inference or new human assessment was run to update this release.

[The seven-RQ summary](RESEARCH-RESULTS.md) supersedes the older public short answers for current findings. Historical AI-assessed HS/HSV and later separately confirmed resolved HS-S results are not pooled. The raw parent review remains unattested; no operational score becomes evaluation gold. AREP-002 permits closure with limitations while original unmet requirements stay unmet. This portable code includes runtime repairs and is not claimed to be the exact full-model reproduction of every historical run. Manuscripts and raw research records are outside this publication scope.
