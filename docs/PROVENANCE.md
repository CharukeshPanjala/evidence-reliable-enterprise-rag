# Code provenance and preparation scope

The reusable modules were copied from the tested research implementation. Six modules are byte-identical. Two release-copy strings replace a personal owner marker with `local-owner`: the legacy final-artifact approval check in `sources.artifact_directory` and the reviewer-label default in `evaluation.make_review`. The retrieval, chunking, prompting, model generation, cited-support scoring and release algorithms are unchanged. The research workspace itself was not edited.

The protocol and release-policy test files are unchanged copies. Additional portable tests exercise source provenance, context expansion, prompt/reference separation and citation boundaries with invented inputs. The offline demo supplies rankings, an answer and support verdicts explicitly. None of its scores or output is a model-quality result.

The `final` artifact namespace retains its historical fixed-study shape; the portable example uses `artifact_family=t2` and `corpus_variant=example`. The private orchestrator, native records, real questions, references, judgments, raw outputs, weights, credentials, personal paths and Git history are not distributed. Local preparation evidence is kept outside this folder.

Only the selected text source files, synthetic fixtures, configuration template and documentation belong in this copy. `.gitignore` is an additional convenience; the selected-file manifest and archive inspection establish what was actually packaged. Successful model-free checks do not certify live model setup or public reproduction of withheld experiments.
