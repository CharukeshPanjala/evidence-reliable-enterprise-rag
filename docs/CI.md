# Offline CI and actual verification boundaries

Pushes to main and pull requests targeting main run `.github/workflows/ci.yml`. The existing pinned checkout/setup-python actions and Python 3.11 job are preserved. No model download, installation of scientific dependencies or neural inference is part of the test/demo commands.

```sh
python -B -m unittest discover -s tests -v
python -B examples/offline_demo.py
```

The local AREP-002 integration runs 60 tests successfully using an already provisioned environment. A strict standard-library check using `python3 -S -B -m unittest discover -s tests -v` discovers the same 60 tests: 51 pass and nine optional NumPy/rank_bm25 tests are explicitly skipped. Those skips are not counted as passes. The synthetic demo also passes with `-S`; supplied rankings, answers, scores and unknown labels are fixtures, not model predictions.

GitHub's actual pass/skip counts depend on the job environment. Inspect **Actions > CI > Offline checks** for the exact commit. Local success is not a new observed GitHub Actions outcome. The pre-integration main commit `faca7ed4ba86bbb65a9a4b587c7c25a092f87066` has a recorded successful CI run; a later commit's CI must be observed separately after its authorised publication.

CI checks source spans, reference projection, protocol guards, exact-byte release, missing timing/recovery, section boundaries and deterministic saved-score replay. It does not evaluate model accuracy, validate reference judgments, establish full-model reproducibility or pass the original scientific validation requirements. See [research provenance](RESEARCH-RESULTS.md), [usage](USAGE.md) and [code provenance](PROVENANCE.md).
