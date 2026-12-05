# Your automatic code checklist

CI means continuous integration: each pushed change gets checked automatically.
Think of it as a checklist that runs on a separate computer after you save a new
version of your project on GitHub.

## The small workflow

```text
Edit locally -> Test locally -> Commit -> Push -> GitHub checks -> Read result
```

- **Edit:** change a file in your editor.
- **Test:** check the behavior before uploading it.
- **Commit:** save a named version in your local Git history.
- **Push:** send those commits to GitHub.
- **CI:** GitHub runs the saved checklist on its own Linux machine.

A commit stays on your computer until you push it. A push uploads commits; it
does not deploy an application.

## What this checklist checks

The file `.github/workflows/ci.yml` defines one job:

1. Get the repository's code.
2. Prepare Python 3.11.
3. Run the model-free unit tests (25 in the initial release).
4. Run the synthetic example.

The job stops if a step fails and has a five-minute timeout. Its repository token
has read-only contents access. The two official actions are pinned to specific
commit hashes, with their major versions shown in comments.

These checks use the Python standard library. They do not install the research
model dependencies, download model weights, use private documents, or repeat the
thesis experiments. The example uses supplied rankings, an answer and verdicts.
Green means these checks passed; it does not establish model accuracy, answer
completeness, full model setup, or scientific acceptance.

## How to read the result

After pushing, open the repository on GitHub and select **Actions**. Open the
latest **CI** run, then **Offline checks**. Each step has its own log.

- **Green:** all steps finished successfully.
- **Red:** open the first failed step and read its error. Fix the cause locally,
  run the same check, then commit and push the fix.
- **Queued/running:** wait for the job to finish before judging the result.

The workflow runs on pushes to `main` and pull requests targeting `main`.
`workflow_dispatch` also enables the **Run workflow** button on the default branch.

## Repeat it yourself later

Work from the repository root. Start with a small change, then run:

```sh
python3 -B -m unittest discover -s tests -v
python3 -B examples/offline_demo.py
git status --short
```

Review the changed files. Stage their explicit names rather than every file in
the folder. For example, after changing this guide and refreshing the manifest:

```sh
git add -- docs/CI.md RELEASE-MANIFEST.json
git diff --cached --stat
git diff --cached
git commit -m "Update guide"
git push
```

Then check the new run in **Actions**. The rule is: make one understandable change,
check it, save it with a short message, and inspect its automatic result.

## Keep the packing list current

`RELEASE-MANIFEST.json` is the prepared copy's packing list: each selected file has
a size and SHA-256 fingerprint. After editing a listed file, refresh the list
before committing. This command updates only existing entries; it does not add
unselected files or private inputs:

```sh
python3 -B - <<'PY'
import hashlib, json
from pathlib import Path
path = Path("RELEASE-MANIFEST.json")
manifest = json.loads(path.read_text())
for name in manifest["files"]:
    data = Path(name).read_bytes()
    manifest["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
path.write_text(json.dumps(manifest, indent=2) + "\n")
PY
```

New public files need deliberate packing-list entries. Keep private documents,
credentials, model files and raw research outputs outside the selected release.

## CI and deployment

This workflow provides CI. Deployment would put a runnable application or release
into a target environment. This repository provides a library and an offline
example; the checklist does not start a hosted application or publish packages.

References: [GitHub's Python workflow guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python),
[checkout](https://github.com/actions/checkout), and
[setup-python](https://github.com/actions/setup-python).
