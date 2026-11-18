# Contributing

Contributions should preserve the repository’s evidence-first research contract: source spans remain auditable, generated claims remain tied to artifacts, and unavailable evaluations are reported as unavailable.

## Before changing code

1. Read the relevant subsystem README and [`docs/thesis/codebase_audit.md`](docs/thesis/codebase_audit.md).
2. Keep changes scoped to the subsystem being improved.
3. Do not add credentials, personal data, model weights, virtual environments, logs, or generated output trees.

## Naming

The Stage-2 project is **SkillGraphLM** (package `skillgraphlm`, directory `SkillGraphLM/`); it was `SkillLLM_v2` until 2026-11-18. Stage 1 (`SkillLLM_v2/`) and the prior work *Skill-LLM* keep their names. Use `skillgraphlm` in new code, scripts and docs, and read [`SkillGraphLM/docs/NAMING.md`](SkillGraphLM/docs/NAMING.md) before touching identity-bearing strings (hash salts, packet types, schema ids): they are frozen on purpose.

## Local checks

From `SkillGraphLM/`:

```bash
PYTHONPATH=src python -m pytest -q \
  tests/skillgraphlm tests/test_skillgraphlm.py
```

For shell or Python changes, also run `bash -n` on affected shell launchers and compile the affected Python files without writing bytecode. Evaluation changes must keep the layer contract in `SkillGraphLM/reports/skillgraphlm/evals/CONTRACT.md` (provenance for every number, no tuning on test labels, smoke runs never quoted). For thesis changes, run `bash docs/thesis/build.sh` with an available TeX engine and update the QA record when the document structure or evidence changes.

## Evidence and evaluation discipline

- A smoke or demo result proves execution, not model quality.
- The Mistral full-test artifact is the extraction anchor for the current Stage-2 snapshot.
- Wrapper variants must be evaluated through the non-regression gate.
- Linking coverage must not be described as supervised linking accuracy.
- Job-ranking nDCG@10 and course-ranking P@5 remain unavailable until labelled relevance data exists.

## Branch policy (`main` is owner-controlled)

`main` is protected by a repository ruleset ([Protect main — owner only](https://github.com/chetas1208/thesis-project-sfsu/rules/27232010)):

- **Direct pushes to `main`** are allowed only for **@chetas1208** (ruleset bypass). Everyone else must use a pull request.
- **Merging into `main`** is performed only by **@chetas1208**, after code-owner review (see [`.github/CODEOWNERS`](.github/CODEOWNERS)).
- **Feature work** happens on separate branches (for example `feature/...`, `fix/...`, or personal sandboxes). Push those branches freely; open a PR when ready for integration.

Do not force-push `main`. Do not merge your own PR into `main` unless you are the repo owner.

## Pull requests and commits

Use a focused commit with a descriptive message. Explain which files changed and why, list validation commands, and call out any assumptions or remaining warnings. Keep unrelated generated changes out of the commit. Do not force-push shared branches.
