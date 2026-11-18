# Naming: SkillGraphLM

Status: adopted by the author on 2026-11-18 (Decisions.md D-C19, which supersedes D-C02). Adopted **with a caveat**: the
trademark search is still open (see section 3).

## 1. What the name means

**SkillGraphLM** = *Skill* + *Graph* + *LM*.

- **Skill**: the object of study. Extraction of hard and soft skill spans from job postings and resumes
  (SkillSpan-style spans), with every claim traceable to a source character span.
- **Graph**: the downstream layer. A skill graph over users, jobs, skills and courses that supports gap detection,
  prerequisite-aware course recommendation and explanation paths.
- **LM**: the engine. A LoRA-adapted language model (Mistral-Small-3.1-24B) is the extraction anchor; everything else must
  not regress it (the non-regression "safe wrapper").

Use the full descriptive title in papers, the thesis title page and the abstract:

> *SkillGraphLM: Non-Regressive Skill Extraction and Graph-Augmented Learning-Path Intelligence*

and write "SkillGraphLM" alone only after the title has been given once (see the caveat below for why).

## 2. History

| Stage | Name | Location | What it is |
| --- | --- | --- | --- |
| Stage 1 | **SkillLLM_v2** | `SkillLLM_v2/` | Earlier implementation: upstream-style Skill-LLM code, the five-model SkillSpan benchmark, legacy baselines and the `Extract_jobDesc` job-description ingestion pipeline. Also holds the GPU virtual environment (`SkillLLM_v2/.venv`). |
| Stage 2 (until 2026-11-18) | SkillLLM_v2 Stage-2 (`SkillLLM_v2_stage2/`, package `skillllm_v2`) | | The thesis system: Mistral LoRA anchor, guarded wrapper, taxonomy linking, profile compaction, graph, matching and course recommendation, plus the L01-L12 research evaluation. |
| Stage 2 (from 2026-11-18) | **SkillGraphLM** | `SkillGraphLM/` | The same system under its new name. No behaviour change was intended by the rename; a golden regression run by agent R1 checks this (see Decisions.md D-R1-*). |

The rename was done on branch `rename/skillgraphlm` in a separate git worktree and is delivered as a pull request (D-C20),
so existing checkouts are not changed until the owner merges.

## 3. The naming audit and its caveat

`reports/skillgraphlm/evals/naming_audit/REPORT.md` (a historical record: it was written before the rename and kept
verbatim) has the verdict **ADOPT WITH CAVEAT**:

- The exact strings `SkillGraphLM` and `SkillGraph-LM` were not found on arXiv, OpenAlex, Crossref, the ACL Anthology,
  GitHub, PyPI, npm, Hugging Face or in general web searches (two agents, two dates).
- The **stem "SkillGraph" is crowded**: several 2026 arXiv papers (for example arXiv 2605.12039 and 2604.17503, and
  *SkillGraph-Service*, arXiv 2605.01582, in the same skills/education domain), a career-strategy product, and packages
  and repositories. A reader searching for "SkillGraph" will land on other work; the full descriptive title and one
  disambiguation sentence in the thesis introduction are therefore required.
- **Not done**: trademark registries (USPTO, EUIPO, WIPO) could not be searched from the audit host. A pending USPTO
  application "SKILLGRAPHS" (serial 99842770) appeared in an unverified listing. A formal search is the author's to run
  before any public release, publication or package upload.
- DBLP and Google Scholar were unreachable (bot blocking) and Semantic Scholar was rate limited, so scholarly coverage is
  good but not exhaustive.

The old internal name "SkillLLM" was judged unusable as a research name because it resolves to **Skill-LLM**
(Herandi et al., arXiv 2410.12052), prior work on the same task and dataset. That is one reason the rename was
worthwhile, and it is why Skill-LLM must keep its own name wherever it is cited (section 5).

## 4. Migration table (old to new)

| Thing | Old | New | Notes |
| --- | --- | --- | --- |
| Project directory | `SkillLLM_v2_stage2/` | `SkillGraphLM/` | Stage 1 `SkillLLM_v2/` is unchanged. |
| Python package | `skillllm_v2` | `skillgraphlm` | `src/skillgraphlm/`. |
| Deprecated import alias | n/a | `skillllm_v2` still imports | `src/skillllm_v2/__init__.py` maps `skillllm_v2.x` to the same module object as `skillgraphlm.x` and emits a `DeprecationWarning`; covered by `tests/skillgraphlm/test_legacy_alias.py`. Planned removal after one release cycle. |
| Distribution (pip) name | `skillllm` | `skillgraphlm` | `pyproject.toml`; extras `[model]`, `[eval]`, `[recommend]`, `[test]` unchanged. Nothing was ever published to PyPI. |
| Console script | `skillllm` | `skillgraphlm` | `skillgraphlm extract|doctor|version`. |
| Library facade class | `SkillLLM` | `SkillGraphLM` | `from skillgraphlm import SkillGraphLM`. |
| Legacy extraction wrapper | `SkillLLMv2Pipeline` | `SkillGraphLMPipeline` | `src/skillgraphlm/wrapper.py`. |
| Full inference pipeline | `SkillLLMV2Pipeline` | `SkillGraphLMInferencePipeline` | `src/skillgraphlm/pipeline/inference.py`. The old pair differed only by one letter's case; the new names are distinct. |
| Base exception | `SkillLLMError` | `SkillGraphLMError` | `src/skillgraphlm/errors.py`. |
| Result schema id | `skillllm.extraction/1` | `skillgraphlm.extraction/1` | Consumers that match on the old string must be updated. |
| Environment variables | `SKILLLM_*` and `SKILLLM_V2_*` (for example `SKILLLM_BASE_MODEL`, `SKILLLM_ADAPTERS`, `SKILLLM_V2_GLINER_DEVICE`, `SKILLLM_V2_MISTRAL_ADAPTER`) | `SKILLGRAPHLM_*` (for example `SKILLGRAPHLM_BASE_MODEL`, `SKILLGRAPHLM_ADAPTERS`) | The new names win; the old names are read only as a deprecated fallback and emit a `DeprecationWarning` (implemented so far in `skillgraphlm.cli`). The final wording and the list of variables are fixed in R1's decisions (Decisions.md, D-R1-*); check them before relying on a specific variable. |
| Configs | `configs/skillllm_v2_*.yaml` | `configs/skillgraphlm*.yaml` | For example `skillllm_v2_stage2.yaml` is now `skillgraphlm.yaml`. |
| Scripts | `scripts/*skillllm_v2*.sh` | `scripts/*skillgraphlm*.sh` | Same arguments. |
| Tests | `tests/skillllm_v2/`, `tests/test_skillllm_v2_stage2.py` | `tests/skillgraphlm/`, `tests/test_skillgraphlm.py` | |
| Data directory | `data/skillllm_v2/` | `data/skillgraphlm/` | Content unchanged. |
| Reports directory | `reports/skillllm_v2/` | `reports/skillgraphlm/` | Evaluation outputs under `reports/skillgraphlm/evals/`. |
| On-disk artifacts | `artifacts/skillllm_v2/` | `artifacts/skillgraphlm/` | `artifacts` is a symlink into `/usr/data/models/skillllm-v2-stage2/artifacts`; the directory under it was renamed and a compatibility symlink `skillllm_v2 -> skillgraphlm` was left so old absolute paths keep resolving. |
| Thesis files | `SkillLLM_v2_Thesis.tex/.pdf`, `SkillLLM_references.bib`, `SkillLLM_reference_index.md`, `skillllm_v2_research_refresh*` | `SkillGraphLM_Thesis.*`, `SkillGraphLM_references.bib`, `SkillGraphLM_reference_index.md`, `skillgraphlm_research_refresh*` | `docs/thesis/build.sh` points at the new entry point. The checked-in PDF was **not** rebuilt (no TeX engine on the host), so its title page and running text still show the old name until `bash docs/thesis/build.sh` is run. |

## 5. What intentionally did NOT change, and why

| Kept | Why |
| --- | --- |
| Stage 1 directory `SkillLLM_v2/` and `Experiments/` | Stage 1 is the earlier implementation and the legacy benchmark; its results, configs and the GPU venv (`SkillLLM_v2/.venv`, the only environment with torch + peft + bitsandbytes together) use absolute paths that a rename would break. Docs that cite its results (for example `SkillLLM_v2/results/skillspan_baselines/`) are historically accurate. |
| The prior-work name **Skill-LLM** and bib keys such as `herandi2024skillllm` | Skill-LLM (Herandi et al., arXiv 2410.12052) is someone else's published system. Renaming it would misattribute and break citations. |
| External disk path `/usr/data/models/skillllm-v2-stage2` | It is a location on shared storage that the `artifacts` symlink and other tools point at. Moving it is a separate, reversible operation for the owner. |
| Recommender split hash salt `skillllm-recsys-loop-v1` | Scenarios are assigned to dev and test by `sha256("<salt>:<id>")`. Changing the salt silently moves scenarios between dev and test (a first mechanical pass did this and `test_recommender_loop` caught it, D-C19). It is a frozen protocol value, not branding. |
| Other identity-bearing strings (hashed packet types, cache keys, schema ids that feed hashes) | Anything that is part of a content hash or a token count must not change with the name. R1's audit lists them; the first is the cached-context `packet_type` (D-R1-01, `PACKET_TYPE = "skillllm_v2_cached_context"`), kept because renaming it would change stored content hashes and L07 token counts. |
| Historical filenames and recorded results | Frozen evidence keeps the names it was produced under: per-layer result labels, the naming-audit queries (which really searched "SkillLLM"), historical branch names (`feature/skillllm-v2-research-refresh-20260709`, `skill-llm-v2`), the commit hash `0627abf` of the Stage-1 repository, and the five `docs/SKILLLM_V2_*.md` planning documents (`ARCHITECTURE`, `EVALUATION_PLAN`, `PIPELINE`, `STAGE2_PLAN`, `TRAINING_ORDER`), which other scripts and audit records reference by file name. |
| Pre-registered hypotheses H1-H7 and the L01-L12 contract | Frozen before results existed; not edited for the rename. |

## 6. How to refer to the project

- First mention in a paper or thesis chapter: the full title, then "SkillGraphLM".
- Add one disambiguation sentence in the introduction: SkillGraphLM is unrelated to the SkillGraph line of work cited in
  the related-work chapter, and builds on (not replaces) Skill-LLM [Herandi et al., 2024].
- Code and scripts: `skillgraphlm`. Do not add new references to `skillllm_v2`.
- Stage 1: always "Stage 1 (`SkillLLM_v2`)". Historical Stage-2 state before 2026-11-18: "formerly `SkillLLM_v2_stage2`".

## 7. Open items for the author

1. Run a trademark search (USPTO, EUIPO, WIPO) before any public release or package upload.
2. Decide whether the thesis title page should adopt the full descriptive title above (the current LaTeX title is
   "SkillGraphLM: Provenance-Aware Skill Extraction, ..."; it has not been changed).
3. Rebuild the thesis PDF with a TeX engine; decide when to remove the `skillllm_v2` import alias and the
   `artifacts/skillllm_v2` compatibility symlink.
