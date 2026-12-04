# AGENTS.md

Shared instructions for everyone (and every coding agent) working in this repository. Personal or machine-specific settings (local data paths, local environments, personal preferences) stay out of this file; use an untracked `AGENTS.local.md` / `CLAUDE.local.md`.

## Project

CS577 (NLP) course project **"Who Changes Their Mind?"**: predict persuasion from the arguments and a description of the listener, on Reddit r/changemyview (Webis-CMV-20) and debate.org (DDO).

Research questions: (1) can we predict whether a listener changes their mind, given arguments and a listener description; (2) how much comes from the text vs. the listener, and does it transfer between platforms; (3) stretch: do predictions match real audiences on unseen debates.

| Task | Definition | Status |
|---|---|---|
| T1 CMV persuasion | score both replies of a (delta, no-delta) pair; the delta reply should score higher | done on `cmv` of Hub branch `main` (split by OP, 1,074 test pairs; seed 42, `RESULTS.md`): ModernBERT-base 67.3% row-wise and 67.6% pairwise (`--pairwise`), against 52.9% for the longer reply and 65.5% for the earlier one. Pretraining on Reddit vote pairs, length-matched vote pairs, or vote then case/discussion pairs ends at 67.5-68.6% after T1 training, within the ±2.8-point interval (`analysis/2026-12-01_vote-pretraining/`). With three seeds (42 to 44) of five of these configurations the pairwise baseline is 67.5 ± 1.2% and the four others 67.1 to 68.1%: none is separated from the baseline. The first run (66.1%) used the older split by post on branch `t1-t2` |
| T2 DDO persuasion | decided voter: did they switch; tied voter: Pro/Con/Tie after | done (ModernBERT-base, three seeds; `RESULTS.md`): `ddo_switch` AUROC 0.708 text only, 0.744 with the voter's self-reported profile, 0.764 with T3 labels filled in where the voter reported none; `ddo_undecided` macro-F1 0.374 text only and 0.380 with the profile, against 0.382 for the year of the debate alone. Not done: Longpre et al. (2019) retrained on our splits |
| T3 Audience profiling | predict a person's stance on broad dimensions from their activity | done (`RESULTS.md`): six labels from a user's text, macro-F1 0.395 for ModernBERT-base (three seeds) against 0.416 for TF-IDF; inferred profiles for all DDO users with text are in `ddo_profiles_inferred`, and for the authors of the CMV posts of the common format in `cmv_profiles_inferred` (Hub branch `t3`) |
| T4 DDO vote prediction | per voter, which debater they side with, after Durmus & Cardie (2018): Task 1 (religion, who persuaded a voter who changed sides) and Task 2 (politics, who gets more points) | done (`RESULTS.md`, `analysis/2026-11-30_t4-vote-prediction/`): in 5-fold cross-validation, a head on frozen Pro and Con embeddings plus the voter's information beats the voter's information alone by 3.4 accuracy points on Task 2 (95% interval 0.8 to 6.1, p = 0.012; 1,480 votes) and by 2.6 on Task 1 (−2.1 to 7.2; 745 votes), AUROC +0.027 and +0.049 (p = 0.05 to 0.06); a fine-tuned ModernBERT with the ideology written into the text stays at chance (48%). Not done: the paper's lexicon features |
| T5 CMV malleability | from the OP's post and history, predict whether they award any delta; also with the discussion up to the OP's first award | done (`RESULTS.md`, `docs/T5_report.md`, `analysis/2026-11-30_t5_delta_count/`, `analysis/2026-12-01_t5b-thread-runs/`), on three test sets that are not comparable with each other. Before the discussion, 770 posts with author features: AUROC 0.593 for ModernBERT-base on the post, 0.706 with the LIWC and Receptiviti features, 0.726 for logistic regression on Receptiviti alone (the features may include later writing). 923 posts of repeat posters: the counts of the OP's earlier posts and delta awards raise ModernBERT from 0.642 to 0.704; the history text adds nothing to the counts. With the discussion (2,588 threads, three seeds): 0.715, against 0.665 for the date and thread shape without text; 0.737 for the six-model ensemble with the date |
| RQ2 transfer | CMV and DDO in one format (claim, position before, the other side's arguments); train on one platform, test on the other; train on both | done, text only and with the inferred profile (three seeds each; `RESULTS.md`): weak transfer in both directions, above a length-only baseline; CMV data does not help on DDO; the profile adds 0.026 to 0.036 AUROC on DDO and nothing on CMV |

Training runs on Purdue RCAC Gilbreth (`train.sub`) or Scholar (`scholar.sub`). Hugging Face org `nlp-final-project11` holds the datasets (`persuasion-datasets`: branch `main` has the current `cmv` and the thread configs, `t1-t2` the vote, case and discussion pair configs and an older `cmv` split by post, `rq2` and `t3` the common-format and profile configs; the `ddo*` configs are the same on `main` and `t1-t2`) and the models: `train_delta.py --push` writes a private repo `nlp-project-modernbert-<run>`, `--push-branch` uploads the final model once to branch `<run>` of the public repo `nlp-project-modernbert` (load as `nlp-project-modernbert@<run>`; the vote experiments are there).

## Where to look first

`main` can be stale and work lives on branches. Before saying a task is done or not: `git fetch origin && git branch -a -vv && git log --all --oneline --graph | head -30`, then read `README.md` and `RESULTS.md`. The table above can be out of date; update it when it changes.

## Structure

```
README.md  RESULTS.md  requirements.txt  setup.sh  AGENTS.md  CLAUDE.md
scripts/      commands you run, one folder per task: t1_t2/, t3/, t4/, t5/ (+ common/ for code shared by tasks)
jobs/         Slurm files (train.sub)
analysis/     one folder per analysis: <YYYY-MM-DD>_<name>/ with a README.md
notebooks/    exploration only
```

- No loose scripts in the repo root; put new files in one of the folders above. The one exception is `setup.sh`: the course asks for a `setup.sh` that sets the environment up with uv, so it sits at the top level and calls `scripts/setup.sh`, which does the work.
- Scripts live in the folder of their task (`scripts/t5/build_dataset.py`, `scripts/t5/train.py`, ...); code used by several tasks goes to `scripts/common/` instead of being copied. The T1/T2 scripts (`create_dataset.py`, `train_delta.py`, `predict.py`) still sit directly in `scripts/` and move to `scripts/t1_t2/` in a separate PR after the structure PR is merged.
- Within a task, the dataset is a CLI argument (`--dataset-config`), not a copied script. Splits are grouped (by post / debate; by person for T3/T5) and use one shared split function.
- Add a `src/` package and `tests/` once code is shared between several scripts.
- An analysis README has a Status line and Goal, What it does, Run (exact command), Results, Notes. Outputs and data stay out of git. Say so when a statistic comes from a sample.
- Results go into `RESULTS.md` (one row per finished run: numbers, seed, model repo, job id).

## Git

- Start from an up-to-date `main` (`git pull origin main`). **New piece of work = new branch**; never commit directly to `main`. Name it after the work (`audience-dimensions`, `repo-structure`). Keep one purpose per branch.
- Merge through pull requests. Put the task in the PR title (`T3: audience dimensions and activity cut-off`) and link the task's issue (`Refs #3`, `Closes #3`). Branch names are temporary; PRs and issues are the history.
- A merged branch is finished; follow-up work starts a new branch from `main`.
- New or rebuilt Hugging Face dataset configs go to a Hub branch (e.g. `t1-t2`), not the dataset repo's `main`.
- Never commit data, checkpoints, caches or tokens. Read tokens from the environment (`HF_TOKEN`). Never force-push shared branches.

## Gilbreth (RCAC)

Environment at `$RCAC_SCRATCH/persuasion-env`; submit with `sbatch -A <account> train.sub <config>` from a clone on scratch (setup in the header of `train.sub`). Heavy work only through `sbatch`, not on login nodes. Scratch is purged after 60 days: keep results elsewhere. Run `--smoke` before a long job.

## Code and reporting

- Scripts start with a docstring (what it does, usage example), use type hints and descriptive names, take paths as CLI arguments and read large files as streams.
- State assumptions you have not verified, with the results that depend on them. Do not hard-code values a dataset or library defines (label names, class order, split sizes). Do not hide negative results.
