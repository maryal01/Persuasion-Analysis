Copy of the entry in project/docs/EXPERIMENTS.md (not in git).

## 2026-12-03 19:00 - Report tables: filling the empty cells (T1 timing AUROC, T2 F1, T5 date rows)

### Goal
Fill the `--` cells of the T1, T2 and T5 report tables from existing outputs; run only what is missing.

### Setup / inputs
Worktree `/data/datasets/tezcanb/work/fill-tables` (branch `fill-report-tables`: `origin/main` 12c851d plus `vote-pretraining-seeds`). T5: the three cells were already produced in `analysis/2026-12-02_t5_date_rows/` (main) and not rerun (ferrari is not reachable from porsche: no DNS). T2 LR: `listener_baseline.py` extended with F1. T2 MB: eval-only of the existing Hub model. T1 timing: new script; no earlier code existed (only the 65.5 in the vote-pretraining README); the first-comment feature reproduces it.

### Command
See `analysis/2026-12-03_fill-report-tables/README.md` (Run).

### Files changed
`scripts/t1_t2/listener_baseline.py` (F1 metric), `analysis/2026-12-03_fill-report-tables/` (README, `t1_timing_baseline.py`, `results/`), `RESULTS.md`. Not committed.

### Outputs
`outputs/ddo_switch-record-earlier/` (worktree), `/data/datasets/tezcanb/nlp_outputs/fill_tables/`.

### Result summary
T1 timing AUROC 0.650; T2 F1: 0.154, 0.175, 0.164 (LR), 0.244 (MB record earlier, AUROC 0.767); T5: 0.731, 0.722, 0.673 (from main).

### Errors / issues
`python -I` cannot import `scripts/common` (train_delta.py of this branch), so the evaluation ran without `-I`. The first LR run crashed on the missing `f1` title in `METRIC_TITLES` (fixed). Profile LR AUROC 0.6768 vs 0.678 in the table.

### Interpretation
The reruns reproduce the AUROCs already in the tables (0.643, 0.674, 0.767, 65.5%), so the new cells use the same inputs and splits as the filled ones. Timing AUROC 0.650 exceeds the text models' 0.648.

### Next step
Commit and push the branch if wanted.

## 2026-12-04 12:00 - Sources of two first-experiment numbers (vote model no T1 training, longer reply wins)

### Goal
Give a source to 58.2 / 22.4 (vote model on T1 without T1 training) and 69.2% (longer reply wins on the vote test set).

### Setup / inputs
Eval-only of the Hub model `nlp-project-modernbert-cmv_vote_pairs_all-pairwise` on `cmv` (GPU 0 of porsche, fp32, batch 1, code a783fde); a count over the test split of `cmv_vote_pairs_all@511ad19`.

### Command
See `analysis/2026-12-03_fill-report-tables/README.md`, last section.

### Files changed
`analysis/2026-12-03_fill-report-tables/` (README, `vote_test_longer_reply_wins`, `vote_test_length_baseline.py`, one metrics JSON).

### Outputs
`/data/datasets/tezcanb/work/vp-seeds/outputs/cmv-pairwise-eval-from-cmv_vote_pairs_all-pairwise/`; log in `/data/datasets/tezcanb/nlp_outputs/fill_tables/`.

### Result summary
58.19 / 22.22 (AUROC 0.5303); longer reply wins 69.19 (delta 69.98, votes 68.00). Both match the README (shorter won 22.4 vs 22.2).

### Errors / issues
None. ferrari is not reachable from porsche (SSH key missing), so nothing ran there.

### Interpretation
The README numbers are reproducible.

### Next step
Commit; decide whether to use the original seed-42 AUROCs from the job logs (0.5950, 0.6062).

## 2026-12-04 15:30 - T2 voting history in three seeds; T1 baseline and vote + T1 in the Scholar setup

### Goal
Replace the single-run cell MB (text + earlier voting history) by three seeds in one setup; check whether the Scholar setup changes the T1 rows.

### Setup / inputs
T2: `ddo_switch --voter-record earlier`, seeds 42 (ferrari), 43, 44 (porsche), 2 GPU DDP, code of commit c96f733 (resumed runs used the later main version; the diff is dataset loading and environment checks only). T1: ferrari, code a783fde, `--gradient-checkpointing`, 2 GPU. Ferrari reached with `~/.ssh/id_ed25519_claude_ferrari`.

### Command
See the added sections of `analysis/2026-12-03_fill-report-tables/README.md`; `jobs/run_t1_original_setup.sh`.

### Files changed
`RESULTS.md`, analysis README, `results/t2_record_earlier_seeds/`, `jobs/run_t1_original_setup.sh`.

### Outputs
Porsche `outputs/ddo_switch-record-earlier-seed43|44`; ferrari `/data/tezcanb/persuasion/work/t2-seed42/` and `/data/tezcanb/persuasion/work/vp-orig-setup/`.

### Result summary
T2: AUROC 0.766 +- 0.015, F1 0.256 +- 0.024. T1 in the Scholar setup: baseline 67.6 +- 1.3 / 59.4, vote + T1 67.3 +- 1.1 / 60.7, seed 42: 67.1 and 67.0.

### Errors / issues
T2 seeds were briefly relaunched on 1 GPU and then returned to 2 GPU at the user's request; the single-GPU launch was stopped within seconds. All three T2 runs were resumed from checkpoints after being stopped (seeds 43/44 at step 2000, seed 42 at step 500). A first doc-update script stopped half way on a non-matching line; fixed.

### Interpretation
The seed-42 rerun in the Scholar setup does not reproduce the original logs either, so the gap is not caused by DDP or checkpointing.

### Next step
Commit; when the Scholar eval-only branches appear, compare the original models' scores with the reruns.
