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
