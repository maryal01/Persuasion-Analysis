Copy of the entries in project/docs/EXPERIMENTS.md (that file is not in git).

## 2026-12-03 16:20 - T1 vote pretraining: seeds 43 and 44 of five configurations

### Goal
Replace the single-seed (42) comparison with three seeds for: ModernBERT pairwise baseline, vote pretraining + T1, length-matched vote pretraining + T1, ModernBERT + OP replies, two-stage discussion (top) + T1 with OP replies.

### Setup / inputs
Worktree `/data/datasets/tezcanb/work/vp-seeds` (branch `vote-pretraining-seeds` from `origin/vote-pretraining` a783fde). Existing Hub checkpoints reused (`nlp-project-modernbert@<LM / discussion_pairs_top>`, private `...-cmv_vote_pairs_all-pairwise`); dataset `cmv` at Hub `main` (cmv/ files unchanged since 16 Nov), `cmv_discussion` at rev 9329496. 4 x RTX 6000 Ada, one run per GPU, batch 1 x 32 accumulation, no --push. Saved training args of seed-42 runs checked (lr 2e-5, 3 epochs, bf16, pairwise_acc, 500-step evals). Unverified: baseline and vote+T1 flags reconstructed; batch split differs from seed 42.

### Command
`bash jobs/run_t1_seeds_local.sh` (after `bash jobs/run_t1_seeds_local.sh smoke`); `python -I scripts/t1_seed_report.py --out-dir /data/datasets/tezcanb/nlp_outputs/t1_vote_seeds`

### Files changed
`jobs/run_t1_seeds_local.sh`, `scripts/t1_seed_report.py`, `RESULTS.md`, `analysis/2026-12-01_vote-pretraining/README.md` (worktree, uncommitted).

### Outputs
`outputs/<run>-seed43|44/` in the worktree (models, metrics-test.json, scores-*.jsonl); logs, summary.json, table.md in `/data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/`.

### Result summary
Test acc. mean ± std (3 seeds): baseline 67.6 ± 1.2, vote+T1 67.4 ± 0.5, LM vote+T1 67.8 ± 0.3, OP replies 67.7 ± 0.6, two-stage 68.1 ± 0.6. AUROC: 59.0 (n=2), 61.0 (n=2), 59.4, 60.4, 60.7.

### Errors / issues
First launch had an empty seed in the log file names (two seeds shared a log); stopped after 2 minutes, relaunched; old logs in logs/aborted_first_start. Seed-42 AUROC missing for the two unpushed runs.

### Interpretation
No configuration is separated from the baseline; seed spread (up to 2.4 points) exceeds all differences.

### Next step
Commit the worktree branch and push the seed 43/44 metrics and scores to the model repo if the team wants them there (not done).

## 2026-12-03 17:30 - T1 seed 42 rerun for the baseline and vote pretraining + T1 (AUROC recovery)

### Goal
Recover the missing seed-42 AUROC of `cmv --pairwise` and vote_all + T1; check AUROC consistency; update the three-seed statistics.

### Setup / inputs
Checkpoints of the original seed-42 runs are not available (not on the Hub: only `...-cmv` row-wise, 4,096 tokens, and the stage-1 vote model; not on this machine; they were on Scholar), so seed 42 was rerun with the flags of the seed 43/44 runs (`nlp_outputs/t1_vote_seeds/run_seed42.sh`, 2 GPUs).

### Command
`bash /data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/run_seed42.sh`; `python -I scripts/t1_seed_report.py --out-dir /data/datasets/tezcanb/nlp_outputs/t1_vote_seeds`

### Files changed
`scripts/t1_seed_report.py`, `RESULTS.md`, analysis README, `seed_results/` (summary, table, metrics of the reruns, `run_seed42_reruns.sh`).

### Outputs
`outputs/cmv-pairwise/`, `outputs/cmv-pairwise-from-cmv_vote_pairs_all-pairwise/` in the worktree.

### Result summary
Rerun seed 42: baseline acc 67.3 / AUROC 58.4 (log: 67.6); vote+T1 66.9 / 60.0 (log: 67.9). Three-seed: baseline 67.5 ± 1.2 / 58.8 ± 1.1; vote+T1 67.1 ± 0.1 / 60.6 ± 0.6. AUROC checked against sklearn on 12 local runs (max diff 1e-16); same compute_metrics definition for row-wise and pairwise models.

### Errors / issues
The reruns do not reproduce the original accuracies (-0.3, -1.0), so original and rerun seed-42 values are different runs; the statistics use the reruns. Flags of the originals were reconstructed, so equivalence is unverified. A first doc-update script crashed half way (README not updated) and a partial commit was pushed; fixed in the next commit.

### Interpretation
Run-to-run noise at a fixed seed is about as large as the differences between configurations; vote pretraining's higher AUROC (+1.8 over the baseline mean) is the only consistent shift, small against std 0.6-1.1 with n=3.

### Next step
Optional: push the seed 42-44 metrics to the model repo (not done).
