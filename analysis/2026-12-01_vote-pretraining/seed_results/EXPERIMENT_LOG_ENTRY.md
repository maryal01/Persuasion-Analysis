Copy of the entry in project/docs/EXPERIMENTS.md (that file is not in git).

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
