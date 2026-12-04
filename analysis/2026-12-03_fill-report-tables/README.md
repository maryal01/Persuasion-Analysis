# Report tables: the empty cells of the T1, T2 and T5 tables

**Status:** done (3 December 2026).

## Goal
Fill the cells of the paper's three result tables that were `--`: the AUROC of the T1 reply-timing baseline, the F1 of the
switched class of three T2 logistic regressions and of ModernBERT with the earlier voting history, and the three T5
"post + audience + date" cells. Recover them from existing runs where possible, otherwise run the same recipe.

## What it does
| cell | how it was obtained |
|---|---|
| T1 LR (reply timing) AUROC | new `t1_timing_baseline.py`: logistic regression on log(1 + seconds from the post to the branch's first comment), rows and splits of Hub `cmv`, times from `pairs.jsonl` (pair_id = line index) |
| T2 LR (initial stance + year), LR (profile), LR (earlier voting history): F1 | `scripts/t1_t2/listener_baseline.py` now also reports the F1 of the switched class at the model's own decision (score above 0, class-weighted LR); C is still chosen on validation AUROC |
| T2 MB (text + earlier voting history): AUROC and F1 | first an evaluation only of the existing Hub model (seed 42, AUROC 0.7671, F1 0.2441); replaced by three trainings (seeds 42, 43, 44) in one setup, see the last sections |
| T5 LR / MB with the author features, MB with the history text, each + date | not run: already in `analysis/2026-12-02_t5_date_rows/` (main); copied |

## Run
```bash
# T1 timing (CPU, about 1 minute)
python -I analysis/2026-12-03_fill-report-tables/t1_timing_baseline.py \
    --pairs /data/datasets/tezcanb/nlp_datasets/webis_cmv_20/pairs.jsonl.bz2 --output results/t1_timing.json
# T2 logistic regressions (CPU, 1 minute; users.json of the DDO corpus)
python scripts/t1_t2/listener_baseline.py --users /data/datasets/tezcanb/nlp_datasets/ddo_debate_org/users.json --output results/listener_baseline_f1.json
# T2 ModernBERT with the earlier voting history, evaluation only (1 GPU, about 15 minutes; not with -I: it imports scripts/common)
CUDA_VISIBLE_DEVICES=0 python scripts/train_delta.py --dataset-config ddo_switch --voter-record earlier --bf16 \
    --eval-only nlp-final-project11/nlp-project-modernbert-ddo_switch-record-earlier
```
Environment: `/data/datasets/tezcanb/conda_envs/persuasion_analysis_cu126`, `HF_TOKEN` set, caches under `/data/datasets/tezcanb/cache`.

## Results
| table | cell | value |
|---|---|---|
| T1 | LR (reply timing), test AUROC | **0.650** (pairwise accuracy 65.55%, as the 65.5 of the vote-pretraining README) |
| T2 | LR (initial stance + year), F1 | **0.154** (AUROC 0.643) |
| T2 | LR (profile), F1 | **0.175** (AUROC 0.677) |
| T2 | LR (earlier voting history), F1 | **0.164** (AUROC 0.674) |
| T2 | MB (text + earlier voting history), 3 seeds | AUROC **0.766 ± 0.015**, F1 **0.256 ± 0.024** (seeds 42/43/44: AUROC 0.766 / 0.751 / 0.781, F1 0.234 / 0.252 / 0.281; see the last sections) |
| T5 | LR (post + audience + date), author features | 0.731 |
| T5 | MB (post + audience + date), author features | 0.722 ± 0.004 (3 seeds) |
| T5 | MB (post + history text + date), 2,588 test posts | 0.673 ± 0.001 (3 seeds) |

Timing variants (same protocol): first comment 0.650 / pairwise 65.55%; first and last comment 0.683 / 69.7%; with the comment count 0.680 / 69.6%.

## Notes
- **Consistency checks:** the reruns reproduce the AUROC already in the paper tables (LR 0.643, 0.674; MB 0.767; timing pairwise 65.5%). The profile LR gives 0.6768, the table shows 0.678 (the listener-baseline README, 0.001 higher); the F1 comes from the rerun.
- **F1 protocol:** the F1 of the switched class at the model's own decision. ModernBERT: argmax of a class-weighted loss, as in `train_delta.py`; LR: `class_weight="balanced"`, decision score above 0. No threshold is tuned on validation for either; "existing threshold selection protocol" was read as this.
- **Voting history:** for LR the record counts only training debates from earlier years (`record_past`); for ModernBERT `--voter-record earlier`. 60.7% of the test rows have an earlier record (the same coverage in both).
- **T1 timing AUROC 0.650 is higher than the text models' 0.648.** It is a row-wise AUROC pooled over posts and the timing feature is a strong cue (the branch that answers earlier wins in 65.5% of the pairs). Not a text result.
- **Seed:** the T2 ModernBERT cell is one run (seed 42), the T2 LR cells and the T1 timing cell are deterministic. The T5 cells were not rerun here and come from `analysis/2026-12-02_t5_date_rows/` (run on ferrari; their models and logs are not on this machine).
- Outputs of the evaluation run: `outputs/ddo_switch-record-earlier/` in the worktree; log in `/data/datasets/tezcanb/nlp_outputs/fill_tables/`.

## Sources of two first-experiment numbers (added 4 December 2026)
The vote-pretraining README, section 1, gave two numbers without a recomputable source; both were reproduced.

| number | README | recomputed | how |
|---|---|---|---|
| vote model, no T1 training: T1 pairwise acc. / shorter won | 58.2 / 22.4 | 58.19 / 22.22 (AUROC 0.5303) | `train_delta.py --dataset-config cmv --pairwise --eval-only --init-model nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise --batch-size 1 --save-scores` (fp32 as in the README command, 1 GPU, branch `vote-pretraining` code `a783fde`); metrics in `results/t1_vote_model_no_t1_training_eval_only_metrics.json` |
| longer reply wins on `cmv_vote_pairs_all` test (9,693 pairs): all / delta / votes | 69.2 / 70.0 / 68.0 | 69.19 / 69.98 / 68.00 | `vote_test_length_baseline.py --revision 511ad19` (words as `train_delta.py` counts them); output in `results/vote_test_longer_reply_wins.txt` |

The shorter-won value differs by 0.2 points (about one pair) from the README; the cause was not investigated (fp32 numerics or the code of that time).

## T2 voting history, three seeds (added 4 December 2026)
`train_delta.py --dataset-config ddo_switch --voter-record earlier --bf16 --seed <S>`, 2 GPUs (DDP), 4 rows per GPU x 4 accumulation = 32 rows per step, 4,096 tokens, no gradient checkpointing, best checkpoint by validation AUROC. Seed 42 on ferrari (RTX PRO 6000 Blackwell), seeds 43 and 44 on porsche (RTX 6000 Ada). All three were stopped once and resumed from their last checkpoint (the code resumes from `checkpoint-*`). Metrics: `results/t2_record_earlier_seeds/`. The Hub model (single GPU, A100) gave 0.7671 / 0.2441, close to the seed-42 retrain (0.7662 / 0.2344).

## T1 pairwise baseline and vote pretraining in the setup of the Scholar jobs (sensitivity, not in the table)
2 GPUs DDP, 1 x 16 accumulation, gradient checkpointing on (ferrari, `jobs/run_t1_original_setup.sh`). Test pairwise acc. / AUROC for seeds 42, 43, 44: baseline 67.13 / 58.77, 69.13 / 59.64, 66.57 / 59.64 (67.6 +- 1.3 / 59.4); vote + T1 67.04 / 60.26, 68.48 / 60.79, 66.29 / 61.13 (67.3 +- 1.1 / 60.7). Seed 42 does not reproduce the original job logs (67.6, 67.9) either, so DDP and checkpointing are not what separates the original from the reruns. The T1 table uses the single-GPU runs.
