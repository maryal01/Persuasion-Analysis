# T5b: does the OP award a delta, given the post and its discussion (thread runs)

**Status:** done. Runs of 12-28 November 2026; the numbers of the runs on the Hub were recomputed from their saved scores on 1 December 2026. The report uses them in Tables `tab:t5` (T5b rows) and `tab:seeds` and in "Where the thread model's signal comes from".

## Goal
T5b: does the OP of a CMV post award any delta, given the post and the discussion up to the OP's first award attempt? Questions:
1. How well does ModernBERT predict the outcome from the post and the discussion, beyond what the posting date and the thread's shape give without any text?
2. Does the OP's earlier CMV writing (the listener), put in front of the post, help?
3. On repeat posters, what do the other users' comments, the OP's own replies and the OP's earlier threads each add?
4. Does starting from the vote model (`analysis/2026-12-01_vote-pretraining`, branch `vote-pretraining`) help?
5. Where does the signal come from: year, threads where the OP never replied, cut threads, input length?

The label is the same as in T5a: DeltaBot confirmed a delta the OP awarded (`analysis/2026-11-02_t5_label_and_text`). The post-only and post + history models of T5b (no discussion) are in `analysis/2026-11-23_t5_thread_history` (both on branch `t5-malleability`).

## What it does
### Datasets
All in `nlp-final-project11/persuasion-datasets` (private), Hub branch `main`. The discussion is the post's comments in time order as `OP: ...` / `User 3: ...` turns, cut right before the OP's first award attempt (a comment with a delta symbol or one DeltaBot answered), so a delta thread holds the comment that earned the delta but not the award. Bot comments, `Edit:` notes and paragraphs that mention a delta are removed.

| config | Hub commit (date) | train / val / test | test delta | `original` | `reply` |
|---|---|---|---|---|---|
| `cmv_thread` | `f8b9a58` (11 Nov) | 30,530 / 3,756 / 3,704 | 34.8% | post | discussion; split by post, no length control |
| `cmv_thread_matched`, first build | `a1d18ad` (12 Nov; replaced 15 Nov) | 30,494 / 3,713 / 3,783 | 33.7% | post | each no-delta thread cut to a turn count drawn at random from the delta threads, all threads kept; split by OP |
| `cmv_thread_matched` | `70d86c2` (15 Nov) | 21,048 / 2,608 / 2,588 | 49.2% | post | each delta thread's turn count goes to one no-delta thread with at least that many turns, which is cut to it; the other no-delta threads are dropped; split by OP |
| `cmv_thread_history` | `483f96b` (15 Nov) | same rows | 49.2% | OP's earlier CMV texts (before the post, not edited at or after it; newest 40,000 characters) `[SEP]` post | as `cmv_thread_matched` |
| `cmv_thread_own_history` | `93f67f0` (16 Nov) | 8,446 / 999 / 923 | 49.3% | OP's earlier posts with their threads `[SEP]` post | other users' comments only |
| `..._base` | `0bf3ddf` (16 Nov) | same rows | | post | other users' comments only |
| `..._replies` | `77c2ff5` (16 Nov) | same rows | | post | the discussion with the OP's replies |
| `..._curated` | `ff29409` (24 Nov) | same rows | | chosen history (past exchanges, delta awards first; titles of 20 newest posts; a summary line) `[SEP]` post | other users' comments only |
| `..._top10_base` | `a418cab` (24 Nov) | 6,486 / 999 / 923 | | post | the 10 highest-scored other users' comments |
| `..._top10` | `70fed35` (24 Nov) | 6,486 / 999 / 923 | | history `[SEP]` post | the 10 highest-scored other users' comments |

The repeat-poster configs (`cmv_thread_own_history*`) are posts whose OP has earlier posts; 751 of their 923 test posts are also `cmv_thread_matched` test posts. The `top10` training splits leave out delta threads whose delta comment is not among the 10, with one no-delta thread for each.

Builders (`scripts/create_dataset.py`): the first `cmv_thread` and `cmv_thread_matched` are committed on branch `cmv-thread-dataset` (`eb64ee3`); the current `cmv_thread_matched` and `cmv_thread_history` on the local branch `cmv-malleability-history` (`db4ff6b`, not pushed); the `cmv_thread_own_history*` builders are uncommitted in that working copy.

### Training
`scripts/train_delta.py` (row-wise, class-weighted cross-entropy) on ModernBERT-base: 8,192 tokens, `--truncation-side left` (an over-long input loses its oldest history and comments, not the post or the end of the thread), bf16, learning rate 2e-5 (except the learning-rate runs), linear schedule, 3 epochs, 32 rows per optimizer step, evaluation every 500 steps, best checkpoint by validation AUROC. The runs on the Hub used 2 GPUs (1 row per GPU, 16 accumulation steps), as their `training_args.bin` and model cards show, i.e. `jobs/scholar.sub` (2 x A40 on Scholar); the cluster of the job-log runs was not recorded; `--seed`, `--save-scores` and `scripts/combine_scores.py` are on branch `vote-pretraining` (`af94c30`).

| runs | data | seeds | where the numbers come from |
|---|---|---|---|
| learning rate 2e-5, 3e-5, 4e-5 | first `cmv_thread_matched` | 42 | job logs |
| `cmv_thread_matched`, `cmv_thread_history` (earlier code) | current | 42 | job logs; no saved scores |
| `cmv_thread_matched-seed{43,44,45}`, `cmv_thread_history-seed{43,44,45}` | current | 43-45 | private repos `nlp-final-project11/nlp-project-modernbert-<run>` with `scores-{validation,test}.jsonl` |
| `cmv_thread_matched-from-cmv_vote_pairs_all-pairwise` | current | 42 | same; starts from the first vote model |
| `cmv_thread_own_history`, `_base`, `_replies`, `_curated`, `_top10_base` | repeat posters | 42 | job logs; `_top10` did not run (disk full) |

## Run
Datasets (Webis-CMV-20 `threads.jsonl` in `cmv/`, from the working copy of `cmv-malleability-history`):
```bash
python scripts/create_dataset.py --sources cmv_thread_matched cmv_thread_history
python scripts/create_dataset.py --sources cmv_thread_own_history cmv_thread_own_history_top10 cmv_thread_own_history_curated
```
Training, from a clone on Scholar scratch (branch `vote-pretraining`, `HF_TOKEN` exported; the command lines were not kept, these follow the run names and the saved training arguments):
```bash
for seed in 43 44 45; do
  sbatch jobs/scholar.sub cmv_thread_matched --truncation-side left --bf16 --seed $seed --save-scores --push
  sbatch jobs/scholar.sub cmv_thread_history --truncation-side left --bf16 --seed $seed --save-scores --push
done
sbatch jobs/scholar.sub cmv_thread_matched --truncation-side left --bf16 --save-scores --push \
  --init-model nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise
sbatch jobs/scholar.sub cmv_thread_own_history --truncation-side left --bf16   # and _base, _replies, _curated, _top10_base
```
At the time, `train_delta.py` read 8,192 tokens by default and named `--init-from` `--init-model` (run names `-from-<model>`); `--push` wrote each run to its own private repo `nlp-project-modernbert-<run>`, as it still does. With the current script the same runs need `--max-length 8192` and `--init-from`, and their names become `<config>-len8192[-init-<model>]-seed<n>`.

Every number of sections 2-4 (about 10 minutes on one core; downloads the scores and the two configs' validation and test splits):
```bash
python analysis/2026-12-01_t5b-thread-runs/thread_analysis.py
```

## Results
Test AUROC. Intervals: 95%, 2,000 bootstrap resamples of test OPs (1,816 OPs, at most 21 threads each); paired differences use the same resamples. A single run on the 2,588 test threads has an interval of about ±0.021; on the 923 repeat-poster threads about ±0.035.

### 1. The first builds
| data | input | test AUROC |
|---|---|---|
| first `cmv_thread_matched` (3,783 test threads) | ModernBERT, lr 2e-5 | 0.755 |
| | ModernBERT, lr 3e-5 | 0.745 |
| | ModernBERT, lr 4e-5 | 0.751 |
| | date + thread shape, no text (logistic regression) | 0.714 |
| | date alone / thread shape alone | 0.664 / 0.661 |

In the first build, no-delta threads were cut to a random delta thread's turn count, so they ended up shorter (median 12 comments against 16 for delta threads): the shape alone gave 0.661, and the model's 0.755 was only 0.04 above the no-text baseline. The current `cmv_thread_matched` matches the turn counts pair by pair and balances the classes. No run on `cmv_thread` is recorded.

### 2. Post + discussion, and the OP's history
| run | seed | val AUROC | test AUROC [95%] |
|---|---|---|---|
| `cmv_thread_matched` (earlier code; job log: accuracy 65.5%, F1 0.678) | 42 | - | 0.701 |
| `cmv_thread_matched-seed43` | 43 | 0.702 | 0.703 [0.681, 0.724] |
| `cmv_thread_matched-seed44` | 44 | 0.707 | 0.723 [0.702, 0.743] |
| `cmv_thread_matched-seed45` | 45 | 0.715 | 0.719 [0.698, 0.739] |
| mean of seeds 43-45 | | | 0.715 (sd 0.011) |
| `cmv_thread_history` (earlier code; job log: accuracy 65.0%, F1 0.643) | 42 | - | 0.712 |
| `cmv_thread_history-seed43` | 43 | 0.713 | 0.721 [0.699, 0.742] |
| `cmv_thread_history-seed44` | 44 | 0.714 | 0.713 [0.691, 0.734] |
| `cmv_thread_history-seed45` | 45 | 0.724 | 0.718 [0.698, 0.740] |
| mean of seeds 43-45 | | | 0.717 (sd 0.004) |
| `cmv_thread_matched-from-cmv_vote_pairs_all-pairwise` | 42 | 0.701 | 0.691 [0.668, 0.712] |

Seed agreement (Spearman correlation of test scores): 0.83-0.86 between `cmv_thread_matched` seeds, 0.82-0.84 between `cmv_thread_history` seeds, 0.80 on average between the two configs, 0.78-0.87 between the vote-model start and the `cmv_thread_matched` seeds.

### 3. Ensembles, the date and the thread's shape
Ensembles average the runs' scores, each standardized on validation; logistic regressions are fit on validation. Thread shape: number of turns, characters, the OP's turns and their share of the turns.

| input | test AUROC [95%] |
|---|---|
| posting date | 0.642 [0.618, 0.666] |
| thread shape | 0.605 [0.582, 0.628] |
| date + thread shape (no text) | 0.665 [0.643, 0.689] |
| `cmv_thread_matched` ensemble (seeds 43-45) | 0.726 [0.705, 0.746] |
| `cmv_thread_history` ensemble (seeds 43-45) | 0.730 [0.709, 0.751] |
| all six runs | 0.733 [0.713, 0.754] |
| `cmv_thread_matched` ensemble + date | 0.730 [0.709, 0.751] |
| `cmv_thread_history` ensemble + date | 0.734 [0.712, 0.755] |
| all six + date | **0.737** [0.715, 0.757] |
| all six + date + thread shape | 0.737 [0.716, 0.758] |

| paired difference | AUROC [95%] |
|---|---|
| ensemble - single run, `cmv_thread_matched` | **+0.011 [+0.009, +0.013]** |
| ensemble - single run, `cmv_thread_history` | **+0.013 [+0.011, +0.015]** |
| `cmv_thread_history` - `cmv_thread_matched`, mean of single runs | +0.003 [-0.007, +0.013] |
| `cmv_thread_history` - `cmv_thread_matched`, ensembles | +0.004 [-0.006, +0.015] |
| all six - `cmv_thread_history` ensemble | +0.004 [-0.002, +0.009] |
| + date, `cmv_thread_matched` ensemble | +0.005 [-0.005, +0.014] |
| + date, `cmv_thread_history` ensemble | +0.004 [-0.004, +0.012] |
| + date, all six | +0.003 [-0.005, +0.011] |
| + thread shape, `cmv_thread_matched` ensemble + date | +0.000 [-0.001, +0.002] |
| vote-model start - mean of the `cmv_thread_matched` seeds | **-0.024 [-0.035, -0.012]** |
| `cmv_thread_matched` ensemble - no text | **+0.061 [+0.037, +0.083]** |
| `cmv_thread_history` ensemble - no text | **+0.065 [+0.042, +0.087]** |

### 4. Where the signal comes from (ensembles of seeds 43-45)
| subgroup | threads | delta rate | `matched` ens. | `history` ens. | no text |
|---|---|---|---|---|---|
| 2013 | 573 | 34% | 0.744 | 0.730 | 0.637 |
| 2014 | 559 | 38% | 0.701 | 0.711 | 0.580 |
| 2015 | 459 | 56% | 0.674 | 0.703 | 0.643 |
| 2016 | 500 | 53% | 0.675 | 0.668 | 0.565 |
| 2017 | 497 | 69% | 0.677 | 0.666 | 0.535 |
| within-year mean (weighted by threads) | 2,588 | | 0.696 | 0.697 | |
| OP has earlier CMV texts | 1,564 | 49% | 0.717 | 0.719 | |
| OP has none | 1,024 | 49% | 0.739 | 0.746 | |
| OP never replied in the thread | 442 | 35% | 0.837 | | 0.811 |
| OP replied 1-2 times | 602 | 50% | 0.717 | | |
| OP replied 3 or more times | 1,544 | 53% | 0.682 | | |
| OP replied at least once | 2,146 | | 0.692 [0.669, 0.715] | 0.699 [0.675, 0.722] | 0.621 [0.595, 0.647] |
| post + thread up to 2,048 tokens (characters / 4) | 945 | 47% | 0.742 | 0.749 | |
| 2,048-8,192 tokens | 1,279 | 52% | 0.714 | 0.717 | |
| over 8,192 tokens (oldest comments cut) | 364 | 47% | 0.723 | 0.722 | |
| delta vs no-delta threads cut to the matched length | 2,543 | | 0.724 [0.703, 0.745] | | 0.665 |
| delta vs no-delta threads that ended on their own | 1,318 | | 0.764 [0.689, 0.835] | | 0.676 |

- The history adds +0.003 [-0.012, +0.018] where the OP has earlier texts (median 23 items) and +0.006 [-0.006, +0.018] where they have none (`[no history]`); the delta rate is the same in both groups (49.2% / 49.1%).
- Threads where the OP never replied: date alone 0.740, thread shape alone 0.713. Delta threads there are shorter (median 4 comments against 7) and later (median year 2015 against 2014): the OP's first comment was the award, so the thread stops early.
- 1,270 of the 1,315 no-delta test threads were cut to a delta thread's turn count; no delta thread was cut.

### 5. Repeat posters (`cmv_thread_own_history*`, 923 test threads, one seed each, job logs)
| config | `original` | `reply` | test AUROC | accuracy | F1 (delta) |
|---|---|---|---|---|---|
| `_base` | post | other users' comments | 0.630 | 58.1% | 0.665 |
| `_top10_base` | post | 10 highest-scored other users' comments | 0.635 | 57.5% | 0.469 |
| `_curated` | chosen history `[SEP]` post | other users' comments | 0.669 | 62.4% | 0.601 |
| `_replies` | post | the discussion with the OP's replies | 0.675 | 63.2% | 0.653 |
| `cmv_thread_own_history` | history `[SEP]` post | other users' comments | **0.680** | 63.4% | 0.582 |
| `_top10` | history `[SEP]` post | 10 highest-scored | not run | | |

On the same 923 posts, logistic regression on the posting date alone reaches 0.645 [0.600, 0.684] (`analysis/2026-11-23_t5_thread_history`).

### Summary
- **Post + discussion predicts the outcome with 0.715 AUROC** (mean of three seeds, sd 0.011), 0.06 above the date and thread shape without text (0.665). The best combination, all six runs + the date, reaches 0.737.
- **Averaging seeds is the only gain whose interval excludes zero** (+0.011 and +0.013). The OP's history adds +0.003 to +0.004, the date +0.003 to +0.005, the thread shape nothing measurable.
- **Starting from the vote model hurts**: -0.024 [-0.035, -0.012].
- **Part of the signal is the period and how threads end.** The delta rate rises from 34% (2013) to 69% (2017), and within single years the ensembles reach 0.696. Where the OP never replied (17% of threads), date and shape alone reach 0.811 because the OP's first comment was the award; where the OP replied, the model reaches 0.692 against 0.621 without text.
- **The first matched build leaked the label through thread length** (shape alone 0.661, no text 0.714), which is why its 0.755 is not comparable and the dataset was rebuilt.
- **On repeat posters, other users' comments alone (0.630) are below the date (0.645)**; the OP's replies (0.675) or earlier threads (0.680) raise it, within the ±0.035 interval of 923 threads.

## Notes
- The seed-42 runs on the current data used earlier code, were not pushed and have no saved scores, so they are not in the means, ensembles or subgroups.
- The numbers marked "job logs" (sections 1 and 5, seed 42 of section 2) were read from the training logs pasted at the time; they cannot be recomputed. Their job ids were not recorded, so there are no rows in `RESULTS.md`.
- The `top10` configs select comments by their final scores, counted after the award, so they use part of the outcome; `_top10_base` is an optimistic estimate.
- The no-text baseline of the first build is 0.714 here; an earlier fit with `scripts/combine_scores.py` gave 0.710 (another logistic regression).
- An earlier summary table had 305 threads (0.725) for "OP replied 1-2 times": a rounding error left out the threads with exactly two OP turns. The 602 threads (0.717) here are correct; the other rows did not change.
- The intervals resample OPs, as in the report. "Characters / 4" is an approximation of ModernBERT tokens.
