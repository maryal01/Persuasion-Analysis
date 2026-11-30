# T5: how much does the number of deltas an OP awarded before the post tell?

**Status:** done (30 November 2026): timing check, logistic regression and ModernBERT with three seeds, including a structured history (each earlier post with its delta label, and its arguments). Open: the posts of OPs without earlier posts are not in this config, and no run is paired with the logistic regressions (their scores are not saved).

## Goal
The Hub config `cmv_thread_own_history_curated` (Manish, Hub `main`, commit 511ad194) starts the history of each post with one line,
"Earlier posts: N. Deltas they awarded before: K (J in their own posts).", followed by the titles of the OP's earlier posts and the OP's earlier exchanges (`User: ... OP: ∆ ...`).
Its build code is not in the repository. The question: **does the OP's record of awarding deltas predict whether the OP awards one in this post, and is that number clean (counted before the post)?**
The earlier history runs (`analysis/2026-11-23_t5_thread_history`) gave the history as plain text without this number.

## What it does
| script | question |
|---|---|
| `export_rows.py` | writes post id, author, time, label and the three header numbers of the validation and test rows to a small JSON |
| `award_times.py` | streams Webis-CMV-20 `threads.jsonl.bz2` once and lists, for those authors, every delta they awarded and when (a DeltaBot reply "Confirmed..." to a comment of the author; time of that comment) |
| `compare_counts.py` | recomputes the counts "before the post" from those times and compares them with the header numbers; AUROC of single numbers, no model |
| `scripts/t5/delta_count_baselines.py` | logistic regression on the three numbers, the date and the TF-IDF of the post, with paired bootstrap differences over OPs |
| `scripts/t5/train.py` modes `post_count`, `post_curated`, `post_counts`, `post_counts_date`, `post_history_counts` | ModernBERT with the numbers as a sentence, with the OP's exchanges, as separate numbers (late fusion, with and without the date), and with the earlier posts and replies of `cmv_thread_own_history` |
| `scripts/t5/build_structured_history.py` | builds the `structured_history` input from `threads.jsonl` for the rows of the curated config (parquet); the label of an earlier post counts only awards made before the target post |
| `seed_paired_test.py` | per mode the test AUROC over seeds 0, 1, 2 and the difference between two modes (mean over the seeds, same test posts, bootstrap over OPs) |

Inputs of the ModernBERT modes (all cut at 2,048 tokens, the counts line comes right after the post and is never cut):

| mode | config | the model reads |
|---|---|---|
| `post` | curated | the cleaned post |
| `post_count` | curated | the post and the counts line |
| `post_curated` | curated | the post, the counts line, the titles, the exchanges from the last stored to the first (delta symbols kept; the order is an assumption) |
| `post_counts` | curated | the post; log(1+N), log(1+K), log(1+J) through the feature network of `post_liwc`, joined to the text vector |
| `post_counts_date` | curated | the same and the year of the post |
| `post_history_counts` | `cmv_thread_own_history` | the post, the counts line (read from the curated config by post id), the earlier posts and the OP's replies in own threads |
| `post_structured_titles` | local `structured_history` | the post, the counts line, and for each of the OP's last five earlier posts its title and "Delta awarded: Yes/No" (only awards made before the post) |
| `post_structured` | local `structured_history` | the same and, under each earlier post, up to two arguments that received a delta ("delta received: 1") and the two best-scored top-level comments that did not ("0") |

## Run
```bash
# timing check (one core, about 30 minutes for the streaming; threads.jsonl.bz2 from https://zenodo.org/records/3778298)
python -I analysis/2026-11-30_t5_delta_count/export_rows.py <val.parquet> <test.parquet> <out>/curated_rows.json   # parquet of config cmv_thread_own_history_curated
python -I analysis/2026-11-30_t5_delta_count/award_times.py <cmv_dir>/threads.jsonl.bz2 <out>/curated_rows.json <out>/awards.json
python -I analysis/2026-11-30_t5_delta_count/compare_counts.py <out>/curated_rows.json <out>/awards.json

# logistic regression (one core, a few minutes)
python scripts/t5/delta_count_baselines.py --output-dir <out>/delta_count

# ModernBERT, one run per mode and seed (one GPU each; 5 to 20 minutes per run on an RTX PRO 6000)
python scripts/t5/train.py --config cmv_thread_own_history_curated --mode post_count --seed 0 --max-length 2048 --bf16 --group-by-length --output-dir <out>/t5_curated
#   modes: post, post_count, post_curated, post_counts, post_counts_date   (seeds 0, 1, 2)
python scripts/t5/train.py --config cmv_thread_own_history --mode post_history_counts --seed 0 --max-length 2048 --bf16 --group-by-length --output-dir <out>/t5_own_history

# the structured history (one core, about 2 minutes), then ModernBERT with it
python -I scripts/t5/build_structured_history.py --threads <cmv_dir>/threads.jsonl.bz2 --curated-dir <dir with train/validation/test.parquet of the curated config> --output-dir <out>/structured_history
python scripts/t5/train.py --config structured_history --local-data <out>/structured_history --mode post_structured_titles --seed 0 --max-length 2048 --bf16 --group-by-length --output-dir <out>/t5_structured
#   modes: post_structured_titles, post_structured   (seeds 0, 1, 2)

# paired comparison: score the best checkpoints once (analysis/2026-11-23_t5_thread_history/paired_test.py), then
python analysis/2026-11-23_t5_thread_history/paired_test.py --runs-dir <out>/t5_curated --reference result_cmv_thread_own_history_curated_post_len2048_seed0_grouped.json
python analysis/2026-11-23_t5_thread_history/paired_test.py --runs-dir <out>/t5_own_history --reference result_cmv_thread_own_history_post_history_counts_len2048_seed0_grouped.json
python analysis/2026-11-30_t5_delta_count/seed_paired_test.py --runs-dir <out>/t5_curated --runs-dir <out>/t5_own_history --output <out>/seed_paired_test.json
```

## Results
Config `cmv_thread_own_history_curated`: 8,446 train, 999 validation, 923 test posts (OPs in one split only; only posts whose OP has earlier posts in Webis-CMV-20, so every row has N ≥ 1); delta rate 0.50, 0.51, 0.49. Test AUROC, 95% intervals from a bootstrap over OPs.

### Is the number counted before the post?
Recomputed from `threads.jsonl` (65,169 threads; md5 d9cd9aa21bf22d80dc298059af823310): for each test and validation row the deltas the author awarded in other threads with the award time before the post.

| | validation (999) | test (923) |
|---|---|---|
| header K equal to the recomputed count | 976 | 911 |
| header K **larger** (counts awards made after the post) | **0** | **0** |
| header K smaller | 23 | 12 |

The header never counts an award made after the post; in 35 rows it misses some. A count that includes later awards (all awards in the author's own threads, any time) scores 0.708 (validation) and 0.730 (test), above the header number, so a leak would have shown. The recomputed count scores 0.683 and 0.669, the header 0.682 and 0.668.

### One number, no model (test)
| number | AUROC |
|---|---|
| K, deltas awarded before | 0.668 |
| J, of these in own posts | 0.652 |
| N, earlier posts | 0.526 |

Delta rate of the post by K (test): K = 0: 35% (433 posts), 1: 49% (167), 2: 57% (98), 3 or more: 73% (225).

### Logistic regression
Inputs: date = year of the post; count = log(1+N), log(1+K), log(1+J); post = TF-IDF of the cleaned post. Penalty and C chosen on validation AUROC.

| input | test AUROC [95%] |
|---|---|
| post | 0.617 [0.572, 0.658] |
| date | 0.645 [0.600, 0.684] |
| post + date | 0.659 [0.614, 0.698] |
| count (N, K, J) | 0.686 [0.639, 0.728] |
| K only | 0.668 [0.623, 0.709] |
| date + count | 0.705 [0.659, 0.742] |
| **post + date + count** | **0.712** [0.669, 0.748] |

| difference | AUROC | p |
|---|---|---|
| date + count − date | +0.060 [+0.030, +0.091] | 0.0005 |
| post + date + count − post + date | +0.053 [+0.018, +0.088] | 0.0005 |
| post + date + count − date + count | +0.007 [−0.004, +0.019] | 0.23 |
| count − date | +0.041 [−0.005, +0.089] | 0.11 |

### ModernBERT-base (mean ± standard deviation over seeds 0, 1, 2)
| mode | test AUROC | per seed |
|---|---|---|
| `post` | 0.642 ± 0.006 | 0.648, 0.634, 0.644 |
| **`post_count`** (counts line) | **0.704 ± 0.008** | 0.700, 0.697, 0.714 |
| **`post_counts`** (numbers as features) | **0.705 ± 0.003** | 0.708, 0.706, 0.700 |
| `post_counts_date` (numbers and date as features; the date is a control, not a description of the OP) | 0.718 ± 0.005 | 0.722, 0.711, 0.722 |
| `post_curated` (counts line, titles, exchanges) | 0.692 ± 0.009 | 0.689, 0.704, 0.683 |
| `post_history_counts` (counts line, earlier posts and replies) | 0.678 ± 0.010 | 0.683, 0.663, 0.687 |
| `post_structured_titles` (counts line, earlier post titles with "Delta awarded: Yes/No") | 0.700 ± 0.005 | 0.706, 0.701, 0.694 |
| `post_structured` (and the arguments with "delta received: 1/0") | 0.688 ± 0.005 | 0.687, 0.683, 0.694 |

| difference (mean over the seeds) | AUROC | p |
|---|---|---|
| `post_count` − `post` | +0.062 [+0.028, +0.095] | 0.002 |
| `post_counts` − `post` | +0.063 [+0.025, +0.100] | 0.001 |
| `post_counts` − `post_count` | +0.001 [−0.015, +0.017] | 0.92 |
| `post_counts_date` − `post_counts` | +0.014 [+0.000, +0.027] | 0.049 |
| `post_curated` − `post_count` | −0.011 [−0.034, +0.012] | 0.35 |
| `post_history_counts` − `post_count` | −0.026 [−0.049, −0.002] | 0.032 |
| `post_history_counts` − `post` | +0.036 [+0.003, +0.069] | 0.032 |
| `post_structured_titles` − `post_count` | −0.003 [−0.020, +0.013] | 0.72 |
| `post_structured` − `post_structured_titles` | −0.012 [−0.027, +0.002] | 0.083 |
| `post_structured` − `post_count` | −0.016 [−0.036, +0.005] | 0.14 |

- **The headline numbers are the ones without the date (0.704 and 0.705).** The posting date says nothing about the OP: it stands for how the delta rate drifts over the years, so it is reported as a control. The count is built from what the OP did before, which is the listener description the project is about.
- **The count is the signal.** One number from the OP's earlier awards adds 0.06 AUROC to the post text, in the logistic regression and in ModernBERT, and the posting date adds a little to the count (+0.014 in ModernBERT; 0.686 to 0.705 in the logistic regression, not paired).
- **How the number is given does not matter:** a sentence in the text and separate numbers joined to the text vector give the same AUROC (+0.001).
- **A structured history does not add to the count either.** Each earlier post with its own label ("Delta awarded: Yes/No") gives 0.700, level with the count alone (−0.003, p = 0.72), and adding under each post the arguments that did and did not receive a delta gives 0.688 (−0.012 against the titles, p = 0.083). The model is not helped by learning on which topics and arguments this OP changed their mind; it learns from the count and loses a little to the extra text. Only 8,446 training posts, and the arguments without a delta are the best-scored top-level comments, not arguments the OP weighed, so this is not a test of the idea with better data.
- **The earlier exchanges, the titles and the earlier posts do not add to the count.** With them ModernBERT is not better (−0.011, p = 0.35) or a little worse (−0.026, p = 0.032) than with the count alone. This is the answer for "which comments the OP awarded a delta in" given as text; a more structured input (only the exchanges with an award) was not tried.
- **The text of the post adds nothing to the count and the date in the logistic regression (+0.007, p = 0.23),** and ModernBERT with the numbers and the date (0.718) is level with the logistic regression on post, date and count (0.712); the two are not paired.
- **Earlier history runs** (`analysis/2026-11-23_t5_thread_history`, history as text, no count): ModernBERT 0.633 → 0.657 on `cmv_thread_history` (another test set); not comparable with these numbers. The count is a stronger signal than the history text.

## Notes
- The config holds only posts whose OP has earlier posts in Webis-CMV-20 (2013 to 2017). The result is for those OPs, and an OP with no earlier award has K = 0, the same as an OP whose awards fall outside the corpus.
- 923 test posts: an AUROC interval has a half-width of about 0.04, and the p values above are not corrected for the number of comparisons (eleven in the table); the date gain in ModernBERT (p = 0.049) is on the edge.
- The recomputed counts use the author's DeltaBot confirmations in Webis-CMV-20 only; deltas outside the corpus cannot be seen, in the header or in the recomputation.
- The exchanges are given from the last stored to the first; in `cmv_thread_own_history` the last stored item is the newest in 84% of the rows (`analysis/2026-11-23_t5_thread_history`), for the curated config this was not checked. Whether the exchanges are only from the OP's own threads was not checked either.
- The ModernBERT runs read the Hub commit 511ad194 and ran on ferrari (RTX PRO 6000, bf16, effective batch 32, lr 2e-5, head lr 1e-3, 3 epochs, best validation epoch scored on test). Models and scores are in `outputs/` on ferrari, not on the Hub.
- The build code of the `cmv_thread_*` configs is still not in the repository.
- Outputs (JSON, logs, checkpoints) stay out of git.
