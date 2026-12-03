# T5: the posting date added to the audience rows

**Status:** done (2 December 2026): logistic regression and three ModernBERT seeds per setting.

## Goal
The T5 table of the paper has three test sets (the author features, the history as text, the history count) and, per set, one row "post + audience + date". Three cells were empty: LR and ModernBERT with the author features, and ModernBERT with the history as text. This fills them with the same recipe as the filled cells: the posting date is one more standardized column (logistic regression) or one more number through the small network of `post_liwc` (ModernBERT, late fusion), next to the post and the audience input. The date describes the year, not the OP, so these rows are controls, not the claim (see `analysis/2026-11-30_t5_delta_count`).

## What it does
| script | question |
|---|---|
| `scripts/t5/baselines.py` | three new inputs on `cmv_malleability_liwc`: Receptiviti + date, post + Receptiviti + date, post + LIWC + Receptiviti + date |
| `scripts/t5/train.py` modes `post_liwc_date`, `post_history_date` | ModernBERT with the 211 author numbers and the year, and with the post, the history text and the year |

## Run
```bash
python scripts/t5/baselines.py --output-dir <out>/baselines
for seed in 0 1 2; do
  python scripts/t5/train.py --config cmv_malleability_liwc --mode post_liwc_date --seed $seed --bf16 --output-dir <out>
  python scripts/t5/train.py --config cmv_thread_history --mode post_history_date --seed $seed --max-length 2048 --bf16 --group-by-length --output-dir <out>
done
```

## Results (test AUROC)
Author features, `cmv_malleability_liwc` (770 test posts; 95% intervals over OPs):

| model | AUROC |
|---|---|
| LR, Receptiviti | 0.726 [0.681, 0.769] |
| LR, Receptiviti + date | 0.737 [0.697, 0.779] |
| **LR, post + Receptiviti + date** | **0.731** [0.689, 0.773] |
| LR, post + LIWC + Receptiviti + date | 0.733 [0.691, 0.773] |
| ModernBERT, post + LIWC + Receptiviti (3 seeds, `RESULTS.md`) | 0.706 ± 0.002 |
| **ModernBERT, post + LIWC + Receptiviti + date (3 seeds)** | **0.722 ± 0.004** (0.724, 0.716, 0.726) |

History as text, `cmv_thread_history` (2,588 test posts):

| model | AUROC |
|---|---|
| LR, post + history + date | 0.665 |
| ModernBERT, post + history (seed 0) | 0.657 |
| **ModernBERT, post + history + date (3 seeds)** | **0.673 ± 0.001** (0.675, 0.671, 0.673) |

- **The date adds a little to the author features:** +0.005 for LR (0.726 to 0.731, inside the interval) and +0.016 for ModernBERT (0.706 to 0.722). Neither difference was tested paired.
- **The post text adds nothing to Receptiviti + date in LR** (0.737 without it, 0.731 with it; the validation-selected L1 model keeps few columns).
- **History as text:** with the date ModernBERT reaches 0.673 (0.675 for seed 0, against 0.657 for seed 0 without the date), above the LR with the date (0.665). The earlier ModernBERT rows of this set are one seed.

## Notes
- The test sets differ between the three columns (770, 2,588 and 923 posts), so the AUROCs are comparable only within a set.
- The ModernBERT rows with the date are the mean over seeds 0, 1 and 2; the rows without the date in the history set are one seed (seed 0).
- Models and logs are in `outputs/` on ferrari (`/data/tezcanb/persuasion/t5/outputs/t5_date`), not on the Hub. Outputs stay out of git.
