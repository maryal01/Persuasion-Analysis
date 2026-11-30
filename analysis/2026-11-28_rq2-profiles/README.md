# RQ2 with the listener's profile: T3 profiles for CMV posters, and the transfer runs with a profile in the input

**Status:** run on Gilbreth on 2026-11-29, three seeds per run. The T3 model wrote a profile for the
author of 5,887 of the 5,981 CMV posts (98.4%). With the inferred profile in the input, the models
trained on DDO gain 0.026 to 0.036 AUROC on the DDO test votes (p = 0.0005 each). On CMV the profile
changes nothing (−0.000 AUROC, p = 0.94), and it does not transfer: a model trained on CMV with
profiles scores 0.589 on DDO, against 0.586 without. CMV data still does not help on DDO (+0.007,
p = 0.093).

## Goal

Two things the proposal names and `analysis/2026-11-20_rq2-transfer/` left open:

- The T3 model is applied "to DDO users with blank profiles and to CMV posters' posts and posting
  history". The DDO half is done (`analysis/2026-11-17_t3-inferred-profiles/`); this is the CMV half.
- The common format of the transfer experiments is "the inferred profile plus the arguments for the
  other side". The runs so far are text only, because CMV posters had no profile.

Questions: what does the T3 model predict for CMV posters; does the profile add to the text on each
platform in the common format; does it change what transfers between the platforms.

## What it does

**`scripts/t3/infer_cmv_profiles.py`** writes one row per CMV post of `cmv_common` (config
`cmv_profiles_inferred`): the six labels the T3 model predicts for the post's author, with class
probabilities, the tokens read and the number of earlier items.

- **The document** is the post (title and body), then what the author wrote on CMV before it: comments
  in other threads, replies in their own earlier threads, earlier posts. The earlier items are in a
  seeded random order, as in T3 training, and the document is cut at 4,096 tokens. Both parts come
  from Manish's config `cmv_thread_history`.
- **Nothing from the discussion of the post itself is read,** so the profile does not hold the outcome
  that the common format predicts.
- **A post that `cmv_thread_history` does not hold gets no row.** Its author then has
  `Voter profile: unknown`.

**`scripts/common/audience.py`** now matches a row by its voter where it has one (DDO) and by its post
otherwise (CMV), and writes the same line on both platforms:
`Voter profile: economy: left; social issues: liberal; ...`. On CMV the only source is `inferred`;
`self` and `filled` are refused there, because nobody reports a profile.

**`--audience inferred` on the three common-format configs** (`scripts/train_delta.py`):

- **DDO rows** get the T3 model's labels for the voter (`ddo_profiles_inferred`), not the reported
  ones, so that both platforms get a line of the same kind. This is the proposal's wording.
- **CMV rows** get the labels of the post's author (`cmv_profiles_inferred`).
- **`joint_common`** stores its CMV training rows without their post id. The id is looked up in
  `cmv_common` by the row's two texts.

`jobs/train.sub` runs the new script under the name `t3_cmv_profiles_infer`. Runs without `--audience`
are unchanged.

## Run

On Gilbreth, from the clone on scratch. First the profiles (a smoke run, then the real run, a few
minutes on one GPU). `--push` uploads the table as config `cmv_profiles_inferred` to branch `t3` of the
private dataset repo, where `ddo_profiles_inferred` is:

```bash
smoke=$(sbatch --parsable -A <account> jobs/train.sub t3_cmv_profiles_infer --smoke --bf16)
infer=$(sbatch --parsable -A <account> --dependency=afterok:$smoke jobs/train.sub t3_cmv_profiles_infer --bf16 --push)
```

Then the four runs of `analysis/2026-11-20_rq2-transfer/` with the profile, and their transfer scores.
`A` holds the options every job shares; chain parts and smoke runs as for the text-only runs:

```bash
A="--dataset-revision rq2 --audience inferred --audience-revision t3 --bf16"
sbatch -A <account> jobs/train.sub cmv_common   $A     # CMV only
sbatch -A <account> jobs/train.sub ddo_common   $A     # DDO only
sbatch -A <account> jobs/train.sub joint_common $A     # both training sets
sbatch -A <account> jobs/train.sub ddo_common   $A --init-from outputs/cmv_common-audience-inferred   # CMV first, then DDO
# transfer scores, a short job each, after the runs
sbatch -A <account> jobs/train.sub ddo_common $A --eval-only outputs/cmv_common-audience-inferred --tag by-cmv_common
sbatch -A <account> jobs/train.sub cmv_common $A --eval-only outputs/ddo_common-audience-inferred --tag by-ddo_common
sbatch -A <account> jobs/train.sub cmv_common $A --eval-only outputs/joint_common-audience-inferred --tag by-joint_common
sbatch -A <account> jobs/train.sub cmv_common $A --eval-only outputs/ddo_common-audience-inferred-init-cmv_common-audience-inferred --tag by-ddo_common-init-cmv_common
```

Seeds 43 and 44: `--seed <N>` on every job, and the model of that seed after `--init-from` and
`--eval-only` (`outputs/cmv_common-audience-inferred-seed<N>` and so on).

Afterwards, with the prediction files copied to `outputs/<run>/` on a laptop, the tables come from
`scripts/t1_t2/transfer_scores.py` as in `analysis/2026-11-20_rq2-transfer/`, with each run with a
profile as one more `--model` next to its text-only run. Every `--model` below takes the three seeds of
its run, separated by commas (`outputs/<run>,outputs/<run>-seed43,outputs/<run>-seed44`; the two
"CMV first, then DDO" runs have the seed twice in the folder name, see that README):

```bash
python scripts/t1_t2/transfer_scores.py --platform ddo \
    --model "DDO only=outputs/ddo_common,..." \
    --model "DDO only + profile=outputs/ddo_common-audience-inferred,..." \
    --model "CMV first, then DDO=outputs/ddo_common-init-cmv_common,..." \
    --model "CMV first, then DDO + profile=outputs/ddo_common-audience-inferred-init-cmv_common-audience-inferred,..." \
    --model "CMV and DDO together=outputs/joint_common,..." \
    --model "CMV and DDO together + profile=outputs/joint_common-audience-inferred,..." \
    --model "CMV only, scored on DDO=outputs/ddo_common-by-cmv_common,..." \
    --model "CMV only + profile, scored on DDO=outputs/ddo_common-audience-inferred-by-cmv_common,..." \
    --compare "CMV first, then DDO + profile" "CMV first, then DDO" \
    --compare "CMV and DDO together + profile" "CMV and DDO together" \
    --compare "CMV only + profile, scored on DDO" "CMV only, scored on DDO" \
    --compare "CMV first, then DDO + profile" "DDO only + profile" \
    --compare "CMV and DDO together + profile" "DDO only + profile" \
    --compare "CMV only + profile, scored on DDO" "DDO only + profile" \
    --compare "CMV only + profile, scored on DDO" "Length only, fitted on CMV" \
    --output outputs/transfer_scores_ddo_profiles.json

python scripts/t1_t2/transfer_scores.py --platform cmv \
    --model "CMV only=outputs/cmv_common,..." \
    --model "CMV only + profile=outputs/cmv_common-audience-inferred,..." \
    --model "CMV and DDO together, scored on CMV=outputs/cmv_common-by-joint_common,..." \
    --model "CMV and DDO together + profile, scored on CMV=outputs/cmv_common-audience-inferred-by-joint_common,..." \
    --model "DDO only, scored on CMV=outputs/cmv_common-by-ddo_common,..." \
    --model "DDO only + profile, scored on CMV=outputs/cmv_common-audience-inferred-by-ddo_common,..." \
    --model "CMV first, then DDO, scored on CMV=outputs/cmv_common-by-ddo_common-init-cmv_common,..." \
    --model "CMV first, then DDO + profile, scored on CMV=outputs/cmv_common-audience-inferred-by-ddo_common-init-cmv_common,..." \
    --compare "CMV and DDO together + profile, scored on CMV" "CMV and DDO together, scored on CMV" \
    --compare "DDO only + profile, scored on CMV" "DDO only, scored on CMV" \
    --compare "CMV first, then DDO + profile, scored on CMV" "CMV first, then DDO, scored on CMV" \
    --compare "CMV and DDO together + profile, scored on CMV" "CMV only + profile" \
    --compare "DDO only + profile, scored on CMV" "CMV only + profile" \
    --compare "DDO only + profile, scored on CMV" "Length only, fitted on DDO" \
    --compare "CMV first, then DDO + profile, scored on CMV" "DDO only + profile, scored on CMV" \
    --output outputs/transfer_scores_cmv_profiles.json
```

## Results

Three runs per model, seeds 42, 43 and 44, on Gilbreth on 2026-11-29. A number is the mean over the
seeds, ± the standard deviation between them. Intervals and tests are those of
`analysis/2026-11-20_rq2-transfer/`: a bootstrap and a paired permutation test over whole debates or
posts. "Text only" is the run of that README on the same test rows.

### What the T3 model predicts for CMV posters

5,887 posts, seed-42 T3 model, 4,096 tokens (median 1,123 read, 31.4% of the documents cut). Nobody
reports these labels on CMV, so the predictions cannot be scored.

| Label | Predicted class, share of the posts |
|---|---|
| economy | left 61.7%, mixed 19.9%, right 18.4% |
| social issues | liberal 88.9%, mixed 8.0%, conservative 3.2% |
| personal liberties | permissive 89.7%, restrictive 6.0%, mixed 4.3% |
| foreign policy | dovish 74.0%, mixed 21.3%, hawkish 4.7% |
| religion | nonreligious 84.3%, christian 7.5%, other 4.3%, other religion 3.9% |
| political ideology group | socialist 26.9%, liberal 25.9%, libertarian 25.1%, other 20.2%, conservative 1.9% |

- **The profiles vary little.** On three labels one class is predicted for 84% to 90% of the posts.
  The 615 test posts have 128 different profile lines, and the three most common lines cover 38.7% of
  them.
- **A profile from the post alone differs from one with earlier writing:** libertarian 13.1% against
  31.5%, christian 13.4% against 4.3%, permissive 79.6% against 95.1%.

### On the DDO test votes

5,845 votes from 2,504 debates; 368 switched sides.

| Trained on | Text only | With the inferred profile | 95% interval | Difference (95% interval) | p | Difference per seed |
|---|---|---|---|---|---|---|
| DDO only | 0.703 ± 0.006 | **0.729 ± 0.012** | 0.702–0.756 | +0.026 (+0.014 to +0.038) | 0.0005 | +0.022, +0.035, +0.022 |
| CMV first, then DDO | 0.700 ± 0.009 | **0.736 ± 0.014** | 0.708–0.764 | +0.036 (+0.024 to +0.048) | 0.0005 | +0.046, +0.027, +0.037 |
| CMV and DDO together | 0.700 ± 0.004 | **0.735 ± 0.007** | 0.708–0.760 | +0.035 (+0.022 to +0.046) | 0.0005 | +0.037, +0.031, +0.038 |
| CMV only | 0.586 ± 0.006 | 0.589 ± 0.008 | 0.558–0.622 | +0.003 (−0.005 to +0.011) | 0.54 | +0.005, +0.015, −0.012 |

Between the runs with a profile:

| Comparison (first minus second) | AUROC difference | 95% interval | p |
|---|---|---|---|
| CMV first, then DDO − DDO only | +0.007 | −0.001 to +0.016 | 0.093 |
| CMV and DDO together − DDO only | +0.005 | −0.004 to +0.014 | 0.27 |
| CMV only − DDO only | −0.140 | −0.169 to −0.111 | 0.0005 |
| CMV only − Length only, fitted on CMV | +0.057 | +0.015 to +0.100 | 0.012 |

### On the CMV test pairs

2,148 replies in 1,074 pairs, from 615 posts.

| Trained on | AUROC, text only | AUROC, with the profile | Difference (95% interval) | p | Pairwise, text only | Pairwise, with the profile | Difference (95% interval) | p |
|---|---|---|---|---|---|---|---|---|
| CMV only | 0.648 ± 0.003 | 0.648 ± 0.005 | −0.000 (−0.006 to +0.006) | 0.94 | 67.3% | 67.0% | −0.3 points (−1.6 to +1.2) | 0.72 |
| CMV and DDO together | 0.648 ± 0.003 | 0.641 ± 0.008 | −0.008 (−0.014 to −0.002) | 0.013 | 67.2% | 66.4% | −0.8 points (−2.0 to +0.5) | 0.25 |
| DDO only | 0.556 ± 0.000 | 0.551 ± 0.007 | −0.005 (−0.013 to +0.003) | 0.19 | 58.2% | 57.6% | −0.6 points (−2.1 to +1.2) | 0.50 |
| CMV first, then DDO | 0.574 ± 0.008 | 0.577 ± 0.007 | +0.002 (−0.006 to +0.011) | 0.57 | 60.5% | 59.9% | −0.6 points (−2.2 to +1.1) | 0.48 |

Between the runs with a profile:

| Comparison (first minus second) | AUROC difference (95% interval) | p | Pairwise accuracy difference (95% interval) | p |
|---|---|---|---|---|
| DDO only − CMV only | −0.097 (−0.118 to −0.076) | 0.0005 | −9.4 points (−12.5 to −6.5) | 0.0005 |
| DDO only − Length only, fitted on DDO | +0.035 (+0.020 to +0.052) | 0.0005 | +4.7 points (+1.4 to +8.3) | 0.0065 |
| CMV and DDO together − CMV only | −0.007 (−0.017 to +0.002) | 0.16 | −0.6 points (−2.2 to +1.1) | 0.53 |
| CMV first, then DDO − DDO only | +0.026 (+0.017 to +0.035) | 0.0005 | +2.3 points (+0.6 to +4.1) | 0.011 |

### What the tables say

- **On DDO the inferred profile adds to the text in the common format:** +0.026 to +0.036 AUROC for
  the three models trained on DDO, in every seed. This is the size of the gain from the self-reported
  profile on the full debate (+0.036, `analysis/2026-11-19_t2-compare-models/`).
- **On CMV the profile changes nothing:** 0.648 with and without it (−0.006 to +0.006), and pairwise
  accuracy 67.0% against 67.3%.
- **Part of that follows from the data, not from the profiles.** The two replies of every CMV pair
  answer the same post (checked: all 1,074 test pairs and all 8,178 training pairs), so both get the
  same profile line, and every post has as many persuaded as not persuaded rows. A profile can then
  not say which rows are persuaded on its own; it can only help if the model learns which arguments
  work on which listener. No such effect is measurable. On DDO a profile can help on its own, because
  some voters switch more often than others.
- **The profile does not transfer.** A model trained on CMV with profiles scores 0.589 on the DDO
  votes, against 0.586 without (p = 0.54): what a profile says about switching has to be learned on
  DDO. Transfer stays weak and above the length-only baseline in both directions (+0.057, p = 0.012 on
  DDO; +0.035, p = 0.0005 on CMV).
- **CMV data still does not clearly help on DDO.** With profiles, CMV first, then DDO is +0.007 above
  DDO only (−0.001 to +0.016, p = 0.093) and training on both +0.005 (p = 0.27).
- **Training on both platforms with profiles costs a little on CMV:** −0.008 AUROC against the joint
  model without profiles (−0.014 to −0.002, p = 0.013); pairwise accuracy −0.8 points (p = 0.25).
- **Against the full-debate models of T2** (same test votes, not compared in a paired test here): the
  common format with the inferred profile reaches 0.729 to 0.736; the full debate reaches 0.744 with
  the self-reported profile and 0.764 with filled profiles.

### Coverage

Measured without a model, on the posts of `cmv_common` (Hub branch `rq2`):

| Split | Posts | With a profile | From the post and earlier writing | From the post alone | Without a profile |
|---|---|---|---|---|---|
| train | 4,779 | 4,699 (98.3%) | 3,104 (65.0%) | 1,595 (33.4%) | 80 (1.7%) |
| validation | 587 | 583 (99.3%) | 361 (61.5%) | 222 (37.8%) | 4 (0.7%) |
| test | 615 | 605 (98.4%) | 363 (59.0%) | 242 (39.3%) | 10 (1.6%) |

- **A third of the profiles rest on one post.** The document of a post without earlier writing has a
  median of 287 tokens; with earlier writing the median is 3,783 tokens (25 earlier items), and 48.4%
  of those documents are cut at 4,096.
- **On DDO, 94.1% of the `ddo_common` test votes have a voter with an inferred profile,** and 61.4% use
  labels predicted for a user the T3 model was trained on (62.5% of the training votes). For those
  voters the inferred labels are not a fair prediction. On CMV every profile is a prediction for a
  person the model never saw, on another platform.

## Notes

- **The profiles cannot be scored on CMV.** Nobody reports these labels there. On held-out DDO users
  the predicted class equals the reported one in 31% to 49% of the cases, and CMV text is further from
  the training data.
- **Why the DDO gain is not a fair picture of inferred profiles.** 61.4% of the DDO test votes use
  labels predicted for a user the T3 model was trained on, so for them the inferred profile is close to
  the reported one. The T2 run with filled profiles (`analysis/2026-11-20_t2-audience-filled/`) is the
  one that measures inferred labels where none was reported.
- **Not tested:** whether a profile from more text, or from a model trained on CMV users, would help
  on CMV; and the profile's effect on the posts with earlier writing only.
- **Why the post text is not taken from config `cmv`.** That is the post as crawled. Of the 5,887 posts
  in both configs, 1,838 have a line starting with "Edit" or "Update" there and 708 mention a delta or
  a changed view: notes the author added after the discussion. In `cmv_thread_history` the counts are
  75 and 164. Those are left in.
- **That the earlier items were written before the post is not checked here.** Baris checked it for
  `cmv_thread_history` on branch `t5-thread-history` (`analysis/2026-11-23_t5_thread_history/`): 99.2%
  to 99.7% of the items of each kind were created before the post, 20 items after it. The build code
  of `cmv_thread_history` is not in the repository.
- **The line starts with `Voter profile:` on CMV too,** where the listener is a poster. The same words
  on both platforms are what a model trained on one platform meets on the other.
- **Design choices that are ours:** the post comes first in the document, so it is always read; the
  earlier items follow in random order, not newest first; one profile per post, not per author, so an
  author's later posts can have another profile.
- **Cost:** 59 jobs. The profiles were written at 02:32 and the last transfer score at 23:06 on
  2026-11-29. GPU hours were not measured (estimate before the run: 15 to 17 per seed, as for the
  text-only runs).
- **The profile table is private.** It holds guessed stances of Reddit users, among others on religion
  and politics. It is keyed by post id and does not hold the author's name. It stays in the private
  dataset repo and out of git.
- **Runs, checked from their `test_metrics.json`:** all 24 runs have `--audience inferred`, the dataset
  branch `rq2` and the model of their own seed (the start model for "CMV first, then DDO", the scored
  model for a transfer score). The table on Hub branch `t3` has 5,887 posts, as counted before the run.
  Every pair of `cmv_common` has one post (all 1,074 test pairs, all 8,178 training pairs).
- **Checked on a laptop before the run:** the parser finds exactly `n_history` earlier items in all 5,887 rows; a
  second build gives the same documents, and every document starts with its post; the script runs end
  to end on 96 real posts with a tiny random model that has the outputs of the T3 model. DDO rows get
  the same text as before the change, on made-up rows and on the real `ddo_common` test split; CMV rows
  get their post's line, a post without a profile is unknown, mixed rows use the voter where there is
  one; all 16,356 CMV rows of `joint_common` are found in `cmv_common`, in the same order, and no row
  text belongs to two posts. With a tiny random encoder, a run with `--audience inferred` trains on
  each of the three configs, a model is scored on the other platform with `--eval-only`, and a run
  starts from a CMV model with `--init-from`. `jobs/train.sub` and the script derive the same run name
  in 11 argument forms.
