# RQ2 with the listener's profile: T3 profiles for CMV posters, and the transfer runs with a profile in the input

**Status:** prepared on 2026-11-28, not run. The code is checked on a laptop with a tiny stand-in model,
and the model inputs are built for all posts: 5,887 of the 5,981 CMV posts of the common format (98.4%)
get a profile, 3,828 of them (64.0% of all) from the post and the author's earlier writing, the others
from the post alone. No profile is inferred yet and no model is trained, so there are no scores.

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
profile as one more `--model` next to its text-only run.

## Results

No scores yet. Measured without a model, on the posts of `cmv_common` (Hub branch `rq2`):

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
  the training data. The script reports how the predictions spread over the classes.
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
- **Cost, estimated:** one profile line adds about 40 tokens to an input, so the four runs should cost
  what the text-only runs cost, 15 to 17 GPU hours per seed by the estimate of
  `analysis/2026-11-20_rq2-transfer/`.
- **The profile table is private.** It holds guessed stances of Reddit users, among others on religion
  and politics. It is keyed by post id and does not hold the author's name. It stays in the private
  dataset repo and out of git.
- **Checked on a laptop:** the parser finds exactly `n_history` earlier items in all 5,887 rows; a
  second build gives the same documents, and every document starts with its post; the script runs end
  to end on 96 real posts with a tiny random model that has the outputs of the T3 model. DDO rows get
  the same text as before the change, on made-up rows and on the real `ddo_common` test split; CMV rows
  get their post's line, a post without a profile is unknown, mixed rows use the voter where there is
  one; all 16,356 CMV rows of `joint_common` are found in `cmv_common`, in the same order, and no row
  text belongs to two posts. With a tiny random encoder, a run with `--audience inferred` trains on
  each of the three configs, a model is scored on the other platform with `--eval-only`, and a run
  starts from a CMV model with `--init-from`. `jobs/train.sub` and the script derive the same run name
  in 11 argument forms.
