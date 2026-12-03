# Persuasion Classification (CMV + DDO)

Fine-tune ModernBERT to predict persuasion on two platforms. Every config shares
the `{original, reply, label}` text schema, plus id columns used for splitting
and analysis:

| Config | Task | `original` | `reply` | `label` | Extra columns |
|--------|------|------------|---------|---------|---------------|
| `cmv` | T1: CMV persuasion (Webis-CMV-20, Al Khatib et al. 2020) | post title + selftext | the persuader's comments in one reply branch | `delta` vs `nodelta` | `pair_id`, `post_id` |
| `ddo_switch` | T2: did a decided voter switch sides? (DDO, Durmus & Cardie 2019) | resolution + voter's side before | full debate transcript | `switched` vs `stayed` | `debate_id`, `voter`, `before`, `after`, `year`, `filled_other_criteria` |
| `ddo_undecided` | T2: which side does an undecided (tied) voter end on? | resolution + voter's side before (`Tie`) | full debate transcript | `tie` / `pro` / `con` | same as `ddo_switch` |
| `cmv_thread` | CMV thread outcome: does the OP award a delta in this discussion? (Webis-CMV-20 threads) | post title + selftext | the whole discussion up to the OP's first award attempt, as `OP:` / `User 3:` turns in time order | `delta` vs `nodelta` | `post_id`, `author`, `created_utc`, `n_comments` |

Each example is a **(context, reply) pair** — a reply is only meaningful relative
to the view it argues against, so both are tokenized together as a text pair.

Splits are 80/10/10 by **group**: all rows of a CMV post, or of a DDO debate,
land in the same split (the two DDO configs share one assignment). On DDO, votes
by the debaters themselves are dropped, and so are side-to-tie votes in
`ddo_switch`. `ddo_undecided` also leaves out tied votes cast before about September 2008 (dated
"10 years ago" in the corpus): 98.9% of the votes from that period share one fixed pattern, which
points to an older voting form that did not ask for a stance. Empty turns and the placeholder text `forfeit` are removed from transcripts.

`cmv_thread` has one row per CMV post that was not removed, has a known author and at least one
comment (37,990 threads, 34.5% `delta`). `delta` means DeltaBot confirmed a delta the OP awarded.
The discussion stops right before the OP's first award attempt, so a delta thread holds the comment
that earned the delta but not the award or anything after it. No-delta threads usually have no
attempt and keep every comment, so the two classes differ in length and in how they end: report a
model next to `n_comments` alone. Bot comments, `Edit:` notes and paragraphs that mention a delta are
removed. Threads are split by post with the same rule as `cmv`, so a post is in the same split in both.

T5 (will the OP award a delta, given their history?) uses two more configs, both split by OP:

| Config | Rows | Columns |
|--------|------|---------|
| `cmv_malleability` | one per CMV post that was not removed and has a known author (41,714) | `original` (title + selftext), `label` (`delta` if DeltaBot confirmed a delta the OP awarded), `post_id`, `author`, `created_utc` |
| `cmv_history` | every post and comment those OPs wrote in r/changemyview (1,684,662) | `author`, `kind` (`post`, `comment`, `own_thread_comment`), `created_utc`, `edited_utc`, `text` |

The history of a post is the `cmv_history` rows of its `author` with `created_utc` before the post's
and `edited_utc` null or before it. Apply both conditions: the stored text is the edited version, so a
later edit can reveal the outcome. Histories are not truncated (21% of posts have more than about
8,192 tokens of history; 39% have none). Delta symbols are removed from all text.

T4 (which debater does a voter side with, after Durmus and Cardie 2018) has two tasks, built by
`scripts/t4/build_dataset.py` (Hub branch `t4`, one row per vote, split by debate like T2):
`ddo_persuaded_religion` (the voter changed stance; label = the side they ended on) and `ddo_winner_politics`
(Conservative against Liberal debater; label = the side the voter gave more points). Each also exists as
`<config>_ideology`, with the three ideologies written into `original`. `scripts/t4/train_fusion.py` encodes the
debate and the voter apart; see `analysis/2026-11-30_t4-vote-prediction/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Authenticate once (needed for private dataset repos). Create a write token at
<https://huggingface.co/settings/tokens>:

```bash
export HF_TOKEN=hf_xxx
```

## 1. Build & publish the datasets — `scripts/create_dataset.py`
Raw inputs (gitignored), relative to the project root:
- `cmv/pairs.jsonl` — decompressed `pairs.jsonl.bz2` from [Webis-CMV-20](https://zenodo.org/records/3778298)
- `ddo/debates.json` — from the DDO corpus
- `cmv/threads.jsonl` — decompressed `threads.jsonl.bz2` from Webis-CMV-20 (3.6 GB; only for the `cmv_thread*` sources)

```bash
# build and print split/label counts without pushing
python scripts/create_dataset.py --dry-run

# build and push every config (or one source: --sources cmv)
python scripts/create_dataset.py

# cmv_thread only: about 2 minutes; the threads are streamed to the datasets cache (about 2 GB)
python scripts/create_dataset.py --sources cmv_thread

# thread + listener: cmv_thread_matched with the OP's history in front of the post (three passes, about 6 minutes)
python scripts/create_dataset.py --sources cmv_thread_history

# listener vs. arguments on posts whose OP has a history: cmv_thread_own_history, _base and _replies
python scripts/create_dataset.py --sources cmv_thread_own_history

# the same posts with only the 10 highest-scored comments: cmv_thread_own_history_top10 and _top10_base
python scripts/create_dataset.py --sources cmv_thread_own_history_top10

# the same posts with a short curated history: cmv_thread_own_history_curated (four passes)
python scripts/create_dataset.py --sources cmv_thread_own_history_curated

# vote pairs for auxiliary T1 training: cmv_vote_pairs (one pass)
python scripts/create_dataset.py --sources cmv_vote_pairs

# the same with every training pair: cmv_vote_pairs_all (one pass)
python scripts/create_dataset.py --sources cmv_vote_pairs_all
```

## 2. Fine-tune & publish the model — `scripts/train_delta.py`
```bash
# train on a config, save the model locally in outputs/<run>/
python scripts/train_delta.py --dataset-config cmv

# --push: the Trainer uploads the model to a private repo, nlp-final-project11/nlp-project-modernbert-<run>
python scripts/train_delta.py --dataset-config ddo_switch --push

# --push-branch: the final model is uploaded once, to branch <run> of the shared public repo
# nlp-final-project11/nlp-project-modernbert; a later run starts from it with
# --init-from nlp-final-project11/nlp-project-modernbert@<run>
python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --bf16 --push-branch

# fast end-to-end pipeline check
python scripts/train_delta.py --smoke

# CMV thread outcome: keep the end of an over-long discussion instead of its start
python scripts/train_delta.py --dataset-config cmv_thread_matched --max-length 8192 --truncation-side left --bf16

# pairwise: every vote pair at every depth of a thread plus delta-vs-well-voted pairs, then cmv, both
# trained on comparisons; compare with the plain pairwise cmv run (outputs/cmv-pairwise-len8192)
python scripts/train_delta.py --dataset-config cmv_vote_pairs_all --pairwise --max-length 8192 --bf16 --early-stopping 5 --push-branch
python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --bf16 \
    --init-from nlp-final-project11/nlp-project-modernbert@cmv_vote_pairs_all-pairwise-len8192
python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --bf16

# score a trained model on a test split without training, e.g. the vote model on T1
python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --tag eval-vote \
    --eval-only nlp-final-project11/nlp-project-modernbert@cmv_vote_pairs_all-pairwise-len8192
```
The first experiment's vote model was trained before `--push-branch` existed: it is the private repo
`nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise`. The runs of
`analysis/2026-12-01_vote-pretraining/` were made at commit `a783fde`, whose options were named
`--init-model`, `--eval-only` (with `--init-model`) and `--push` (to a branch), with 8,192 tokens by default;
their Hub branches keep those names (`<config>-pairwise-from-<model>`, `<config>-pairwise-eval-from-<model>`).

`--pairwise` trains on comparisons instead of single rows, as reward models are trained: each step
scores both replies of a pair (`pair_id`) with the same network, and the loss,
−log σ(score(label 1) − score(label 0)), is small when the label-1 reply (`delta`, `higher`) scores
higher. Only the order within a pair matters, so a reply can win one pair and lose another, and a
reply in several pairs is several lessons. A reply's score is logit 1 − logit 0, the score the test
ranks by. Validation and test are still scored row by row; the best checkpoint is the one with the
highest validation pairwise accuracy. `--batch-size` then counts pairs (two texts each), and the run name
has `-pairwise` after the config. Every test with pairs also reports `pairwise_acc_shorter_won`, the accuracy on
pairs whose label-1 reply is the shorter one: below 0.5 means the model mostly ranks by length.

Against overfitting, every run evaluates on the validation split every 500 steps and ends on its best
checkpoint there; `--early-stopping 5` also stops training once five evaluations in a row have not
improved on it, so a long run does not keep fitting the training replies. Validation and test posts
come from other OPs than the training posts, so they measure replies the model has not seen.

`--init-from` starts from a fine-tuned model (a local folder, a Hub repo, or a branch of one as
`<repo>@<branch>`) instead of ModernBERT-base. The run name gets `-init-<model>` (the branch name for
`<repo>@<branch>`), for its folder in `outputs/` and its Hub repo or branch, so it never resumes from or
overwrites the plain run. The model must have as many classes as the config; the classifier head
carries over and its class i becomes the config's class i (`higher` becomes `delta`). Compare it with a
plain run trained with the same flags. `--eval-only <model>` scores a trained model on the test split
without training; give such a run a `--tag` when the model was trained on another config, so its
outputs do not land in the folder (or Hub branch) of the run trained on this one.

Data is loaded from the dataset repo's `main` branch (`--dataset-revision` picks another branch or a
commit). Its `ddo`, `ddo_switch` and `ddo_undecided` are the same files as on branch `t1-t2`, which
earlier versions of this script read by default, but its `cmv` config has a different split from
the `t1-t2` branch's `cmv`, which the first T1 run in `RESULTS.md` used: only 56 of the 578 `t1-t2`
test posts are `main` test posts, so that run's 66.1% is not comparable with runs on `main`.

`--dataset-revision <commit>` loads a config as it was at an earlier commit of the dataset repo, and the
run name gets `-rev<first 7 characters>` after the config (a branch name adds nothing). The first `cmv_thread_matched` (commit `a1d18ad55440e3ff6de3878eb8a92f5498d5b7f1`,
12 Nov to 15 Nov; 30,494 / 3,713 / 3,783 rows) cut each no-delta thread to a turn count drawn at random
from the delta threads and kept every thread, so no-delta threads ended up shorter (median 12 turns
against 16). It is the data of the 0.755 AUROC run. The current `cmv_thread_matched` pairs each delta
thread with one no-delta thread of the same turn count and drops the rest (21,048 / 2,608 / 2,588 rows).

`--seed` sets the classifier head's initialization, the data order and dropout (default 42; another seed
adds `-seed<N>` to the run name). `--save-scores` writes every validation and test row's score with its
label and ids to `outputs/<run>/scores-<split>.jsonl`, also uploaded with `--push-branch`.
`scripts/combine_scores.py` reads those files for several runs of one thread config and reports test
AUROC for each run, their ensemble, the post date and the thread's shape alone, and the ensemble with
them, each combination fit on validation, with bootstrap intervals:

```bash
python scripts/combine_scores.py --dataset-config cmv_thread_matched --dataset-revision a1d18ad55440e3ff6de3878eb8a92f5498d5b7f1 \
    outputs/cmv_thread_matched-reva1d18ad outputs/cmv_thread_matched-reva1d18ad-seed43 outputs/cmv_thread_matched-reva1d18ad-seed44
```

Inputs are cut to `--max-length` tokens: 4,096 by default, up to the 8,192 that ModernBERT reads (the T1,
vote and thread runs use 8,192; another limit adds `-len<N>` to the run name). `cmv_thread` (a post and its whole
discussion up to the OP's first award attempt) has long inputs: 23% of the threads exceed that.
`--truncation-side left` cuts the start of the discussion rather than its end, which keeps the
comment that earned the delta in 97% of delta threads, against 93% with the default; a post longer
than half the window then loses its start too (10 posts).

Every run writes `outputs/<run>/test_metrics.json` (the run's settings and test metrics),
`metrics-test.json` (the test metrics alone) and `predictions_{validation,test}.parquet` (every column
that is not model input, plus the logits). `--push-branch` uploads the model, the two metrics files and
the `--save-scores` files, never the prediction files (they can hold voter names).

The loss is class-weighted (inverse frequency), and the best checkpoint is chosen
by validation AUROC (binary configs) or macro-F1 (`ddo_undecided`). Test
metrics include AUROC for binary configs and, for `cmv`, pairwise accuracy: the
share of pairs whose delta reply scores higher than its no-delta reply.

Runs save a checkpoint every 500 steps and resume from the newest one in
`outputs/<run>/`; delete that directory to start over. At most two checkpoints are kept (the newest
and the best, about 1.8 GB each), and a finished run deletes them, keeping only its final model.

## 3. Train on Gilbreth — `jobs/train.sub`
Clone the repo onto scratch, then create the environment at `$RCAC_SCRATCH/persuasion-env`
with the `conda` module, as RCAC recommends; the commands are in the header of `jobs/train.sub`.
That header also shows how to submit, and how to chain several 4-hour standby jobs into
one longer run.

On Scholar, use `jobs/scholar.sub` the same way (`sbatch jobs/scholar.sub cmv`, no `-A`). It trains
on both A40s of a node with `torchrun`, one row per GPU per forward pass; `train_delta.py` sets the
gradient accumulation so every optimizer step still covers 32 rows (`--batch-size` changes the rows
per GPU).

Rules worth knowing (RCAC policies): run everything heavier than setup through `sbatch`,
since busy processes on login nodes are killed automatically. Never put tokens in scripts,
which RCAC logs. Scratch files untouched for 60 days are purged, so keep results elsewhere
(`--push`, Data Depot, or Fortress). To set the token without saving it in your shell history:

```bash
read -rs HF_TOKEN && export HF_TOKEN
```

## 4. T5: CMV malleability — `scripts/t5/`
Predict whether the OP of a r/changemyview post awards a delta, from the post text and the OP's LIWC/Receptiviti features.
The data (8,121 posts, split by OP) is the Hub config `cmv_malleability_liwc` of the dataset repo (branch `main`); `baselines.py` and
`train.py` read it from there and record the commit they read, so everybody works on the same data. Label = DeltaBot confirmed a delta
under a comment of the OP; the post text is cleaned of the moderator footnote, `Edit:`/`Update:` paragraphs and delta symbols when it is read.
Results and caveats are in `RESULTS.md` and `docs/T5_report.md`. All commands need a Hugging Face login (or `HF_TOKEN`) with access to the dataset repo.

```bash
# 1. logistic-regression baselines (CPU, about 10 minutes)
python scripts/t5/baselines.py --output-dir <out_dir>/t5_baselines

# 2. ModernBERT: post text only (--mode post) or post text + author features (--mode post_liwc); GPU; --smoke checks the pipeline on 16 posts
python scripts/t5/train.py --mode post_liwc --output-dir <out_dir>/t5_models --bf16
```
`<out_dir>` is any folder outside the repository. `--hub-revision` selects another branch or a commit of the dataset repo (default `main`).

To rebuild the dataset from the corpus (only needed if the data changes): download `posts_malleability.jsonl.bz2` and `author_liwc.jsonl.bz2` from
[Webis-CMV-20](https://zenodo.org/records/3778298) into `<cmv_dir>` and run
```bash
python scripts/t5/build_dataset.py --posts <cmv_dir>/posts_malleability.jsonl.bz2 --liwc <cmv_dir>/author_liwc.jsonl.bz2 --push   # uploads to the Hub branch t5; copy the config to main to publish it
# optional: read threads to check what the label means
python scripts/t5/inspect_labels.py collect --posts <cmv_dir>/posts_malleability.jsonl.bz2 --output <out_dir>/label_samples/candidates.jsonl
```
