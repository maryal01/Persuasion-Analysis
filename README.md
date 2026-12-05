# Persuasion Classification (CMV + DDO)

## Quick start

Needs Linux or macOS with bash, [uv](https://docs.astral.sh/uv/) or Python 3.12 or newer, and an internet
connection (the packages, the public models and the corpus come from PyPI, the Hugging Face Hub and Zenodo); see
[Setup](#setup) for other systems. Run
everything from the repository root, in the environment of step 1. Steps 1–3 need no GPU and no Hugging Face
token. Full training (the last command) needs a CUDA GPU; if it runs out of memory, lower `--batch-size` to 2 or 1
(the gradient accumulation keeps 32 rows, or pairs, per optimizer step).

```bash
# 1. environment: a virtual environment in .venv/ with requirements.txt, made by uv (or, without uv, from the
#    first Python 3.12+ found), a check of the GPU and of Hub access, and (--data) Webis-CMV-20's pairs.jsonl
#    (18 MB) unpacked into cmv/
bash setup.sh --data
source .venv/bin/activate

# 2. inference: which of two replies is more persuasive? The model is T1 after vote pretraining, from the
#    public repo nlp-final-project11/nlp-project-modernbert, which keeps one model per branch
MODEL=nlp-final-project11/nlp-project-modernbert@cmv-pairwise-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2
python scripts/predict.py --model $MODEL \
    --original "CMV: Remote work is better than office work for most software engineers. Commuting wastes hours every week and open offices are full of interruptions." \
    --reply "No, you're wrong. Offices are better." \
    --reply "I'd push back on the collaboration point. Remote teams at large firms became more siloed, which hurts junior engineers most, since they learn by asking quick questions. Would a hybrid setup that keeps a few office days for mentoring change your view?"

# 3. build the T1 dataset (cmv) from pairs.jsonl into data/cmv (seconds), then score the model on its test split
python scripts/create_dataset.py --sources cmv --save-dir data
python scripts/predict.py --model $MODEL --dataset-config cmv --dataset-dir data --split test --output outputs/t1_test_scores.jsonl

# 4. train T1 from ModernBERT-base: a 4-step check (any machine), then the full run (GPU)
python scripts/train_delta.py --dataset-config cmv --dataset-dir data --pairwise --smoke
python scripts/train_delta.py --dataset-config cmv --dataset-dir data --pairwise --max-length 8192 --bf16
```

Step 2 ranks the second reply first. Step 3 prints the pairwise accuracy on the 1,074 test pairs (the share
of pairs whose delta reply scores higher than its no-delta reply): about 0.68, to the third decimal depending on the device: 0.682 on a CPU, 0.684 in fp32 on an RTX 6000 Ada, 0.680 when the training run scored the test in bf16 on a GPU.
Without a CUDA GPU it takes about half an hour (25 minutes on an Apple M-series
laptop); `--limit 200` gives a quick look. Its row accuracy (0.500) means nothing for a pairwise model: such a model only ranks the two replies of a
pair, so its probabilities are not calibrated (here every test reply gets P(delta) > 0.5). The `cmv` built in step 3 is
identical, row for row, to the `cmv` config on the Hub. A model trained in step 4 is saved in `outputs/<run>/`
(the script prints the folder), and `predict.py --model outputs/<run>` scores with it.

Beyond the quick start:
- **Other configs.** `create_dataset.py --sources <source> --save-dir data` builds any config of section 1, and
  `train_delta.py --dataset-config <config> --dataset-dir data` trains on it. The thread, vote, case and
  discussion-pair sources read `cmv/threads.jsonl` (`bash scripts/setup.sh --data --threads`, 661 MB to download);
  `ddo` reads `ddo/debates.json` from the DDO corpus (Durmus & Cardie, 2019), which `setup.sh` does not download.
- **Private data and models.** The Hub dataset repo `nlp-final-project11/persuasion-datasets` and the model repos
  `nlp-final-project11/nlp-project-modernbert-<run>` are private to the Hugging Face org: the report's T1
  baseline, T2 (`ddo_switch`, `ddo_undecided`), the thread models and T3. With read access, `export HF_TOKEN=...`
  and leave out `--dataset-dir`; the audience options (`--audience`, `--voter-record`) read private profiles and
  need it too.
- **Public models** are branches of `nlp-final-project11/nlp-project-modernbert`, used as
  `--model nlp-final-project11/nlp-project-modernbert@<branch>` (all read 8,192 tokens; see
  `analysis/2026-12-01_vote-pretraining/`):

  | Branch | Trained on | Test pairwise accuracy |
  |---|---|---|
  | `cmv-pairwise-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2` | length-matched vote pairs, then T1 (`cmv`) | 0.680 on `cmv` |
  | `cmv_vote_pairs_length_matched-pairwise-rev0de2ac2` | length-matched vote pairs only, no T1 training | 0.602 on `cmv` |
  | `cmv_vote_pairs_all-pairwise` | every vote pair (the first vote model), no T1 training; the start of the T1 vote-pretraining row | 0.582 on `cmv` |
  | `cmv_discussion-pairwise-rev9329496` | T1 with the OP's replies put back (`--sources cmv_discussion`) | 0.682 on `cmv_discussion` |
- **Results** of every run are in `RESULTS.md`, and each analysis is in `analysis/<date>_<name>/README.md` with
  its exact commands. Section 3 has the Slurm job files the project trained with.

## Reproducing the report's tables

Run from the repository root in the environment of `setup.sh`. **public**: no token, any machine; **token**:
`export HF_TOKEN=...` of a Hugging Face account that can read the org's private repos (the dataset repo
`nlp-final-project11/persuasion-datasets` and 23 of the 24 model repos are private; only
`nlp-final-project11/nlp-project-modernbert`, with its branches, is public; a token of an account that is not a member of the
org sees none of the private repos, so an org admin has to grant read access); **GPU**: one GPU with 48 GB unless
stated; **DDO**: `ddo/debates.json` and `ddo/users.json` of the DDO corpus, which `setup.sh` does not download. The
numbers of every run the report uses are in `RESULTS.md`, and each analysis folder has its exact commands and its
Slurm job ids. The training commands are the ones the runs used; the analysis READMEs submit the same commands with
`sbatch jobs/train.sub` (section 3). Everything marked "S" is run for seeds 42, 43 and 44, and the table reports the
mean and the sample standard deviation.

**T1, reply ranking** (Table "T1 results")

| Rows | Command | Needs |
|---|---|---|
| LR (reply timing) | `python scripts/t1_t2/timing_baseline.py --pairs cmv/pairs.jsonl` (pairwise accuracy 65.5%, AUROC 0.650, about 15 s) | public |
| LR (length features), longer reply wins | `python scripts/t1_t2/build_common.py --out outputs/common`, then `python scripts/t1_t2/length_baseline.py --data outputs/common --output outputs/length_baseline.json` (trained on CMV, tested on CMV: 52.9% pairwise, AUROC 0.523); `python scripts/vote_runs_report.py --baseline cmv@main` prints the share of pairs the longer reply wins (52.9%) | token |
| MB (text), MB (text + profile) | `python scripts/train_delta.py --dataset-config cmv_common --dataset-revision rq2 --bf16 --seed S`, and the same with `--audience inferred --audience-revision t3`; see `analysis/2026-11-20_rq2-transfer/`, `analysis/2026-11-28_rq2-profiles/` | token, GPU |
| Pairwise training block (five rows) | the commands below, then `scripts/t1_seed_report.py` | GPU; a token only for the last two rows |

The pairwise block fine-tunes ModernBERT-base on T1 with the Bradley-Terry loss, from the pretrained checkpoints on the
Hub (stage 1 and stage 2 are not repeated; their commands are in `analysis/2026-12-01_vote-pretraining/`). One pair
per forward pass with 32 accumulation steps keeps 32 pairs per optimizer step on a 48 GB GPU; a run takes about 25 minutes.

```bash
REPO=nlp-final-project11/nlp-project-modernbert
LM=cmv_vote_pairs_length_matched-pairwise-rev0de2ac2                        # stage 1 on length-matched vote pairs
TOP=cmv_discussion_pairs_top-pairwise-rev0f996bf-from-$LM                   # stage 2 on discussion pairs
DISC=93294962d28d6570b5f9c863db3c7d03eecd3284                               # Hub revision of cmv_discussion
OLD=$REPO@cmv_vote_pairs_all-pairwise                                         # the first vote model (public branch)
for seed in 43 44; do                                  # seed 42 of the last three rows is read from the Hub branches
  C="--pairwise --max-length 8192 --bf16 --batch-size 1 --save-scores --seed $seed"
  python scripts/train_delta.py --dataset-config cmv $C                                  # MB (pairwise)
  python scripts/train_delta.py --dataset-config cmv $C --init-from $OLD                 # vote pretraining + T1
  python scripts/train_delta.py --dataset-config cmv $C --init-from $REPO@$LM            # length-matched + T1
  python scripts/train_delta.py --dataset-config cmv_discussion --dataset-revision $DISC $C                       # + OP replies
  python scripts/train_delta.py --dataset-config cmv_discussion --dataset-revision $DISC $C --init-from $REPO@$TOP  # two-stage + OP
done
# seed 42 of the first two rows (the original runs saved no scores, so these are reruns)
C="--pairwise --max-length 8192 --bf16 --batch-size 1 --save-scores --seed 42"
python scripts/train_delta.py --dataset-config cmv $C
python scripts/train_delta.py --dataset-config cmv $C --init-from $OLD
python scripts/t1_seed_report.py --out-dir outputs/t1_seeds_report      # test and validation accuracy and AUROC per seed, mean and std
```

Every checkpoint these commands start from is a branch of the public model repo. Without a token, build `cmv` locally
(Quick start, step 3) and add `--dataset-dir data` to the first three `train_delta.py` commands of the loop (a
`--smoke` run of the vote-pretraining command was run this way, from the public branch, without a token and without a
GPU); the last two rows read the `cmv_discussion` config, which is on the private Hub repo.

**T2, stance change** (Table "T2 results"; the DDO configs are private and the DDO corpus is needed for the logistic regressions)

| Rows | Command | Needs |
|---|---|---|
| LR (initial stance + year), LR (profile), LR (voting history): AUROC and F1 of the switched class | `python scripts/t1_t2/listener_baseline.py --users ddo/users.json` | token, DDO |
| MB (text), MB (text + profile), MB (text + filled profile) | the three `ddo_switch` commands of section 5 (`--audience self`, `--audience filled --audience-revision t3`), with `--seed S` | token, GPU |
| MB (text + voting history), three seeds | `torchrun --nproc_per_node=2 scripts/train_delta.py --dataset-config ddo_switch --voter-record earlier --bf16 --seed S` (2 GPUs, 4 rows per GPU and 4 accumulation steps) | token, 2 GPUs |
| Initially tied voters | the same commands with `--dataset-config ddo_undecided`, and `listener_baseline.py --dataset-config ddo_undecided` | token, DDO, GPU |
| Appendix tables (controls, temporal split, earlier years only, skipped voters) | `analysis/2026-11-19_t2-*`, `analysis/2026-11-20_t2-audience-filled/` | token, DDO |

F1 is the F1 of the switched class at the model's own decision (argmax for ModernBERT, a class-weighted
logistic regression for the baselines); no threshold is tuned.

**T5, malleability** (Table "T5 test AUROC"; all need a token)

```bash
python scripts/t5/baselines.py --output-dir <out>/t5_baselines                       # LR rows, author features and date (CPU)
python scripts/t5/history_baselines.py --config cmv_thread_history --output-dir <out>/t5_history     # LR on the history as text
python scripts/t5/delta_count_baselines.py --output-dir <out>/delta_count            # LR on the count of earlier awards
for seed in 0 1 2; do
  python scripts/t5/train.py --config cmv_malleability_liwc --mode post_liwc --seed $seed --bf16 --output-dir <out>/t5_models
  python scripts/t5/train.py --config cmv_malleability_liwc --mode post_liwc_date --seed $seed --bf16 --output-dir <out>/t5_models
  python scripts/t5/train.py --config cmv_thread_history --mode post_history_date --seed $seed --max-length 2048 --bf16 --group-by-length --output-dir <out>/t5_models
done
```
The other T5 rows (previous delta awards, the discussion-conditioned T5b models) have their commands in
`analysis/2026-11-30_t5_delta_count/`, `analysis/2026-12-01_t5b-thread-runs/` and `analysis/2026-12-02_t5_date_rows/`.

**T3, T4 and cross-platform transfer** (commands as in section 5 and in the analysis folders; the configs are on the
private Hub repo, T3 and T4 also read the DDO corpus; all need a token and the DDO files)

```bash
# T3, audience profiling (analysis/2026-11-17_t3-modernbert/: seeds 42, 43, 44)
python scripts/t3/baselines.py --output outputs/t3_baselines.json
python scripts/t3/train.py --bf16
# T4, vote prediction (analysis/2026-11-30_t4-vote-prediction/: five seeds, 42 to 46)
python scripts/t4/baselines.py --debates ddo/debates.json --users ddo/users.json --output outputs/t4_baselines.json   # CPU, more than an hour
python scripts/train_delta.py --dataset-config ddo_winner_politics_ideology --dataset-revision t4 --bf16 --seed 42
python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --micro-batch 2 --seed 42
python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --freeze --seed 42
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --embed-only        # once per task, shared cache
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --output outputs/t4_cv_politics.json
python scripts/t4/compare_fusion.py --model "A user=<run>/predictions_test.json,..." --compare "F pair,A user"
# cross-platform transfer (analysis/2026-11-20_rq2-transfer/, analysis/2026-11-28_rq2-profiles/: three seeds)
python scripts/t1_t2/build_common.py --out outputs/common
python scripts/train_delta.py --dataset-config cmv_common --dataset-revision rq2 --bf16 --seed S
python scripts/train_delta.py --dataset-config ddo_common --dataset-revision rq2 --bf16 --seed S
python scripts/train_delta.py --dataset-config joint_common --dataset-revision rq2 --bf16 --seed S
```

## Dataset configs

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

`cmv_thread_history` adds the listener to the thread task: the rows of `cmv_thread_matched` with
the OP's history written in front of the post, so `original` is `history [SEP] post` and `reply` is
the thread. The history is what the OP wrote in r/changemyview before the post, leaving out
texts edited at or after it (the stored text is the edited version, so a later edit can reveal the
outcome), oldest first, each text tagged `[post]`, `[reply in own thread]` or `[comment]`
(`[no history]` if nothing), cleaned like `cmv_thread`, newest 40,000 characters; `n_history` counts the texts. `[SEP]` is
ModernBERT's separator, so the model reads `history [SEP] post [SEP] thread`. With
`--truncation-side left` an over-long input loses its oldest history and oldest comments first and
keeps the post. Comparing it with `cmv_thread_matched` shows what the listener's history adds.

`cmv_thread_own_history` separates the listener from the arguments, on posts whose OP has a history.
The history holds the OP's earlier posts and their replies in their own threads, each reply after
the comment it answers (`User: ...` then `OP: ...`), and keeps `Edit:` notes and delta awards, since
those show when the OP conceded before. The thread holds only the other users' comments. The number
of those comments (`n_comments`) is matched between the classes. Two more configs have the same rows:

| Config | `original` | `reply` | Comparison |
|--------|------------|---------|------------|
| `cmv_thread_own_history` | history `[SEP]` post | other users' comments | |
| `cmv_thread_own_history_base` | post | other users' comments | vs. the first: what the history adds |
| `cmv_thread_own_history_replies` | post | thread with the OP's replies | vs. base: what the OP's replies in this thread are worth |
| `cmv_thread_own_history_top10` | history `[SEP]` post | the 10 highest-scored other users' comments | vs. `cmv_thread_own_history`: does keeping the most visible comments help? |
| `cmv_thread_own_history_top10_base` | post | the 10 highest-scored other users' comments | vs. `_base` |
| `cmv_thread_own_history_curated` | curated history `[SEP]` post | other users' comments | vs. `cmv_thread_own_history`: does a chosen history beat the full one? |

The curated history fills what the post and the thread leave of ModernBERT's 8,192 tokens (at least
2,000 tokens; when the thread is that long, `--truncation-side left` cuts its oldest comments). The
strongest evidence is last, next to the post: past exchanges (`User: ...` then `OP: ...`, each side
cut to 1,200 characters), as many as fit, with the OP's delta awards first and then their replies to
the highest-scored challenges; the titles of their 20 newest earlier posts; and a summary line such as
`[summary] Earlier posts: 5. Deltas they awarded before: 3 (2 in their own posts).`, counting awards
anywhere in r/changemyview. Only what was written, confirmed and not edited before the post is used.
The challenge scores are final ones.

In the two `top10` configs, the training split leaves out delta threads whose delta-earning comment
is not among the 10, with one no-delta thread of the same comment count for each; validation and test
keep every post, so their test sets equal those of `_base`. The scores are the final ones, counted
after the award, so the selection uses part of the outcome: report these runs as an optimistic estimate.

`cmv_vote_pairs` uses votes as auxiliary training for T1. It has the format of `cmv`: two rows per
pair, both top-level replies to the same post by users other than the OP; `higher` has at least twice
the other's score although it was written later (so its votes do not come from being seen first, as
in Stanford's SHP dataset). Up to 2 pairs per post, no reply in two pairs, split by OP as `cmv`. Train
a model on it, then fine-tune that model on `cmv`.

`cmv_vote_pairs_all` is the larger version, with two kinds of pairs (column `kind`). Both replies of a
pair answer the same parent: the post, or a comment at any depth of the thread (`top_level` says
which). Replies of 10 words or fewer are in no pair: they were 3.4% of the rows, mostly questions
("Source?"), thanks or jokes, and the short ones that won their pair were mostly jokes ("Well... fuck.",
594 points). Only 0.3% of `cmv` replies are that short. Below the top level, `original` is the post
followed by the 3 comments above the replies, the one they answer last, each cut to 1,200 characters
and tagged `[comment by OP]` or `[comment]`, since a deep reply often answers a point made a level or
two up. Only siblings are compared: they answer the same text and are seen by the same readers, while
a deeper comment gets fewer votes just for being deeper.
- `votes`: the rule of `cmv_vote_pairs`, and the higher reply also needs at least 5 points, since in a
  third of `cmv_vote_pairs` it has 2 points or fewer.
- `delta`: a reply that earned a confirmed delta against each of its 5 highest-scored siblings by other
  authors that earned none, so the model also learns that the delta reply beats well-voted replies.

It has two rows per pair, as `cmv`, and is meant for `train_delta.py --pairwise`, which compares the two
replies of each pair: a reply in several pairs is then several lessons (it beats one sibling and loses
to another), not a repeated row. The training split keeps every pair, with no reply in more than 20 of
them so a few giant threads do not dominate (delta pairs are kept first). Validation and test keep up to
2 vote pairs per post with no reply in two, and every delta pair.

T4 (which debater does a voter side with, after Durmus and Cardie 2018) has two tasks, built by
`scripts/t4/build_dataset.py` (Hub branch `t4`, one row per vote, split by debate like T2):
`ddo_persuaded_religion` (the voter changed stance; label = the side they ended on) and `ddo_winner_politics`
(Conservative against Liberal debater; label = the side the voter gave more points). Each also exists as
`<config>_ideology`, with the three ideologies written into `original`. `scripts/t4/train_fusion.py` encodes the
debate and the voter apart; see `analysis/2026-11-30_t4-vote-prediction/`.

## Setup

`bash setup.sh` sets the project up on any Linux or macOS machine with bash and either uv or Python 3.12+
(`--help` lists its options). `setup.sh` at the top level can be run from any folder and calls
`scripts/setup.sh`, which does the work. It
- with [uv](https://docs.astral.sh/uv/) installed (as in the course's grading container), creates the virtual
  environment with `uv venv` and installs `requirements.txt` with `uv pip install`; uv downloads Python 3.12
  itself (or the version or interpreter in `$PYTHON`), so the machine needs no Python;
- without uv, uses `$PYTHON` if set, or else the first of `python3.12`, `python3.13`, `python3.14` and `python3`
  that is 3.12 or newer (the pinned numpy needs Python 3.12), with `python -m venv` and pip;
- puts the environment in `.venv/` (or `--venv <dir>`);
- reports whether PyTorch sees a CUDA GPU (or Apple's MPS), whether the public model repo is reachable, and
  whether your Hugging Face token can read the private dataset repo;
- with `--data`, downloads Webis-CMV-20's `pairs.jsonl` into `cmv/`, and with `--threads` also `threads.jsonl`
  (with the environment's Python, so neither curl nor bunzip2 is needed).

Apart from the uv or pip download cache, it writes only inside the repository and the `--venv` folder. Rerunning
it is safe: it keeps an existing environment and existing data files. If neither uv nor a Python 3.12+ is
installed, install uv, or a Python (python.org, a package manager, conda, pyenv) and point to it:
`PYTHON=/path/to/python3.12 bash setup.sh`.

A `.venv/` that was copied from another machine (for example packed into a zip) is not a working environment and
makes `uv venv` stop with "a virtual environment already exists": delete it and run `bash setup.sh` again. `.venv/`,
`data/`, `outputs/`, `cmv/` and `ddo/` are in `.gitignore`, so a zip made with
`git archive --format=zip -o submission.zip HEAD` leaves them out. `setup.sh` and steps 1 to 4 of the Quick start
(step 3 with `--limit 200`, step 4 as the `--smoke` check) were run on 4 December 2026 in the image
`nvidia/cuda:13.1.2-cudnn-devel-ubuntu24.04` with uv, as a non-root user and without a token, on a CPU: that machine
had no CUDA 13 driver, so the GPU training of step 4 was not run there.

Without bash (e.g. Windows outside WSL), or in an environment you already have (e.g. conda), install the
requirements by hand into Python 3.12+:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`predict.py` and `train_delta.py` stop with a message saying what to do when they run under Python older
than 3.12 or transformers older than 5 (an older transformers cannot read the tokenizers saved with the models).

Authenticate once to load configs from the private dataset repo or to push. Create a token at
<https://huggingface.co/settings/tokens> (a write token to push):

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

# build configs into data/<config> instead of pushing them (no Hub access needed); then train and
# score with --dataset-dir data
python scripts/create_dataset.py --sources cmv cmv_discussion --save-dir data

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

# a config built with create_dataset.py --save-dir data, instead of the Hub
python scripts/train_delta.py --dataset-config cmv --dataset-dir data --pairwise --max-length 8192 --bf16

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

`scripts/predict.py` scores with a trained model outside the Trainer: texts given on the command line, a JSONL
file of `original`/`reply` pairs, or a split of a config (see its `--help`). It prints class probabilities and
the score (logit 1 − logit 0), and with labels, accuracy, AUROC and pairwise accuracy. Use the model's
`--max-length` and `--truncation-side`.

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

## 5. The other tasks: T2 with the voter, T3, T4 and RQ2 transfer

These runs read the private dataset repo (`export HF_TOKEN=...` with access to the org) or the raw DDO corpus
(`ddo/debates.json`, `ddo/users.json`), so they cannot be repeated from the public files alone. Each analysis
folder has the exact commands, the Slurm job ids and the results; `RESULTS.md` has one section per task.

| Task | Scripts | Commands and results |
|---|---|---|
| T2 with the voter's profile, the voting record (an extension of the proposal) and later debates | `scripts/train_delta.py` (`--audience`, `--voter-record`, `--split temporal`), `scripts/t1_t2/` | `analysis/2026-11-17_t2-audience-input/`, `2026-11-20_t2-audience-filled/`, `2026-11-19_t2-voter-record/`, `2026-11-19_t2-temporal-split/`, `2026-11-19_t2-compare-models/` |
| T3 audience profiling | `scripts/t3/` | `analysis/2026-11-16_t3-ddo-dataset/`, `2026-11-16_t3-baselines/`, `2026-11-17_t3-modernbert/`, `2026-11-17_t3-inferred-profiles/` |
| T4 vote prediction | `scripts/t4/` | `analysis/2026-11-30_t4-vote-prediction/` |
| RQ2 transfer between CMV and DDO | `scripts/t1_t2/build_common.py`, `length_baseline.py`, `transfer_scores.py`, `scripts/train_delta.py` | `analysis/2026-11-20_rq2-transfer/`, `2026-11-28_rq2-profiles/` |

The main commands, from the repository root. The analysis READMEs submit the training runs with
`sbatch -A <account> jobs/train.sub <config> <flags>` (section 3), which runs
`python scripts/train_delta.py --dataset-config <config> <flags>`:

```bash
# T2: text only, with the voter's self-reported profile, with T3 labels filled in where the voter reported none
python scripts/train_delta.py --dataset-config ddo_switch --bf16
python scripts/train_delta.py --dataset-config ddo_switch --audience self --bf16
python scripts/train_delta.py --dataset-config ddo_switch --audience filled --audience-revision t3 --bf16
# T2: the voter's record in earlier years (extension), and training on debates through 2015 (temporal split)
python scripts/train_delta.py --dataset-config ddo_switch --voter-record earlier --bf16
python scripts/train_delta.py --dataset-config ddo_switch --split temporal --audience self --bf16
# T2: baselines without the debate text, and the comparison of saved model scores
python scripts/t1_t2/listener_baseline.py --users ddo/users.json
python scripts/t1_t2/compare_models.py --users ddo/users.json \
    --model "Text only=outputs/ddo_switch" --model "Text + audience=outputs/ddo_switch-audience-self"

# T3: dataset, TF-IDF baselines, the ModernBERT model (--smoke: a one-minute check), profiles for every user with text
python scripts/t3/build_dataset.py --users ddo/users.json --debates ddo/debates.json --dry-run
python scripts/t3/baselines.py --output outputs/t3_baselines.json
python scripts/t3/train.py --bf16
python scripts/t3/infer_profiles.py --model outputs/t3_profiles --bf16

# T4: datasets, logistic-regression baselines, late fusion, 5-fold cross-validation on frozen embeddings
python scripts/t4/build_dataset.py --debates ddo/debates.json --users ddo/users.json --dry-run
python scripts/t4/baselines.py --debates ddo/debates.json --users ddo/users.json --output outputs/t4_baselines.json
python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --seed 42
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --embed-only
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --output outputs/t4_cv_politics.json

# RQ2: both platforms in one format, the length baseline, training on one platform or both, scoring across platforms
python scripts/t1_t2/build_common.py --out outputs/common
python scripts/t1_t2/length_baseline.py --data outputs/common --output outputs/length_baseline.json
python scripts/train_delta.py --dataset-config cmv_common --dataset-revision rq2 --bf16
python scripts/train_delta.py --dataset-config ddo_common --dataset-revision rq2 --bf16
python scripts/train_delta.py --dataset-config joint_common --dataset-revision rq2 --bf16
python scripts/train_delta.py --dataset-config ddo_common --dataset-revision rq2 --init-from outputs/cmv_common --bf16
python scripts/train_delta.py --dataset-config ddo_common --dataset-revision rq2 --eval-only outputs/cmv_common --tag by-cmv_common --bf16
```
