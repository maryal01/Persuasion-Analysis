# T1: vote pretraining (stage 1 on Reddit votes, stage 2 on cases and discussions, then T1)

**Status:** done. First experiment: November 2026 (`cmv_vote_pairs_all`). Second experiment: queued 30 November, models and metrics pushed 1 December 2026 (25 runs). One seed (42) per run, except the five T1 configurations of section 5 (seeds 42, 43, 44). The report's Table 1 has the first experiment only.

## Goal
T1 has 8,178 training pairs. Reddit votes give 30 times more. Can a model learn what a convincing reply looks like from votes first, and then do better on T1? Questions:
1. Does vote pretraining (stage 1) raise T1 accuracy?
2. The first vote model mostly picked the longer reply. Is that why it did not help? (vote pairs matched in length)
3. Does a second stage closer to T1's format help: whole challenger branches (*cases*), or cases with the OP's replies (*discussions*), each labelled by votes in three ways (`top`, `max`, `relative`)?
4. Does T1 get better when the OP's replies are put back into each branch?

## What it does
Every model is ModernBERT-base trained with `scripts/train_delta.py --pairwise` (Bradley-Terry loss on the two replies of a pair): 8,192 tokens, bf16, 32 pairs per optimizer step, learning rate 2e-5, up to 3 epochs, best validation checkpoint by pairwise accuracy, seed 42. Vote, case and discussion-pair stages also stop after 5 evaluations (500 steps apart) without improvement; T1-format runs (`cmv`, `cmv_discussion`) train all epochs. `jobs/run_vote_experiments.sh` queues the second experiment on Scholar (2 x A40 per job, `jobs/scholar.sub`).

### Datasets
All in `nlp-final-project11/persuasion-datasets` (private). Pairs per split (train / validation / test); in a delta pair the label-1 reply earned a confirmed delta, in a vote pair it has clearly better votes. Every split is by OP (`split_of`, as `cmv`); no training post of any config below is a T1 validation or test post (checked on the Hub data).

| config | Hub revision | train | validation | test | what a pair is |
|---|---|---|---|---|---|
| `cmv` (T1) | `main` | 8,178 | 1,030 | 1,074 | Webis `pairs.jsonl`: the challenger's branch that earned the delta against a topic-matched branch that did not |
| `cmv_vote_pairs_all` | `main` (`511ad19`) | 249,421 (46,167 delta, 203,254 votes) | 9,501 | 9,693 (5,846 delta, 3,847 votes) | two sibling replies (to the post or to a comment at any depth) by users other than the OP, at least 11 words each. *votes*: the later reply has at least twice the other's score and at least 5 points. *delta*: a delta reply against each of its 5 highest-scored siblings without one |
| `cmv_vote_pairs_length_matched` | `t1-t2` `0de2ac2` | 39,215 (12,860 delta, 26,355 votes) | 3,120 | 3,283 (1,674 delta, 1,609 votes) | as `cmv_vote_pairs_all`, but the longer reply has at most 1.25 times the other's words (a delta reply's 5 rivals are chosen among those) |
| `cmv_vote_pairs_length_matched_delta` | `t1-t2` `50e829f` | 12,860 | 1,628 | 1,674 | only the delta pairs of the config above (same pairs) |
| `cmv_case_pairs_{top,max,relative}` | `t1-t2` `e0e076a` | 26,150 / 26,057 / 16,353 (14,001 delta in each) | 2,654 / 2,647 / 2,004 | 2,784 / 2,774 / 2,048 | two *cases* of a post, each built as T1's branches (a top-level reply and the same author's later comments under it, cut after the delta comment), at most 1.25 times the other's words and one comment more. *delta*: a delta case against the 5 highest-scored (by top-level reply) cases without one, the same pairs in all three configs. *votes*: no delta on either, the later case has clearly better votes under the label: `top` its top-level reply's score, `max` its best comment's score (both at least twice the other's and at least 5 points), `relative` the mean percentile of its comments among their siblings |
| `cmv_discussion`, `cmv_discussion_op_only` | `t1-t2` `9329496` | 8,178 | 1,030 | 1,074 | T1's pairs with the OP's replies put back as `Challenger:` / `OP:` turns (OP comments written before the branch's last comment, none with a delta symbol); `_op_only` keeps only the OP's turns (`""` when the OP did not answer) |
| `cmv_discussion_pairs_{top,max,relative}` | `t1-t2` `0f996bf` | 26,078 / 25,996 / 16,263 (13,845 delta in each) | 2,656 / 2,652 / 1,997 | 2,755 / 2,742 / 2,043 | the case pairs with the OP's replies in each case, as `cmv_discussion` (the size match counts the OP's words) |

### Runs
`LM` stands for `cmv_vote_pairs_length_matched-pairwise-rev0de2ac2` (the stage-1 model of the second experiment). Each run of the second experiment is a branch of the public model repo [`nlp-final-project11/nlp-project-modernbert`](https://huggingface.co/nlp-final-project11/nlp-project-modernbert) with `metrics-test.json` and `scores-{validation,test}.jsonl`; training runs also hold the model (load with `--init-from nlp-final-project11/nlp-project-modernbert@<branch>`).

| step | branch | what |
|---|---|---|
| 1 | `cmv_vote_pairs_length_matched-pairwise-eval-rev0de2ac2-from-cmv_vote_pairs_all-pairwise` | first vote model, tested on the length-matched vote pairs |
| 2 | `cmv_vote_pairs_length_matched_delta-pairwise-rev50e829f` | delta pairs only (baseline for 3) |
| 3 | `LM` | stage 1: length-matched vote + delta pairs |
| 4 | `cmv-pairwise-eval-from-LM` | stage 1 on T1, no T1 training |
| 5 | `cmv_case_pairs_<label>-pairwise-reve0e076a-from-LM` | stage 2 on cases, per label |
| 5 | `cmv-pairwise-eval-from-cmv_case_pairs_<label>-pairwise-reve0e076a-from-LM` | ... on T1, no T1 training |
| 6 | `cmv_discussion-pairwise-rev9329496`, `cmv_discussion_op_only-pairwise-rev9329496` | T1 with the OP's replies / only the OP's replies, from ModernBERT-base |
| 7 | `cmv_discussion_pairs_<label>-pairwise-rev0f996bf-from-LM` | stage 2 on discussions, per label |
| 7 | `cmv_discussion-pairwise-eval-rev9329496-from-cmv_discussion_pairs_<label>-...`, `cmv-pairwise-eval-from-cmv_discussion_pairs_<label>-...` | ... on T1 with and without the OP's replies, no T1 training |
| 7 | `cmv_discussion-pairwise-rev9329496-from-cmv_discussion_pairs_<label>-...` | ... then T1 with the OP's replies |
| 8 | `cmv-pairwise-from-LM` | stage 1, then T1 |

The first experiment's vote model is the private repo `nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise`. Its T1 runs (`cmv`, `cmv-pairwise`, `cmv-pairwise-from-cmv_vote_pairs_all-pairwise`, the `--eval-only` run) were not pushed; they are in `outputs/` on Scholar. The job logs of the vote pretraining and of the two pairwise T1 runs are in `first_experiment_logs/`.

## Run
The commands below ran at commit `a783fde` of branch `vote-pretraining`, before it was merged with `main`. There, `train_delta.py` read 8,192 tokens by default and named three options differently: `--init-model` is now `--init-from`, `--eval-only --init-model <model>` is now `--eval-only <model>` (with a `--tag`), and `--push` (to a branch of the public repo) is now `--push-branch`. Run names changed with them (`-from-<model>` is now `-init-<model>`, and `-len8192` is added); `jobs/run_vote_experiments.sh` on `main` uses the new options. To rerun exactly what is reported here, check out `a783fde`.

Datasets (Webis-CMV-20 `threads.jsonl` / `pairs.jsonl` in `cmv/`):
```bash
python scripts/create_dataset.py --sources cmv_vote_pairs_length_matched cmv_case_pairs cmv_discussion cmv_discussion_pairs --hub-branch t1-t2
```
`cmv_discussion_pairs` builds only `_top`; `_max` and `_relative` were built with `case_pair_configs(<cmv>/threads.jsonl, with_op=True, labels=("max", "relative"))` from the same file and pushed to `t1-t2`.

Training and evaluation (second experiment), from a clone on Scholar scratch with `HF_TOKEN` exported:
```bash
bash jobs/run_vote_experiments.sh smoke
bash jobs/run_vote_experiments.sh
```
First experiment (the command lines were not kept; reconstructed from the run names and the recorded settings):
```bash
sbatch jobs/scholar.sub cmv_vote_pairs_all --pairwise --bf16 --early-stopping 5 --push
sbatch jobs/scholar.sub cmv --bf16
sbatch jobs/scholar.sub cmv --pairwise --bf16
sbatch jobs/scholar.sub cmv --pairwise --bf16 --init-model nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise
sbatch jobs/scholar.sub cmv --pairwise --eval-only --init-model nlp-final-project11/nlp-project-modernbert-cmv_vote_pairs_all-pairwise
```
Posting-time baseline of section 1 (Webis-CMV-20 `pairs.jsonl` in `cmv/`; about 15 seconds):
```bash
python scripts/t1_t2/timing_baseline.py --pairs cmv/pairs.jsonl
```
Tables below (every number of the second experiment; about 5 minutes, the baselines download the test splits):
```bash
LM=cmv_vote_pairs_length_matched-pairwise-rev0de2ac2
python scripts/vote_runs_report.py \
  --baseline cmv@main \
  --baseline cmv_vote_pairs_length_matched@0de2ac276e48e44172158faeeb0eaa48aad90edc \
  --baseline cmv_vote_pairs_length_matched_delta@50e829f80c60f27cc6255e0e56c0b8ed2d277e76 \
  --baseline cmv_case_pairs_top@e0e076ab4b3d332e0a3d8bd440d2281de6da04b2 \
  --baseline cmv_case_pairs_max@e0e076ab4b3d332e0a3d8bd440d2281de6da04b2 \
  --baseline cmv_case_pairs_relative@e0e076ab4b3d332e0a3d8bd440d2281de6da04b2 \
  --baseline cmv_discussion@93294962d28d6570b5f9c863db3c7d03eecd3284 \
  --baseline cmv_discussion_op_only@93294962d28d6570b5f9c863db3c7d03eecd3284 \
  --baseline cmv_discussion_pairs_top@0f996bfc5568831d2b4a3d07f45c49f361c01752 \
  --baseline cmv_discussion_pairs_max@0f996bfc5568831d2b4a3d07f45c49f361c01752 \
  --baseline cmv_discussion_pairs_relative@0f996bfc5568831d2b4a3d07f45c49f361c01752 \
  --compare cmv_vote_pairs_length_matched-pairwise-eval-rev0de2ac2-from-cmv_vote_pairs_all-pairwise $LM \
  --compare $LM cmv_vote_pairs_length_matched_delta-pairwise-rev50e829f \
  --compare cmv-pairwise-eval-from-cmv_case_pairs_top-pairwise-reve0e076a-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv-pairwise-eval-from-cmv_case_pairs_max-pairwise-reve0e076a-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv-pairwise-eval-from-cmv_case_pairs_relative-pairwise-reve0e076a-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv-pairwise-eval-from-cmv_discussion_pairs_top-pairwise-rev0f996bf-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv-pairwise-eval-from-cmv_discussion_pairs_max-pairwise-rev0f996bf-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv-pairwise-eval-from-cmv_discussion_pairs_relative-pairwise-rev0f996bf-from-$LM cmv-pairwise-eval-from-$LM \
  --compare cmv_discussion-pairwise-rev9329496-from-cmv_discussion_pairs_top-pairwise-rev0f996bf-from-$LM cmv_discussion-pairwise-rev9329496 \
  --compare cmv_discussion-pairwise-rev9329496-from-cmv_discussion_pairs_max-pairwise-rev0f996bf-from-$LM cmv_discussion-pairwise-rev9329496 \
  --compare cmv_discussion-pairwise-rev9329496-from-cmv_discussion_pairs_relative-pairwise-rev0f996bf-from-$LM cmv_discussion-pairwise-rev9329496 \
  --compare cmv_discussion-pairwise-rev9329496 cmv-pairwise-from-$LM \
  --compare cmv_discussion-pairwise-rev9329496 cmv_discussion_op_only-pairwise-rev9329496
```

## Results
Pairwise accuracy (%): the share of test pairs whose label-1 reply scores higher (chance 50). *Shorter won*: accuracy on the pairs whose label-1 reply is the shorter one; below 50 means the model mostly ranks by length. On T1 (1,074 pairs from 615 posts) a single run's 95% interval is about ±2.8 points. Paired differences use the same test pairs for both runs, with a 95% interval from 2,000 bootstrap resamples of posts.

### 1. First experiment: vote pairs as they come (`cmv_vote_pairs_all`)
From the job logs (these T1 runs were not pushed, so they cannot be recomputed or paired with the runs below). The logs of three of the jobs are in `first_experiment_logs/` (Scholar, 27 November 2026, two A40 GPUs each): 495810 is the vote pretraining, 495819 `cmv-pairwise` and 495817 the vote model then T1. `repro-info.txt` in the same folder has the Slurm record of the three jobs, the saved training settings of the two T1 runs and the git reflog of the clone. Progress bars, terminal control codes and empty lines were removed from the logs; every other line is unchanged, and the unedited files are in the clone on Scholar. The logs of the row-wise run and of the `--eval-only` run are not in the folder.

| model | T1 acc. | T1 shorter won |
|---|---|---|
| longer reply wins | 52.9 | 0.0 |
| earlier reply wins (logistic regression on posting times; `scripts/t1_t2/timing_baseline.py`) | 65.5 | - |
| ModernBERT, row-wise (`cmv`) | 67.3 | - |
| ModernBERT, pairwise (`cmv-pairwise`) | 67.6 | 57.7 |
| vote model, no T1 training | 58.2 | 22.4 |
| vote model, then T1 | 67.9 | 60.1 |

The posting-time baseline reads no text: a logistic regression on log(seconds between the post and the reply's first comment), fit on the training rows. It ranks the earlier reply higher, so its pairwise accuracy is that of "the earlier reply wins": 65.5% (95% interval 62.3-68.8). Its row-wise test AUROC is 0.650 (0.624-0.675; both intervals resample the 615 test posts), against 0.648 (0.628-0.670) for ModernBERT trained on CMV alone, the mean of three seeds on the same 2,148 test replies (`cmv_common` in `analysis/2026-11-20_rq2-transfer/`).

On its own test set (9,693 pairs) the vote model reaches 71.1% (shorter won 23.7%), where the longer reply wins 69.2%: 70.5% on delta pairs (longer reply 70.0%), 72.1% on vote pairs (longer reply 68.0%).

Two of these numbers were recomputed on 4 December 2026 (`analysis/2026-12-03_fill-report-tables/`, last section): an `--eval-only` run of the vote model on another machine gives 58.2 / 22.2 for the row without T1 training (shorter won differs from the log by about one pair; the report uses 22.2), and the longer reply wins 69.2% of the vote test pairs.

### 2. Length-matched vote pairs (stage 1)
On the length-matched vote test (3,283 pairs; the longer reply wins 49.9%, measured as `train_delta.py` counts words):

| model | all | delta pairs (1,674) | vote pairs (1,609) | shorter won |
|---|---|---|---|---|
| first vote model (step 1) | **60.0** | 57.1 | **63.0** | 55.7 |
| length-matched vote + delta (step 3, `LM`) | 58.8 | **57.6** | 60.1 | 60.3 |
| length-matched delta pairs only (step 2) | - | 56.1 | - | 56.2 |

- First minus `LM`: +1.2 [-0.8, +3.2]. `LM` minus delta-only, on the same 1,674 delta pairs: +1.5 [-2.4, +5.5].

On T1:

| model | T1 acc. | shorter won |
|---|---|---|
| first vote model, no T1 training | 58.2 | 22.4 |
| `LM`, no T1 training (step 4) | 60.2 | 57.3 |
| first vote model, then T1 | 67.9 | 60.1 |
| `LM`, then T1 (step 8) | 68.0 | 59.5 |

### 3. Stage 2: cases and discussions, per vote label
Stage 2 starts from `LM`. "Change" is against `LM` on T1 without T1 training (60.2%), paired.

| stage 2 | label | own test | own test, delta / votes | T1, no T1 training | shorter won | change [95%] |
|---|---|---|---|---|---|---|
| cases | top | 59.8 | 59.5 / 60.5 | 61.4 | 38.7 | +1.1 [-2.2, +4.4] |
| cases | max | 59.6 | 58.1 / 62.7 | 61.3 | 56.5 | +1.0 [-1.5, +3.3] |
| cases | relative | 59.8 | 59.9 / 58.3 | 60.8 | 39.7 | +0.6 [-2.7, +3.7] |
| discussions | top | 62.2 | 61.9 / 62.8 | **62.3** | 44.0 | +2.0 [-1.2, +5.2] |
| discussions | max | 61.0 | 61.3 / 60.3 | 59.3 | 33.1 | -0.9 [-4.5, +2.5] |
| discussions | relative | 62.8 | 62.9 / 61.6 | 61.2 | 48.0 | +0.9 [-2.3, +4.0] |

The longer case wins 50.0-51.2% of each stage-2 test split.

The discussion models on T1 with the OP's replies (`cmv_discussion`), without and with T1 training. "Change" is against `cmv_discussion` trained from ModernBERT-base (68.2%), paired:

| label | no T1 training (shorter won) | then T1 with the OP's replies (shorter won) | change [95%] |
|---|---|---|---|
| top | 62.2 (45.1) | **68.6** (60.6) | +0.4 [-2.7, +3.6] |
| max | 60.2 (37.5) | 68.3 (59.4) | +0.1 [-2.7, +2.9] |
| relative | 60.3 (50.6) | 67.5 (60.8) | -0.7 [-3.6, +2.2] |

### 4. The OP's replies in T1
| model | T1 acc. | shorter won |
|---|---|---|
| `cmv_discussion` (challenger and OP turns), from ModernBERT-base | 68.2 | 58.4 |
| `cmv_discussion_op_only` (OP turns only) | 51.9 | 20.8 |

- `cmv_discussion` minus `LM` then T1 (plain T1 input): +0.2 [-2.7, +3.2]. Against `cmv-pairwise` of the first experiment (67.6%, not paired): +0.6.
- In 621 of the 1,074 test pairs (58%) the OP answered neither branch, so both `_op_only` inputs are empty and the model scores exactly 50% there. On the other 453 pairs it reaches 54.5% (about ±4.6). The OP answered only the delta branch in 199 pairs, only the other one in 155, and both in 99. (One-off check on the pushed scores and the `n_op_turns` column; not in `vote_runs_report.py`.)

### 5. Three seeds for the five T1 configurations
Seeds 43 and 44 were added on 3 December 2026 for the configurations below, reusing the stage-1/stage-2 checkpoints (no pretraining repeated), the same datasets and revisions, and the same settings. Test pairwise accuracy (%) / AUROC (x100); validation numbers per seed are in the table file.

| Configuration | acc. s42 / s43 / s44 | acc. mean ± std | AUROC s42 / s43 / s44 | AUROC mean ± std |
|---|---|---|---|---|
| ModernBERT pairwise baseline | 67.3† / 68.8 / 66.4 | 67.5 ± 1.2 | 58.4 / 60.1 / 58.0 | 58.8 ± 1.1 |
| Vote pretraining + T1 | 66.9† / 67.0 / 67.2 | 67.1 ± 0.1 | 60.0 / 61.0 / 60.9 | 60.6 ± 0.6 |
| Length-matched vote pretraining + T1 | 68.0 / 68.0 / 67.5 | 67.8 ± 0.3 | 59.6 / 59.3 / 59.4 | 59.4 ± 0.2 |
| ModernBERT + OP replies | 68.2 / 67.8 / 67.0 | 67.7 ± 0.6 | 60.1 / 59.7 / 61.3 | 60.4 ± 0.8 |
| Two-stage discussion (top) + T1 with OP replies | 68.6 / 68.1 / 67.5 | 68.1 ± 0.6 | 60.6 / 61.0 / 60.6 | 60.7 ± 0.3 |

- Sample std (ddof=1) over three seeds.
- † Seed 42 of the first two rows is a **rerun on 3 December 2026** (the original runs were not pushed: according to Manish their models are in `outputs/` on Scholar and no test scores were saved, so they cannot be paired with the other runs; original job-log accuracies 67.6 and 67.9 and AUROC 59.5 and 60.6, see `first_experiment_logs/`; not in the statistics). The reruns are not bit-identical to the originals (-0.3 and -1.0 points), a measure of run-to-run noise beyond the seed: the originals ran on two GPUs with code that did not set the seed before building the model. With the log values instead, the accuracy means would be 67.6 ± 1.2 and 67.4 ± 0.5 and the AUROC means 59.2 ± 1.1 and 60.8 ± 0.2. AUROC is the one `train_delta.py` computes for every model (row-wise or pairwise): rank AUROC of score = logit1 - logit0 over the 2,148 test rows; checked against sklearn `roc_auc_score` on the saved scores (max difference 1e-16, 12 local runs).
- The spread between seeds (up to 2.4 points for the baseline) is as large as every difference between configurations; the 0.5-point gain of the two-stage model over the baseline in seed 42 is not a reliable effect. The ranking by mean accuracy (two-stage first) is not significant.
- Deviation from seed 42: 1 pair per forward pass x 32 accumulation on one RTX 6000 Ada instead of 4 x 8 on an A100 (same 32 pairs per step). Baseline and vote+T1 flags are reconstructed (their seed-42 numbers are reruns, see †) (`cmv --pairwise --bf16`), as noted above.
- Saved in git: `seed_results/` (`summary.json` with test and validation metrics per seed, `table.md`, `metrics/<run>.json` of seeds 43 and 44, `run_progress.log`). Scores and models stay in `outputs/` (not committed).
- Seed-42 reruns: `seed_results/run_seed42_reruns.sh` (2 GPUs, about 25 min).
- Run (from the repo root, 4 GPUs, about 1 h 10 min; run folders `outputs/<run>-seed43|44`, logs in `/data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/logs/`):
```bash
bash jobs/run_t1_seeds_local.sh
python -I scripts/t1_seed_report.py --out-dir /data/datasets/tezcanb/nlp_outputs/t1_vote_seeds
```
- Both scripts ran at commit `3aa6fb8` (branch `vote-pretraining-seeds`), with the `train_delta.py` from before the merge with `main`. They pass `--init-model` and rely on its 8,192-token default; on `main` the option is `--init-from` and the default is 4,096 tokens (`--max-length 8192`), so they do not run unchanged there. To rerun them, check out `3aa6fb8`.

### Summary
- **Vote pretraining does not raise T1**, with or without length matching: 67.9% and 68.0% after T1 training, against 67.6% for T1 alone. Every model trained on T1 at the end lands at 67.5-68.6%, within one single-run interval.
- **Length matching removes the length bias but not the gap.** The stage-1 model no longer prefers the longer reply (shorter won 22.4% -> 57.3% on T1), and it does slightly better on T1 without T1 training (58.2% -> 60.2%, not paired).
- **The first vote model learned more than length.** On length-matched pairs, where length gives 49.9%, it reaches 60.0%, as good as the model trained on them (+1.2 [-0.8, +3.2]), probably from its 6 times more pairs.
- **Stage 2 adds at most 2 points on T1** without T1 training (-0.9 to +2.0; no interval excludes zero), and nothing after T1 training. The vote label (`top`, `max`, `relative`) changes little; `top` and `relative` stage-2 models lean on length again on T1 (shorter won 39-48%).
- **The OP's replies do not help pick the delta reply** (68.2% with them vs 68.0%); on their own they are near chance, but the OP answered neither branch in most pairs.

## Notes
- One seed per run. Intervals resample posts; the report resamples OPs, which can give somewhat wider intervals.
- "No T1 training" means no training on T1's pairs. Stage 1 and stage 2 contain delta pairs (a delta reply or case against its highest-scored rivals of similar size), so these models have seen delta labels, but from other pairs than T1's topic-matched ones and from no T1 validation or test post.
- The length baselines count words as `train_delta.py` does (whitespace tokens of the reply). The length match of the datasets uses `[A-Za-z0-9']+` words, so on the length-matched splits the longer reply wins 49.6-51.2% here.
- The first experiment's numbers come from its job logs and the report, except the posting-time baseline, which `timing_baseline.py` recomputes; the per-kind vote-test numbers come from a later `--eval-only` job. Only its vote model is on the Hub. Three of the job logs are in `first_experiment_logs/`.
- All 25 branches were uploaded on 1 December 2026 between 15:05 and 15:06 UTC. The job ids were not recorded, so these runs have no rows in `RESULTS.md` yet.
- The model repo is public: models, metrics and test scores (pair and post ids, labels, scores; no text). `config.json` and `training_args.bin` of every branch were checked for Hugging Face tokens; none found.
- The dataset builders (`build_cmv_vote_pairs_all`, `build_cmv_case_pairs`, `build_cmv_discussion`, `build_cmv_discussion_pairs`) are in `scripts/create_dataset.py` of a working copy and not committed to this branch yet.
