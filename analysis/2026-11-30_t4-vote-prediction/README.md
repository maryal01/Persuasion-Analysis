# T4: DDO vote prediction after Durmus and Cardie (2018)

**Status:** run on 2026-11-30 and 2026-12-01. **Does the debate text improve the prediction beyond what is
known about the voter? Yes, a little.** In 5-fold cross-validation over all votes (grouped by debate), a head
on frozen Pro and Con embeddings plus the voter's information beats the voter's information alone by 3.4
accuracy points (95% interval 0.8 to 6.1, p = 0.012) and 0.027 AUROC (0.000 to 0.055, p = 0.052) on Task 2
(1,480 votes), and by 2.6 points (−2.1 to 7.2) and 0.049 AUROC (−0.001 to 0.100, p = 0.057) on Task 1
(745 votes). The sign is the same in three assignments of debates to folds. The text alone is above the
majority side on both tasks (Task 2: 64.5% against 54.5%). Writing the voter's ideology into the text of a
fine-tuned ModernBERT gives chance (48%) on one held-out split; encoding the two sides apart from the voter
gives 79%. The linguistic baselines use only the features that need no lexicon.

## Goal

The proposal names Durmus and Cardie (2018), "Exploring the Role of Prior Beliefs for Argument Persuasion"
(NAACL), as the DDO vote-prediction work to reproduce. Their question is per voter: which debater does an
individual voter side with, given the voter's and the debaters' ideologies and the debate text. Questions
here: do we get the paper's pattern (user features beat language features) on our copy of the corpus, and
does a fine-tuned encoder add to it.

The 2019 paper (Durmus and Cardie, ACL, the corpus paper) predicts the winner of a whole debate instead and
is not what T4 refers to.

## What it does

- **`scripts/t4/build_dataset.py`** builds, one row per vote, two tasks (each with a text-only config and
  an `_ideology` config that writes `Voter: X. Pro debater: Y. Con debater: Z.` into `original`; same rows
  and splits, shared with T2 by debate):
  - `ddo_persuaded_religion` (paper's Task 1, Criterion 2): the two debaters have different religious
    ideologies, the voter has one of them and changed stance; label = the side the voter ended on.
    745 votes (598 / 88 / 59).
  - `ddo_winner_politics` (Task 2, Criterion 1): one debater Conservative, the other Liberal, the voter
    one of the two; label = the side the voter gave more total points (equal points left out).
    1,480 votes (1,187 / 141 / 152).
  - Big-issues similarity is masked: the share of issues with the same answer among those both users
    answered (at least 5 shared; `--min-shared`). The paper drops users with any "not saying" answer, which
    leaves 3,732 of 45,348 users and similarity for 39 of 745 (Task 1) and 143 of 1,480 (Task 2) votes;
    masking gives 511 and 1,300.
- **`scripts/t4/baselines.py`**: logistic regression on user features (ideology match, similarity) and on
  linguistic features, 5-fold cross-validation grouped by debate, C chosen by 3-fold CV (as in the paper).
  Linguistic features: length, references to the opponent, politeness, evidence cues, pronouns, modal
  verbs, links, numbers, exclamations, questions, tf-idf (1 to 3-grams). The paper's lexicon features
  (sentiment, subjectivity, connotation, argument lexicon, spelling) are not built.
- **`scripts/t4/train_fusion.py`**: the voter's information encoded apart from the debate and joined in
  front of the classifier (`--variant`): `user` (MLP only), `late_mlp` (ModernBERT on resolution and whole
  debate + MLP), `late_bert` (a second ModernBERT on the ideology line), `pair` (one ModernBERT with shared
  weights on the Pro and the Con turns, `[h_pro; h_con; h_pro − h_con; h_user]`); `--freeze` embeds once and
  trains only the head. Six epochs (60 for frozen and `user`), the epoch with the best validation AUROC is
  reported, class-weighted loss, micro-batch 2 with accumulation to 16.
- **`scripts/t4/cv_frozen.py`**: a frozen ModernBERT embeds the Pro and the Con turns of every debate once
  (2,048 tokens per side, cached); heads on the cached embeddings are cross-validated in 5 folds grouped by
  debate, on all votes of the task: majority, logistic regression on the user features, `U` (MLP on the
  user features), `T` (head on `[h_pro; h_con; h_pro − h_con]`, the text alone) and `P` (text and voter, the
  frozen `pair` model). Each fold gives 10% of its training debates to a validation set that picks the epoch;
  five initialisations per head; three assignments of debates to folds (the first is the main result).
  Intervals and p-values: bootstrap over debates of the pooled out-of-fold scores.
- **`scripts/t4/compare_fusion.py`**: seed-averaged scores, 95% intervals and paired differences from a
  bootstrap over debates.
- The early-fusion runs (text only, and the ideology line in the text) use `scripts/train_delta.py`
  unchanged, at 4,096 tokens and, as diagnostics, at 1,024 and 64.

## Run

```bash
python scripts/t4/build_dataset.py --debates ddo/debates.json --users ddo/users.json --revision t4   # Hub branch t4
python scripts/t4/baselines.py --debates ddo/debates.json --users ddo/users.json --output outputs/t4_baselines.json
python scripts/train_delta.py --dataset-config ddo_winner_politics_ideology --dataset-revision t4 --bf16 --seed 42
python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --micro-batch 2 --seed 42
python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --freeze --seed 42
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --embed-only      # once per task, shared cache
python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --output outputs/t4_cv_politics.json
python scripts/t4/compare_fusion.py --model "A user=<run>/predictions_test.json,..." --compare "F pair,A user"
```

`debates.json` and `users.json` are the DDO files of the corpus. Five seeds (42 to 46) per run.

## Results

### Does the text help beyond the voter? 5-fold cross-validation on frozen Pro/Con embeddings

Pooled out-of-fold scores of all votes (main assignment of debates to folds); 95% intervals from a bootstrap
over debates. Task 2: 1,480 votes from 624 debates; Task 1: 745 votes from 653 debates.

| Model | Task 2 accuracy | Task 2 AUROC | Task 1 accuracy | Task 1 AUROC |
|---|---|---|---|---|
| Majority side | 54.5 (51.1–57.9) | 0.500 | 57.6 (53.9–61.2) | 0.500 |
| Logistic regression, user features | 69.1 (66.2–71.7) | 0.742 (0.710–0.773) | 58.0 (54.4–61.6) | 0.566 (0.523–0.608) |
| U: MLP on user features | 69.4 (66.5–72.0) | 0.756 (0.725–0.785) | 59.1 (55.4–62.7) | 0.613 (0.571–0.655) |
| T: text only (Pro/Con embeddings) | 64.5 (61.3–67.6) | 0.684 (0.650–0.718) | 60.1 (56.5–63.7) | 0.631 (0.589–0.672) |
| **P: text and user features** | **72.8 (70.0–75.5)** | **0.783 (0.754–0.811)** | **61.6 (58.0–65.3)** | **0.662 (0.620–0.703)** |

| Difference | Task 2 accuracy (points) | p | Task 2 AUROC | p | Task 1 accuracy (points) | p | Task 1 AUROC | p |
|---|---|---|---|---|---|---|---|---|
| **P − U** (what the text adds) | **+3.4 (0.8 to 6.1)** | 0.012 | +0.027 (0.000 to 0.055) | 0.052 | +2.6 (−2.1 to 7.2) | 0.30 | +0.049 (−0.001 to 0.100) | 0.057 |
| P − T (what the voter adds) | +8.3 (5.0 to 11.6) | 0.0001 | +0.099 (0.069 to 0.129) | 0.0001 | +1.5 (−1.7 to 4.7) | 0.38 | +0.031 (0.001 to 0.061) | 0.041 |
| T − majority | +9.9 (5.8 to 14.2) | 0.0001 | +0.184 (0.150 to 0.218) | 0.0001 | +2.6 (−2.4 to 7.5) | 0.34 | +0.131 (0.089 to 0.172) | 0.0001 |

P − U in the three assignments of debates to folds (accuracy points, AUROC): Task 2 +3.4 / +0.027,
+2.6 / +0.049, +2.6 / +0.037; Task 1 +2.6 / +0.049, +6.7 / +0.081, +3.0 / +0.075.

- **The text adds a small, consistent amount to the voter's information.** About 3 accuracy points and
  0.03 to 0.05 AUROC; the accuracy gain is significant on Task 2 only, the AUROC gain is borderline on both
  (p = 0.05 to 0.06), and its sign never changes across the three assignments. On one held-out split
  (below) the same comparison was not significant because the test split has 152 votes.
- **The voter's information explains most of Task 2** (69% from the user features alone), and the text most
  of the little there is on Task 1, where the user features hardly beat the majority side.
- **Part of the text signal is not personal.** `T` knows nothing about the voter, and it is 10 points above the
  majority side on Task 2: it recognises which side tends to win a debate with most of its voters. So `P − U`
  mixes "the debate persuades this kind of voter" with "this debate was won by one side". The data here
  cannot separate the two; a test would need the voter's information shuffled between votes of the same
  debate.

### Macro-F1 (the proposal's T4 metric), same cross-validation

Rerun on 2026-12-03 of `cv_frozen.py --repeats 1` (the main assignment of debates to folds, five initialisations
per head), with macro-F1 added: the mean F1 of `pro` and `con` from `per_class_scores` of `scripts/train_delta.py`,
the macro-F1 of T1 to T3. 95% intervals from a bootstrap over debates. The embeddings of this rerun were computed in
fp32 on an Apple GPU, not in bf16 on CUDA, so the neural heads differ slightly from the table above: majority and
logistic regression are identical; U, T and P are within 1.1 accuracy points and 0.012 AUROC of it.

| Model | Task 2 macro-F1 | Task 2 accuracy / AUROC (rerun) | Task 1 macro-F1 | Task 1 accuracy / AUROC (rerun) |
|---|---|---|---|---|
| Majority side | 0.353 (0.338–0.367) | 54.5 / 0.500 | 0.365 (0.350–0.380) | 57.6 / 0.500 |
| Logistic regression, user features | 0.688 (0.659–0.715) | 69.1 / 0.742 | 0.504 (0.468–0.538) | 58.0 / 0.566 |
| U: MLP on user features | 0.696 (0.667–0.722) | 69.6 / 0.755 | 0.584 (0.547–0.620) | 58.9 / 0.617 |
| T: text only (Pro/Con embeddings) | 0.630 (0.598–0.663) | 63.4 / 0.688 | 0.587 (0.549–0.623) | 59.2 / 0.638 |
| **P: text and user features** | **0.726 (0.697–0.753)** | **72.8 / 0.787** | **0.618 (0.582–0.654)** | **62.0 / 0.674** |

| Difference (macro-F1) | Task 2 | p | Task 1 | p |
|---|---|---|---|---|
| **P − U** (what the text adds) | **+0.030 (0.004 to 0.057)** | 0.023 | +0.034 (−0.013 to 0.083) | 0.16 |
| P − T (what the voter adds) | +0.095 (0.061 to 0.129) | 0.0001 | +0.031 (−0.003 to 0.066) | 0.074 |
| T − majority | +0.277 (0.240 to 0.314) | 0.0001 | +0.221 (0.181 to 0.262) | 0.0001 |

- **Macro-F1 gives the same answer as accuracy.** On Task 2 the text adds 0.030 macro-F1 beyond the voter's
  information (significant); on Task 1 the gain has the same size and is not significant.
- **On Task 1, macro-F1 shows what accuracy hides:** logistic regression on the user features has the accuracy of the
  majority side (58.0 against 57.6) but macro-F1 0.504, because it predicts the majority side for most votes; the
  ideology match alone predicts only the majority side (macro-F1 0.365, the majority's own; baselines below).
- The majority side's macro-F1 is about 0.35 by construction (F1 0 on the class it never predicts).
- In this rerun, P − U in AUROC is +0.032 (p = 0.021) on Task 2 and +0.057 (p = 0.026) on Task 1, against
  p = 0.052 and 0.057 above: the AUROC gain is borderline and moves across or near p = 0.05 with the embeddings.

### Models on one held-out split, mean of five seeds (accuracy / AUROC)

| Model | Task 2 politics (152 test votes) | Task 1 religion (59 test votes) |
|---|---|---|
| B text only, 4,096 tokens | 48.3 / 0.462 | 48.5 / 0.490 |
| C ideology line in the text, 4,096 tokens | 47.6 / 0.462 | 50.2 / 0.497 |
| C, 64 tokens (the line and little else) | 58.0 / 0.670 | 42.7 / 0.446 |
| A user features only (MLP) | 73.4 / 0.840 | 60.3 / 0.615 |
| D late fusion, MLP on user features | 74.1 / 0.784 | 47.8 / 0.525 |
| E late fusion, second ModernBERT on the ideology line | 70.0 / 0.751 | 52.5 / 0.478 |
| **F Pro and Con encoded apart, shared weights** | **78.9 / 0.860** | 58.3 / 0.611 |
| G(D) D with the encoder frozen | 69.2 / 0.805 | 49.5 / 0.514 |
| G(F) F with the encoder frozen | **79.9 / 0.858** | 46.1 / 0.482 |

Standard deviations over seeds, in accuracy points: on Task 2 from 0.5 (`user`) to 7.2 (E), F 2.5 and G(F)
1.4; on Task 1 from 2.5 (G(F)) to 9.4 (E).

### Task 2 with intervals (scores averaged over the five seeds; 55 debates, bootstrap over debates)

| Model | Accuracy (95% interval) | AUROC (95% interval) |
|---|---|---|
| A user | 73.0 (63.1–80.7) | 0.840 (0.742–0.905) |
| D | 76.3 (66.7–83.9) | 0.786 (0.668–0.877) |
| E | 71.7 (60.3–80.4) | 0.754 (0.635–0.848) |
| F | 78.9 (69.7–86.3) | 0.873 (0.799–0.928) |
| G(F) | 79.6 (70.6–87.2) | 0.866 (0.791–0.922) |

| Difference | Accuracy (points) | p | AUROC | p |
|---|---|---|---|---|
| F − A | +5.9 (−2.6 to +15.3) | 0.20 | +0.034 (−0.036 to +0.120) | 0.35 |
| F − D | +2.6 (−5.9 to +11.6) | 0.59 | +0.088 (+0.009 to +0.183) | 0.029 |
| F − E | +7.2 (0.0 to +15.6) | 0.065 | +0.120 (+0.045 to +0.204) | 0.001 |
| G(F) − F | +0.7 (−4.9 to +6.7) | 0.90 | −0.008 (−0.046 to +0.029) | 0.69 |

### Baselines, 5-fold cross-validation grouped by debate (accuracy)

| | Majority | Ideology match | Similarity | Match + similarity | Linguistic | Match + linguistic | Match + similarity + linguistic |
|---|---|---|---|---|---|---|---|
| Task 2, all 1,480 votes | 54.5 | 69.9 | | | 62.4 | 72.8 | |
| Task 2, 1,300 votes with similarity | 54.1 | 71.9 | 71.2 | 72.8 | 62.7 | 73.4 | **75.2** |
| Task 2, Politics category (613) | 53.7 | **75.4** | | | 61.3 | 73.7 | |
| Task 1, all 745 votes | 57.6 | 57.6 | | | 65.6 | **66.4** | |
| Task 1, 511 votes with similarity | 58.3 | 58.3 | 54.2 | 58.9 | 63.4 | 63.0 | 62.2 |
| Task 1, Atheist vs Christian only (384) | 58.3 | 58.3 | | | 61.7 | **65.9** | |

`baselines.py` also gives the AUROC of the out-of-fold decision scores pooled over the five folds. For match +
linguistic: Task 2 (all 1,480 votes) 0.782, Task 1 (all 745 votes) 0.716 (means over folds: 0.785 and 0.724).
These folds (`GroupKFold`) are not the random assignment of debates to folds of `cv_frozen.py`, so the baselines
and the frozen-encoder heads are on the same kind of protocol, not paired.

Macro-F1 of the same baselines (mean over folds, like the accuracy; rerun of 2026-12-03, whose accuracies equal the
table above in every cell):

| | Majority | Ideology match | Similarity | Match + similarity | Linguistic | Match + linguistic | Match + similarity + linguistic |
|---|---|---|---|---|---|---|---|
| Task 2, all 1,480 votes | 0.353 | 0.698 | | | 0.610 | 0.724 | |
| Task 2, 1,300 votes with similarity | 0.351 | 0.719 | 0.709 | 0.726 | 0.615 | 0.731 | **0.749** |
| Task 2, Politics category (613) | 0.348 | **0.749** | | | 0.585 | 0.730 | |
| Task 1, all 745 votes | 0.365 | 0.365 | | | 0.620 | **0.644** | |
| Task 1, 511 votes with similarity | 0.368 | 0.368 | 0.407 | 0.528 | 0.587 | 0.588 | 0.584 |
| Task 1, Atheist vs Christian only (384) | 0.368 | 0.368 | | | 0.573 | **0.630** | |

Length alone (the token count of each side), accuracy / macro-F1: Task 2 62.4 / 0.603 on all votes, the same
accuracy as all the linguistic features (62.4 / 0.610); Task 1 63.5 / 0.577. Most of what the linguistic
features know on Task 2 is the length of the two sides.

The paper (its own selection of debates, 5-fold CV): Task 2 Politics 50.9 majority, 80.4 matching
political ideology, 80.0 opinion similarity, 59.6 linguistic, 81.8 combined; all categories 51.8, 74.0
(similarity), 56.9 (length), 75.2 best. Task 1 Religion 56.1, 65.4 (matching religion), 66.4 best; all
categories 57.3, 63.0, 61.0 (length), 65.7 best.

## Notes

- **The voter's information should not sit in the text.** In the text, the ideology of 3 people is
  next to 4,096 tokens of debate and the model learns nothing (48%). With only 64 tokens the model sees the
  line and starts to learn (58%, AUROC 0.67); a logistic regression on the same facts gets 70%. Joined
  in front of the classifier, the same information gives 74 to 79%.
- **Comparing the two sides helps.** F is 2.6 points above D in accuracy (not significant) and 0.088 in
  AUROC (p = 0.029) and 7.2 points above E. D and E give the text one summary of the whole debate.
- **A frozen encoder does as well as the fine-tuned one for F** (+0.7 points, p = 0.90), at a fraction of
  the cost. With 1,187 training votes this is what one would expect of a 149-million-parameter model.
  For D, freezing lowers accuracy (69.2 against 74.1) and raises AUROC (0.805 against 0.784).
- **On the held-out split the gain of the text is within the noise, in cross-validation it is not.** F over A
  is +5.9 points with an interval of −2.6 to +15.3 on 152 test votes; `P − U` in cross-validation is +3.4
  points (0.8 to 6.1) on 1,480 votes. The two do not contradict each other: the same size of gain, a
  much narrower interval. The linguistic features of the baselines add 0 to 3 points to the ideology match
  (and lower it in the Politics category).
- **Task 1 is inconclusive.** 59 test votes from 56 debates (intervals of about ±12 points), and the models
  do not agree across seeds: the accuracy of `user` runs from 49% to 70%. Scores averaged over the five seeds
  are below the mean of the seeds for A (49.2% against 60.3%) because some seeds answer mostly one side
  and the others the other; for F they are above (67.8% against 58.3%). Ideology match is no better than
  the majority side in cross-validation (57.6%, the paper has 62.8%); the label follows the voter's
  religion in 58.9% of the votes. Linguistic features add 8 points to the majority side.
- **The language-only ceiling is high on both tasks** (83% and 96% of votes agree with the majority label
  of their own debate): the text is the same for all voters of a debate, so it cannot separate them.
  This is the paper's observation, and the reason a language-only model sits near chance here.
- **The selection of rows differs from the paper's, and so does the protocol.** The paper's Task 1 takes
  debaters from different religions (its example is Atheist against Christian) and voters who changed stance;
  we allow any two different religions after merging "Christian - X" into "Christian" and count
  "none → side" as a change. The Atheist-against-Christian subset is in the baselines table. Cross-validation
  (baselines) and one held-out split (ModernBERT) are not paired; the paper's number of votes is not stated.
  Do not put our numbers next to the paper's as a reproduction.
- **Voter and debater profiles are as crawled, not as of the debate**; a voter who later changed their
  ideology or their big-issue answers is described with the later values.
- **Sample sizes:** 59 and 152 test votes; `compare_fusion.py` draws whole debates, so the intervals count
  the votes of one debate once. Selecting the epoch by validation AUROC uses a validation split of 88 and
  141 votes.
- **Not done:** the paper's lexicon-based linguistic features; the fine-tuned models were not cross-validated (only the frozen-encoder heads are); no models were pushed to the Hub (`train_fusion.py` does not save the model;
  the `train_delta.py` runs were not run with `--push`); a version of Task 2 restricted to the Politics
  category for the fine-tuned models.
- **Checked:** the per-row predictions of every fusion run give the accuracy that the run reported; each
  model's rows and their order are the same across seeds (`compare_fusion.py` stops otherwise); the label
  counts of the configs are in the dry run of `build_dataset.py`.
