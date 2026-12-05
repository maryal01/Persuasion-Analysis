# Results

Test-set results for each trained model. Each row is one training run; add new rows as runs finish.

## The report's main tables

The tables below are copied from the report (`reportv2.tex`), so that the numbers printed there are in one place. Each is produced by the runs in the sections that follow; the list under a table says where.

### T1: reply ranking

| Model | Pairwise Acc. (%) | AUROC |
|---|---|---|
| Random | 50.0 | .500 |
| LR (length features) | 52.9 | .523 |
| LR (reply timing) | 65.5 | **.650** |
| MB (text) | 67.3 | .648 |
| MB (text + profile) | 67.0 | .648 |

**Pairwise Training**

| Model | Pairwise Acc. (%) | AUROC |
|---|---|---|
| MB (pairwise) | 67.5 | .588 |
| Vote pretraining | 67.1 | .606 |
| Length-matched pretraining | 67.8 | .594 |
| MB (+ OP replies) | 67.7 | .604 |
| Two-stage pretraining + OP | **68.1** | .607 |

*T1 results on 1,074 test pairs. ModernBERT (MB) results are averaged over three seeds.*

Sources:
- **Random:** chance (50%).
- **LR (length features):** `scripts/t1_t2/length_baseline.py` fitted on CMV and tested on CMV: 52.9% pairwise, AUROC 0.523 (the 0.516 in the RQ2 section below is the same model fitted on DDO).
- **LR (reply timing):** `scripts/t1_t2/timing_baseline.py`, section "Report tables: filled cells".
- **MB (text), MB (text + profile):** the "CMV only" rows of the RQ2 section below (text only, and with the inferred profile).
- **Pairwise training block:** section "T1: vote pretraining, three seeds" below (mean over seeds 42, 43, 44).

### T2: stance change

**Decided Voters**

| Model | AUROC | F1 |
|---|---|---|
| LR (initial stance + year) | 0.643 | 0.154 |
| LR (profile) | 0.677 | 0.175 |
| MB (text) | 0.708 | 0.200 |
| MB (text + profile) | 0.744 | 0.241 |
| MB (text + filled profile) | **0.764** | **0.253** |

**Earlier Voting History**

| Model | AUROC | F1 |
|---|---|---|
| LR (voting history) | 0.674 | 0.164 |
| MB (text + voting history) | **0.766** | **0.256** |

**Initially Tied Voters**

| Model | Macro-F1 |  |
|---|---|---|
| Majority (Tie) | 0.319 |  |
| LR (year) | **0.382** |  |
| LR (profile) | 0.342 |  |
| MB (text) | 0.374 |  |
| MB (text + profile) | 0.380 |  |

*T2 results on 5,845 decided (368 switches) and 7,091 initially tied votes. F1 is for the switched class. ModernBERT results average three seeds.*

Sources:
- **Decided voters:** `ddo_switch`; MB rows in the T2 section below and `analysis/2026-11-20_t2-audience-filled/`; LR rows in `analysis/2026-11-16_t2-listener-baseline/`, with the F1 of the switched class from section "Report tables: filled cells".
- **Earlier voting history:** LR from the same listener baseline (earlier years only); MB with three seeds from section "Report tables: filled cells".
- **Initially tied voters:** `ddo_undecided`; the majority, year and profile logistic regressions in `analysis/2026-11-16_t2-listener-baseline/`, the ModernBERT rows in `analysis/2026-11-19_t2-undecided-audience/` and the T2 section below.

### T4: vote prediction

| Model | Politics Acc. | Politics AUROC | Religion Acc. | Religion AUROC |
|---|---|---|---|---|
| Majority | 54.5 | 0.500 | 57.6 | 0.500 |
| MLP (user) | 69.4 | 0.756 | 59.1 | 0.613 |
| MB (text) | 64.5 | 0.684 | 60.1 | 0.631 |
| MB (text + user) | **72.8** | **0.783** | 61.6 | 0.662 |
| LR (match + linguistic) | **72.8** | 0.782 | **66.4** | **0.716** |

*T4 results from five-fold debate-disjoint cross-validation. LR adapts Durmus and Cardie (2018) using different fold assignments. Accuracy is in %.*

Sources:
- Section "T4: DDO vote prediction" below and `analysis/2026-11-30_t4-vote-prediction/`.

### T5: malleability

**Before Discussion (T5a)**

| Model | Author features | Historical text | Historical counts |
|---|---|---|---|
| LR (date) | .589 | .642 | .645 |
| LR (post) | .564 | .593 | .617 |
| LR (audience) | .726 | .553 | .686 |
| MB (post) | .593 | .633 | .642 |
| MB (post + audience) | .706 | .657 | .705 |
| LR (post + aud. + date) | **.731** | .665 | .712 |
| MB (post + aud. + date) | .722 | **.673** | **.718** |

**Discussion-Conditioned (T5b)**

| Model | AUROC |
|---|---|
| LR (date + thread structure) | .665 |
| MB (post + discussion) | .715 |
| MB (post + discussion + history) | .717 |
| MB (vote-pretrained) | .691 |
| Six-model ensemble + date | **.737** |

*T5 test AUROC. T5a uses three test sets (770, 2,588, and 923 posts); T5b uses the same 2,588 historical-text posts with current discussions.*

Sources:
- Sections "T5" below, including "T5: the posting date added to the audience rows" (the "post + aud. + date" rows); the historical-text column: `analysis/2026-11-23_t5_thread_history/` (ModernBERT post .633, post + history .657) and `analysis/2026-12-02_t5_date_rows/`; the counts column: `analysis/2026-11-30_t5_delta_count/`; T5b: `analysis/2026-12-01_t5b-thread-runs/` (the vote-pretrained row is `cmv_thread_matched-from-cmv_vote_pairs_all-pairwise`, seed 42).

### Cross-platform transfer

| Training data | DDO (AUROC) Text only | DDO (AUROC) +Prof. | CMV (Acc.) Text only | CMV (Acc.) +Prof. |
|---|---|---|---|---|
| LR (length) | 0.532 | -- | 52.9 | -- |
| DDO only | **0.703** | 0.729 | 58.2 | 57.6 |
| CMV only | 0.586 | 0.589 | **67.3** | **67.0** |
| CMV → DDO | 0.700 | **0.736** | 60.5 | 59.9 |
| Joint training | 0.700 | 0.735 | 67.2 | 66.4 |

*Cross-platform transfer with inferred profiles (+Prof.). ModernBERT results average three seeds. CMV accuracy is in %. Length baselines train on the opposite platform.*

Sources:
- Section "RQ2: transfer between CMV and DDO" below (the length row fits on the opposite platform).

## T1: CMV persuasion (`cmv`)

The first run below (66.1%, 1,019 pairs, split of branch `t1-t2`) is the earliest T1 run. The current T1 results (1,074 test pairs, `cmv` of Hub branch `main`, three seeds) are in the section "T1: vote pretraining, three seeds" below.

Test set: 1,019 delta/no-delta pairs (2,038 replies) from posts that never appear in training
(dataset branch `t1-t2`). The main metric is **pairwise accuracy**: how often the model scores the
delta reply above its no-delta partner. Chance is 50%.

| Model | Pairwise acc. | AUROC | Accuracy | F1 (delta) | Macro-F1 |
|---|---|---|---|---|---|
| Coin flip | 50.0% | 0.500 | – | – | – |
| More comments wins | 53.7% | – | – | – | – |
| More links wins | 54.3% | – | – | – | – |
| Longer reply wins | 55.3% | – | – | – | – |
| **ModernBERT-base, text only** | **66.1%** | **0.629** | 55.9% | 0.645 | 0.532 |

- Model: [`nlp-final-project11/nlp-project-modernbert-cmv`](https://huggingface.co/nlp-final-project11/nlp-project-modernbert-cmv)
  (private). Trained on Gilbreth (one A100, ~1h45m, Slurm job 12026112), 3 epochs, max 4,096 tokens.
- With 1,019 pairs, pairwise accuracy has a rough 95% interval of ±3 points (about 63–69%).
- Single-reply accuracy is low because the model labels 74% of replies "delta" (precision 0.54,
  recall 0.80). Its ranking is better than its yes/no cutoff, which is why the pairwise score is higher.
- No delta markers ("Δ", "!delta") leak into the replies: they appear in under 0.5% of replies on either side.

**Caveats**
- One run, one random seed. Final numbers should average a few seeds.
- This run picked its checkpoint by validation F1 (step 1000, validation AUROC 0.630). Later
  checkpoints had higher validation AUROC (0.644). The code now selects by AUROC.
- Text only. Audience features (RQ2) haven't been added yet.

**Prior work.** Al-Khatib et al. (ACL 2020), who built Webis-CMV-20, report per-comment accuracy
rather than pairwise: word count 51.9%, Tan et al.'s best text features 57.8%, their model with
debater traits 61.1%. Their metric differs from ours, so don't compare the numbers directly.
Tan et al. (2016)'s 65.1% is on a different corpus.

**Link sensitivity** (same model, no retraining): replacing or deleting the URLs in the 399 test
replies that contain one lowers a reply's score (−0.12 / −0.16) but barely moves overall pairwise
accuracy (−0.7 [−1.8, +0.5] / −1.1 [−2.3, +0.2] points); URL and length effects aren't separated.
Details: `analysis/2026-11-09_cmv-link-bias/README.md`.

## T1: vote pretraining, three seeds (`cmv`, `cmv_discussion`; branch `vote-pretraining`)

Five configurations of `analysis/2026-12-01_vote-pretraining`, seeds 42, 43, 44, ModernBERT-base, `--pairwise` (Bradley-Terry),
8,192 tokens, bf16, 32 pairs per step, learning rate 2e-5, 3 epochs, best validation pairwise accuracy. Test: 1,074 T1 pairs.
Mean ± sample standard deviation (ddof=1) over the three seeds. Percent.

| Configuration | Test acc. s42 / s43 / s44 | mean ± std | Test AUROC s42 / s43 / s44 | mean ± std |
|---|---|---|---|---|
| ModernBERT pairwise baseline | 67.3† / 68.8 / 66.4 | 67.5 ± 1.2 | 58.4 / 60.1 / 58.0 | 58.8 ± 1.1 |
| Vote pretraining + T1 | 66.9† / 67.0 / 67.2 | 67.1 ± 0.1 | 60.0 / 61.0 / 60.9 | 60.6 ± 0.6 |
| Length-matched vote pretraining + T1 | 68.0 / 68.0 / 67.5 | 67.8 ± 0.3 | 59.6 / 59.3 / 59.4 | 59.4 ± 0.2 |
| ModernBERT + OP replies | 68.2 / 67.8 / 67.0 | 67.7 ± 0.6 | 60.1 / 59.7 / 61.3 | 60.4 ± 0.8 |
| Two-stage discussion (top) + T1 with OP replies | 68.6 / 68.1 / 67.5 | 68.1 ± 0.6 | 60.6 / 61.0 / 60.6 | 60.7 ± 0.3 |

- † Seed 42 of the first two rows is a **rerun on 3 December 2026** (checkpoints of the original runs were not pushed and are not available; original job-log accuracies 67.6 and 67.9, not in the statistics). The reruns are not bit-identical to the originals (-0.3 and -1.0 points), a measure of run-to-run noise beyond the seed. With the log accuracies instead, the accuracy means would be 67.6 ± 1.2 and 67.4 ± 0.5, but with AUROC from a different run. AUROC is the one `train_delta.py` computes for every model (row-wise or pairwise): rank AUROC of score = logit1 - logit0 over the 2,148 test rows; checked against sklearn `roc_auc_score` on the saved scores (max difference 1e-16, 12 local runs).
- All five means lie within 67.1-68.1%, inside one seed's spread (std up to 1.2 points): no configuration is separated from the baseline.
- Seeds 43/44: local run folders `outputs/<run>-seed43|44` (no `--push`), made at commit `3aa6fb8` with `jobs/run_t1_seeds_local.sh` on 1 GPU each (RTX 6000 Ada, batch 1 x 32 accumulation; seed 42 of the three Hub configurations: 4 x 8 on an A100). The commands for current `main` are in `README.md`, "Reproducing the report's tables".
- Full table with validation accuracy and AUROC per seed, and the metrics of every run: `analysis/2026-12-01_vote-pretraining/seed_results/` (`table.md`, `summary.json`, `metrics/`; `scripts/t1_seed_report.py`).

### Vote model and length baseline of the T1 appendix (added 4 December 2026)

- **First vote model without T1 training** (Hub branch `cmv_vote_pairs_all-pairwise`, evaluation only, fp32): 58.19% pairwise on T1, 22.22% on the pairs whose delta reply is the shorter one, AUROC 0.5303 (the analysis README gave 58.2 / 22.4 from the job log).
- **Longer reply wins** on the test split of `cmv_vote_pairs_all` (9,693 pairs): 69.19% (delta pairs 69.98%, vote pairs 68.00%), words counted as `train_delta.py` counts them.
- Details and commands: `analysis/2026-12-03_fill-report-tables/` and `analysis/2026-12-01_vote-pretraining/`.

## Report tables: filled cells (T1 timing AUROC, T2 F1, T5 date rows)

Details and commands: `analysis/2026-12-03_fill-report-tables/`. Test metrics.

| Table | Cell | Value | Source |
|---|---|---|---|
| T1 | LR on reply timing, AUROC | 0.650 (pairwise 65.55%) | new run, deterministic (CPU) |
| T2 decided voters | LR (initial stance + year), F1 of switched | 0.154 (AUROC 0.643) | rerun of `listener_baseline.py` with F1 |
| T2 decided voters | LR (profile), F1 | 0.175 (AUROC 0.677) | same |
| T2 earlier voting history | LR (earlier years only), F1 | 0.164 (AUROC 0.674) | same |
| T2 earlier voting history | MB (text + earlier voting history), 3 seeds | AUROC 0.766 ± 0.015 (0.766, 0.751, 0.781), F1 0.256 ± 0.024 (0.234, 0.252, 0.281) | retrained seeds 42, 43, 44, all 2 GPU DDP (4 x 2 x 4 rows), bf16, no gradient checkpointing; seed 42 on ferrari, 43/44 on porsche |
| T5a | LR post + Receptiviti + date (770 posts) | 0.731 | `analysis/2026-12-02_t5_date_rows/` |
| T5a | MB post + LIWC + Receptiviti + date (770 posts) | 0.722 ± 0.004 (3 seeds) | same |
| T5a | MB post + history text + date (2,588 posts) | 0.673 ± 0.001 (3 seeds) | same |

- F1 is the F1 of the switched class at the model's own decision (ModernBERT: argmax; LR: class-weighted, score above 0); no threshold was tuned. Job ids: none (local runs on porsche).
- The timing LR's AUROC (0.650) is above the text models' (0.648) in the T1 table; it is a pooled row-wise AUROC on a strong cue, not a text result.
- The T5 cells were not rerun here; their models and logs are on ferrari.

## T2: DDO voter switching (`ddo_switch`, `ddo_undecided`)

### `ddo_switch`: did a decided voter switch sides?

Test set: 5,845 votes from 2,504 debates that never appear in training (dataset branch `t1-t2`).
Each row is one audience member who held a side before the debate; 368 of them (6.3%) ended on the
other side. The main metric is **AUROC**: how often the model scores a voter who switched above one
who stayed. Chance is 0.500.

| Model | AUROC | F1 (switched) | Precision | Recall | Macro-F1 | Accuracy |
|---|---|---|---|---|---|---|
| Always "stayed" | 0.500 | 0.000 | – | 0.000 | 0.484 | 93.7% |
| Side before the debate (group switch rate) | 0.586 | – | – | – | – | – |
| Year of the debate (group switch rate) | 0.609 | – | – | – | – | – |
| Side before × year (group switch rate) | 0.640 | – | – | – | – | – |
| **ModernBERT-base, text only** | **0.719** | 0.217 | 0.138 | 0.511 | 0.540 | 76.8% |

- Model: [`nlp-final-project11/nlp-project-modernbert-ddo_switch`](https://huggingface.co/nlp-final-project11/nlp-project-modernbert-ddo_switch)
  (private). Seed 42, 3 epochs (4,545 steps), max 4,096 tokens, bf16 mixed precision (`--bf16`; the
  T1 run used fp32). Trained on Gilbreth (one A100) in two chained standby jobs, about 7h10m in total:
  Slurm job 12297805 hit the 4-hour limit at step 2,833, and job 12297806 resumed from checkpoint 2500
  and finished in 3h09m.
- Checkpoint: step 4000, the highest validation AUROC (0.705). Validation AUROC was 0.698 at step 2500
  and stayed between 0.695 and 0.705 after that.
- With 368 switchers, AUROC has a rough 95% interval of ±0.03 (about 0.69–0.75). Voters of the same
  debate share a transcript, so the true interval is wider.
- The three middle rows use no text. Each scores a vote with the training-set switch rate of its
  group. They are rates, not classifiers, so they have no F1, precision, recall or accuracy. The
  logistic-regression versions of these features, which the report uses, are in the report's T2 table at the top
  (side before × year 0.643, F1 0.154; profile 0.677, F1 0.175) and in `analysis/2026-11-16_t2-listener-baseline/`. Voters who started on Pro switched more often than those on Con (8.3% against 5.0%), and
  votes in 2007–2010 debates switched about 8–9% of the time, against 4–5% in 2011–2015.
- Accuracy is below "always stayed" because the loss weights the rare class up. The model flags 1,366
  of the 5,845 votes as switches. 188 of those are real (precision 13.8%, against a base rate of
  6.3%), out of 368 switchers (recall 51.1%).

**Caveats**
- One run, one random seed.
- Part of the score doesn't come from the arguments: side and year alone reach 0.640. The model is
  given the side, and it may also pick up the era from the transcript (not tested).
- Every voter with the same side in a debate gets the same input: the 5,845 test rows have 3,160
  distinct inputs. The model can tell debates apart, not voters. Audience features (RQ2, T3) are
  meant to add that.
- Inputs are cut at 4,096 tokens, while the proposal planned 8k. About a third of the debates are
  longer than the cut (34% by an earlier count, not re-measured for this run).
- The model card on the Hub is generated automatically. It reports the last validation step, not the
  test set, and its results table has shifted columns from step 3000 on (after the resume). Use the
  numbers here.

### `ddo_undecided`: which side does a tied voter end on?

Test set: 7,091 votes from 3,649 debates that never appear in training (dataset branch `t1-t2`,
commit `7b4add9`). Each row is one audience member recorded as tied before the debate; 6,508 of them
(91.8%) are still tied after it, 256 end on Pro and 327 on Con. Tied votes cast before about
September 2008 are left out (see "Old-form votes" below). The main metric is **macro-F1** over the
three classes.

| Model | Macro-F1 | Accuracy |
|---|---|---|
| Random guess | 0.212 | 33.3% |
| Always "tie" | 0.319 | 91.8% |
| Year of the debate | 0.377 | 77.9% |
| **ModernBERT-base, text only** | **0.360** | 64.4% |

- **The model does not beat a rule that uses only the year of the debate.** It is 0.04 above always
  answering "tie" and 0.02 below the year rule. The year rule uses no text and the same class
  weighting as the model: it predicts the class that is most over-represented in that year in the
  training set. The year matters because 22% of tied voters left the tie in 2009 debates, against 3%
  in 2015 ones.
- Model: [`nlp-final-project11/nlp-project-modernbert-ddo_undecided`](https://huggingface.co/nlp-final-project11/nlp-project-modernbert-ddo_undecided)
  (private). Seed 42, 3 epochs (5,454 steps), max 4,096 tokens, bf16 mixed precision (`--bf16`),
  class weights tie 0.36, pro 8.86, con 6.95. Trained on Gilbreth (one A100) in two chained standby
  jobs, about 7h00m in total: Slurm job 12342062 hit the 4-hour limit, and job 12342063 resumed from
  checkpoint 3000 and finished in 3h00m.
- Checkpoint: step 5454, the last one, which had the highest validation macro-F1 (0.345).
- The script reports only accuracy and macro-F1 for three-class configs, so there are no per-class
  numbers. The two reported numbers put the F1 for `tie` between 0.76 and 0.82, which leaves `pro`
  and `con` at about 0.13 to 0.16 each on average.
- Accuracy is far below "always tie" because the loss weights the rare classes up: at least 1,944
  voters who stayed tied (30%) are predicted to pick a side.

**Old-form votes.** Earlier builds of this config included tied votes cast before about September
2008. The corpus dates 49,910 votes as cast "10 years ago", and 98.9% of them have one fixed pattern:
tied before and after, one debater marked on "Made more convincing arguments", everything else tied.
Voters active in both periods use that pattern in 97% of their early votes and 5% of their later
ones. This fits an older voting form without the before/after questions, but the corpus readme
doesn't say so. Those votes were 49,455 of the 121,865 rows, and 26 of them left the tie.
`ddo_switch` has 446 votes from that period and keeps them, because those voters marked a side.

A first run on the earlier build (dataset commit `e236e8d`, model commit `8b027e5`, Slurm jobs
12309143 to 12309146) scored macro-F1 0.375 and accuracy 82.6% on 12,073 test votes, against 0.325
and 95.1% for always "tie". Its test set is different, so the two runs can't be compared directly.

**Caveats**
- One run, one random seed. The comparisons rest on the 583 test voters who left the tie.
- Every tied voter in a debate gets the same input, so the model gives them all the same answer: the
  7,091 test rows have 3,649 distinct inputs, and in 347 debates the tied voters end differently.
- A later "tied before" can still be a skipped answer, and that can't be told apart from a real tie.
- Inputs are cut at 4,096 tokens, while the proposal planned 8k.

### Later T2 runs: voter profile, three seeds, controls

Runs after the two first ones above. The numbers are from the analysis READMEs named in each block,
which also have the run commands, the paired tests and what was checked. A model row with ± is the
mean over seeds 42, 43 and 44 and the standard deviation between them; its 95% interval is that of
the mean, from a bootstrap over debates. Rows marked **(extension)** use the voter's voting record,
which is not part of the audience description in the proposal.

**`ddo_switch`** (same 5,845 test votes, 368 switched):

| Model | Test AUROC | 95% interval | F1 (switched) |
|---|---|---|---|
| Side before × year, logistic regression, no text | 0.643 | 0.612–0.671 | |
| Profile only, logistic regression, no text | 0.678 | 0.650–0.706 | |
| ModernBERT, text only | 0.708 ± 0.011 | 0.679–0.736 | 0.200 |
| **ModernBERT, text + audience (self-reported profile)** | **0.744 ± 0.006** | 0.716–0.767 | 0.241 |
| ModernBERT, text + audience, filled profiles (T3 labels where the voter reported none) | 0.764 ± 0.017 | 0.736–0.788 | 0.253 |
| Voting record, logistic regression, no text **(extension)** | 0.790 | 0.765–0.813 | |
| Text only and voting record, combined after training **(extension)** | 0.833 ± 0.004 | 0.808–0.854 | |
| One ModernBERT reading text + voting record **(extension)** | 0.830 ± 0.012 | 0.809–0.850 | 0.341 |

- **The profile helps:** text + audience minus text only is +0.036 (95% interval +0.019 to +0.053,
  permutation test p = 0.0005). With the profiles swapped between voters the seed-42 model loses 0.055
  (`analysis/2026-11-19_t2-compare-models/`, `analysis/2026-11-17_t2-audience-input/`).
- **Inferred profiles help the voters who reported none:** filled minus self-reported profiles is
  +0.020 (+0.007 to +0.030, p = 0.0015). On the 21.7% of test votes whose voter reported no profile
  the AUROC goes from 0.654 to 0.728, in every seed; on the others the two models are level. Given
  inferred profiles in place of the reported ones, the seed-42 model loses 0.031
  (`analysis/2026-11-20_t2-audience-filled/`).
- **Baselines without text:** `analysis/2026-11-16_t2-listener-baseline/`. **Voting record:**
  `analysis/2026-11-19_t2-voter-record/`.
- **Later debates** (temporal split, train through 2015, one seed): text only 0.700, text + audience
  0.758 (`analysis/2026-11-19_t2-temporal-split/`).
- **8,192 tokens** (one seed): 0.752 against 0.744 at 4,096 (+0.008, p = 0.26;
  `analysis/2026-11-19_t2-token-lengths/`).

**`ddo_undecided`** (same 7,091 test votes), three seeds:

| Model | Test macro-F1 |
|---|---|
| Always "tie" | 0.319 |
| ModernBERT, text only | 0.374 |
| ModernBERT, text + audience (self-reported profile) | 0.380 |
| Year of the debate, logistic regression, no text | 0.382 |

- **No clear gain from the profile:** +0.006 (−0.002 to +0.014, p = 0.15), and neither model is above
  the year alone (`analysis/2026-11-19_t2-undecided-audience/`).
- **Prior work:** scored as Longpre et al. (2019) score, on the tied voters who chose a side, the
  text-only model picks the right side for 67.1% (majority side 56.1%). Their model is not retrained
  on our splits (`analysis/2026-11-20_t2-prior-work/`).

**Models.** On the Hub (private, `nlp-final-project11/nlp-project-modernbert-<run>`): `ddo_switch`,
`ddo_switch-audience-self` and `ddo_switch-record-all` with seeds 42, 43 and 44 (`-seed43`, `-seed44`),
`ddo_switch-audience-self-len8192`, `ddo_switch-audience-self-record-all`, `ddo_switch-record-earlier`
and `ddo_undecided`. The other runs (filled profiles, temporal split, the `ddo_undecided` seeds and
text + audience runs) ran without `--push`; their models are in `outputs/` on Gilbreth scratch, which
is purged after 60 days. Slurm job ids of these runs are in the job logs on Gilbreth and are not copied
here.

## T3: audience profiling (`ddo_users`)

One model predicts six self-reported stance labels of a DDO user from the text the user wrote
(debate arguments, comments, opinion arguments, poll votes). The split by user is that of `ddo_users`;
items from debates in T2's validation or test split are left out. The metric is **macro-F1** per label on the
test users who reported that label.

| Label | Test users | Random | TF-IDF, class-weighted | ModernBERT-base (three seeds) |
|---|---|---|---|---|
| economy | 1,164 | 0.333 | 0.418 | 0.413 ± 0.003 |
| social issues | 1,427 | 0.333 | 0.462 | 0.439 ± 0.009 |
| personal liberties | 1,271 | 0.333 | 0.450 | 0.416 ± 0.012 |
| foreign policy | 991 | 0.333 | 0.424 | 0.411 ± 0.008 |
| religion | 1,374 | 0.250 | 0.395 | 0.395 ± 0.007 |
| political ideology group | 1,122 | 0.200 | 0.345 | 0.297 ± 0.005 |
| mean of the six | | | **0.416** | 0.395 ± 0.004 |

- **ModernBERT is above random on every label and not above the class-weighted TF-IDF baseline**
  (`analysis/2026-11-16_t3-baselines/`, `analysis/2026-11-17_t3-modernbert/`). In a paired test on the
  same test users it is below TF-IDF on three labels (political ideology group −0.048, p = 0.001;
  personal liberties −0.033, p = 0.035; social issues −0.024, p = 0.037; not corrected for six tests)
  and not distinguishable from it on the other three.
- **Inferred profiles.** The seed-42 model wrote a profile for all 40,739 DDO users with text
  (config `ddo_profiles_inferred` on branch `t3` of the private dataset repo). On held-out users the
  predicted class equals the self-reported one in 31% to 49% of the cases, depending on the label
  (`analysis/2026-11-17_t3-inferred-profiles/`). Their use in T2 is in the block above.
- Model: `nlp-final-project11/nlp-project-modernbert-t3_profiles` (private, seed 42); seeds 43 and 44
  are on Gilbreth scratch only. 4,096 tokens per user, one learning rate (2e-5), not tuned.
- **CMV posters.** The same model wrote a profile for the author of 5,887 of the 5,981 CMV posts of
  the common format, from the post and the author's earlier CMV writing (config
  `cmv_profiles_inferred` on branch `t3`). These cannot be scored, because nobody reports the labels
  on CMV. They vary little: on three labels one class is predicted for 84% to 90% of the posts
  (`analysis/2026-11-28_rq2-profiles/`).

## T4: DDO vote prediction (`ddo_winner_politics`, `ddo_persuaded_religion`)

After Durmus and Cardie (2018): for a voter, which debater do they side with? Task 2 (`ddo_winner_politics`):
Conservative against Liberal debater, the voter is one of the two, label = the side given more total points
(1,480 votes; test 152 votes from 55 debates). Task 1 (`ddo_persuaded_religion`): debaters of different
religions, the voter changed stance, label = the side they ended on (745 votes; test 59 votes). Dataset
branch `t4`. Five seeds (42 to 46) per row; the full tables, baselines and paired tests are in
`analysis/2026-11-30_t4-vote-prediction/`.

**Does the debate text improve the prediction beyond what is known about the voter?** Frozen ModernBERT
embeddings of the Pro and Con turns, heads trained in 5-fold cross-validation grouped by debate on all votes
(Task 2: 1,480 votes; Task 1: 745); 95% intervals from a bootstrap over debates:

| Model | Task 2 accuracy | Task 2 AUROC | Task 1 accuracy | Task 1 AUROC |
|---|---|---|---|---|
| Majority side | 54.5 | 0.500 | 57.6 | 0.500 |
| User features only (MLP) | 69.4 | 0.756 | 59.1 | 0.613 |
| Text only | 64.5 | 0.684 | 60.1 | 0.631 |
| **Text and user features** | **72.8** | **0.783** | **61.6** | **0.662** |
| Text and user − user only | **+3.4** (0.8 to 6.1), p = 0.012 | +0.027 (0.000 to 0.055), p = 0.052 | +2.6 (−2.1 to 7.2), p = 0.30 | +0.049 (−0.001 to 0.100), p = 0.057 |

- The text adds a small, consistent amount: the sign of the gain is the same in three assignments of debates to
  folds. Part of it may not be personal: the text alone is 10 points above the majority side on Task 2 because it
  tells which side tends to win a debate.
- **Macro-F1** (the proposal's T4 metric; rerun of the main fold assignment, embeddings in fp32 on an Apple GPU, so
  the neural rows are within about 1 point of the table above): majority 0.353 / 0.365 (Task 2 / Task 1), user
  features only 0.696 / 0.584, text only 0.630 / 0.587, text and user features **0.726 / 0.618**. Text and user − user
  only: **+0.030** (0.004 to 0.057), p = 0.023 on Task 2; +0.034 (−0.013 to 0.083), p = 0.16 on Task 1. Baselines and
  details in `analysis/2026-11-30_t4-vote-prediction/`.

On one held-out split (test split of 152 and 59 votes), mean of five seeds (accuracy / AUROC):

| Model | Task 2 | Task 1 |
|---|---|---|
| Majority side | 50.0 / – | 55.9 / – |
| Ideology match, logistic regression (5-fold CV, not this split) | 69.9 / – | 57.6 / – |
| ModernBERT, text only | 48.3 / 0.462 | 48.5 / 0.490 |
| ModernBERT, ideology line written into the text | 47.6 / 0.462 | 50.2 / 0.497 |
| Voter information only (MLP) | 73.4 / 0.840 | 60.3 / 0.615 |
| Late fusion: ModernBERT on the debate + MLP on the voter | 74.1 / 0.784 | 47.8 / 0.525 |
| **Late fusion, Pro and Con encoded apart (shared weights)** | **78.9 / 0.860** | 58.3 / 0.611 |
| Same, encoder frozen | **79.9 / 0.858** | 46.1 / 0.482 |

- Writing the voter's information into the text gives chance; joining it in front of the classifier gives
  74 to 79% on Task 2. Encoding the two sides apart is the best variant (AUROC +0.088 over the single
  encoding, p = 0.029); freezing the encoder costs nothing there (+0.7 points, p = 0.90).
- The gain of the text over the voter's information alone is +5.9 points on Task 2, with a 95% interval
  of −2.6 to +15.3 (bootstrap over debates). Task 1 is inconclusive: 59 test votes and large differences
  between seeds.
- Rows are selected and split differently from the paper's, and the baselines are cross-validated while the
  models use one split: not a reproduction (`analysis/2026-11-30_t4-vote-prediction/` for the paper's numbers).
- Runs: `scripts/train_delta.py` for the text rows and `scripts/t4/train_fusion.py` for the rest, on lab GPU
  servers; the Task 2 runs of the `user`, `late_bert` and frozen variants on Gilbreth (Slurm jobs 12720894
  and 12721087). No model was pushed to the Hub.

## T5: Predicting Whether a CMV Author Awards a Delta

### Task and Dataset

We predict whether the original poster (OP) of a Reddit Change My View (CMV) post awards at least one delta (∆), indicating that a commenter changed their view.

We use **8,121 posts from 4,641 authors** in Webis-CMV-20 (2013–2017), selecting authors with available LIWC and Receptiviti features. The dataset is split by author to prevent the same OP from appearing in multiple splits.

| Split      | Posts | Delta rate |
| ---------- | ----: | ---------: |
| Train      | 6,626 |        63% |
| Validation |   725 |        67% |
| Test       |   770 |        67% |

**Labels:** Positive labels are based on DeltaBot-confirmed delta awards rather than the dataset's unreliable flair-based labels, which miss 2,192 confirmed positive posts.

**Preprocessing:** We remove moderator footnotes, post-hoc `Edit/Update` paragraphs, and delta symbols to reduce information leakage.

### Models

We evaluate logistic regression baselines using post text (TF-IDF), posting date, post length, LIWC (93 linguistic features), Receptiviti (118 psycholinguistic features), and their combinations. Hyperparameters (L1/L2 regularization and C) are selected using validation AUROC.

We also fine-tune **ModernBERT-base** in two configurations:

- **Post only:** ModernBERT encodes the current post, followed by mean pooling and classification.
- **Post + author features:** ModernBERT text embeddings are concatenated with a learned 64-dimensional representation of the 211 LIWC/Receptiviti features.

ModernBERT is trained for 3 epochs with an effective batch size of 32, learning rates of 2e-5 (encoder) and 1e-3 (new layers), and three random seeds. The best checkpoint is selected using validation AUROC.

### Results

All results are evaluated on the same 770-post test set. **AUROC is the primary metric** (0.5 = random ranking, 1.0 = perfect ranking). PR-AUC evaluates positive-class precision and recall, while balanced accuracy and macro-F1 account for class imbalance.

ModernBERT results are reported as **mean ± standard deviation across three seeds**. The logistic regression results come from a single fitted model per configuration.

| Model                                            |         AUROC |        PR-AUC | Balanced Acc. |      Macro-F1 |
| ------------------------------------------------ | ------------: | ------------: | ------------: | ------------: |
| Always predict delta                             |         0.500 |         0.668 |         0.500 |         0.400 |
| Posting date only                                |         0.589 |         0.731 |         0.553 |         0.540 |
| Post length only                                 |         0.500 |         0.668 |         0.500 |         0.400 |
| Logistic Regression: post text (TF-IDF)          |         0.564 |         0.720 |         0.541 |         0.537 |
| Logistic Regression: LIWC                        |         0.705 |         0.829 |         0.660 |         0.605 |
| Logistic Regression: Receptiviti                 |     **0.726** |     **0.841** |     **0.677** |     **0.647** |
| Logistic Regression: LIWC + Receptiviti          |         0.718 |         0.835 |         0.667 |         0.611 |
| Logistic Regression: TF-IDF + LIWC + Receptiviti |         0.718 |         0.835 |         0.667 |         0.611 |
| ModernBERT: post only                            | 0.593 ± 0.010 | 0.737 ± 0.007 | 0.565 ± 0.018 | 0.519 ± 0.046 |
| ModernBERT: post + LIWC + Receptiviti            | 0.706 ± 0.002 | 0.834 ± 0.004 | 0.650 ± 0.010 | 0.626 ± 0.009 |

The test-set positive rate is 66.8%, giving a no-skill PR-AUC of 0.668. Logistic regression AUROC confidence intervals were estimated using author-level bootstrap resampling and are provided in the [detailed T5 report](docs/T5_report.md).

### Key Findings

1. **Author features outperform post text.** LIWC and Receptiviti achieve 0.705–0.726 AUROC, compared with 0.564 for TF-IDF and 0.593 for text-only ModernBERT.

2. **ModernBERT provides limited improvement.** It slightly improves text-only prediction but does not outperform logistic regression when author features are available (0.706 vs. 0.718–0.726 AUROC).

3. **Adding post text does not improve the combined logistic regression baseline.** The validation-selected L1 model assigns zero weight to all TF-IDF features, retaining only 20 of the 211 author features. This suggests that the text provides limited additional information under the tested linear configuration.

4. **Posting date has some predictive signal** (0.589 AUROC), while post length offers no useful improvement.

5. **Small performance differences remain uncertain.** The test set contains 770 posts, and individual AUROC confidence intervals have an approximate half-width of 0.045.

### Limitations

- **Potential temporal leakage:** LIWC/Receptiviti features may incorporate writing produced after the target post, potentially inflating author-feature performance.
- **Limited test size:** Small AUROC differences should not be overinterpreted.
- **Limited tuning:** ModernBERT was evaluated with one main training configuration, apart from a comparison of new-layer learning rates.
- **Feature scaling:** Differences in feature scales and regularization may affect the contribution of TF-IDF features to the combined logistic regression model.

**Conclusion:** Author-level linguistic and psycholinguistic features are stronger predictors of delta-awarding behavior than current post text in our experiments. ModernBERT does not provide a clear advantage over simpler models when these features are available.

For complete confidence intervals, preprocessing details, architecture, training configurations, and analysis, see the [detailed T5 report](docs/T5_report.md).

### T5 with the deltas the OP awarded before the post (`cmv_thread_own_history_curated`)

Config of the OP's history (Manish, Hub `main`, commit 511ad194): 8,446 / 999 / 923 posts of OPs with earlier posts, delta rate about 0.50. Each row has a line with the OP's earlier posts and the deltas the OP awarded before the post (N, K, J). We recomputed K from Webis-CMV-20: it never counts an award made after the post (35 of 1,922 validation and test rows are lower than the recomputation). Test AUROC; ModernBERT is the mean over seeds 0, 1, 2; the full tables, intervals and paired tests are in `analysis/2026-11-30_t5_delta_count/`. These numbers are on another test set than the 770-post table above, so they are not comparable with it.

| Model | Test AUROC |
|---|---|
| Logistic regression: date | 0.645 |
| Logistic regression: post text (TF-IDF) | 0.617 |
| Logistic regression: count (N, K, J) | 0.686 |
| Logistic regression: date + count | 0.705 |
| Logistic regression: post + date + count | 0.712 |
| ModernBERT: post | 0.642 ± 0.006 |
| ModernBERT: post + counts line | **0.704 ± 0.008** |
| ModernBERT: post + counts as separate numbers | **0.705 ± 0.003** |
| ModernBERT: post + counts and date as separate numbers (the date is a control: it describes the year, not the OP) | 0.718 ± 0.005 |
| ModernBERT: post + counts line + titles + earlier exchanges | 0.692 ± 0.009 |
| ModernBERT: post + counts line + earlier posts and replies (`cmv_thread_own_history`) | 0.678 ± 0.010 |
| ModernBERT: post + counts line + earlier post titles with "Delta awarded: Yes/No" | 0.700 ± 0.005 |
| ModernBERT: and the arguments with "delta received: 1/0" | 0.688 ± 0.005 |

- **The count of earlier awards is the strongest clean signal found for T5:** +0.06 AUROC over the post text, paired p = 0.002 (ModernBERT) and 0.0005 (logistic regression, over the date). The delta rate of the test posts is 35% for OPs with no earlier award and 73% for OPs with three or more.
- **A structured history does not help either:** each earlier post with its delta label 0.700 (−0.003 against the count, p = 0.72), with the arguments that did and did not receive a delta 0.688 (−0.016, p = 0.14).
- **The history text adds nothing to the count:** exchanges and titles −0.011 (p = 0.35), earlier posts and replies −0.026 (p = 0.032). Giving the count as a sentence or as separate numbers makes no difference (+0.001).
- Seeds: three; 923 test posts (interval half-width about 0.04); p values are not corrected for the number of comparisons (eleven in the table).
- Models and scores: `outputs/` on ferrari, not on the Hub.

### T5: the posting date added to the audience rows

The date is a control (it describes the year, not the OP); these runs fill the "post + audience + date" rows of the paper table. Test AUROC; details in `analysis/2026-12-02_t5_date_rows/`.

| Test set | Model | AUROC |
|---|---|---|
| Author features (770 posts) | LR: post + Receptiviti + date | 0.731 |
| Author features (770 posts) | ModernBERT: post + LIWC + Receptiviti + date (3 seeds) | 0.722 ± 0.004 |
| History as text (2,588 posts) | ModernBERT: post + history + date (3 seeds) | 0.673 ± 0.001 |

### T5 with the discussion (`cmv_thread_matched`, `cmv_thread_history`)

T5b: the post and the discussion up to the OP's first award attempt. Test set: 2,588 threads of 1,816 OPs (49.2% delta), split by OP; each delta thread's turn count goes to one no-delta thread, which is cut to it. ModernBERT-base, seeds 43 to 45. Test AUROC; intervals are 95%, from 2,000 bootstrap resamples of test OPs. All runs, the subgroups and the first build, whose thread length leaked the label, are in `analysis/2026-12-01_t5b-thread-runs/`.

| Input | Test AUROC |
|---|---|
| Posting date + thread shape, no text (logistic regression) | 0.665 [0.643, 0.689] |
| ModernBERT: post + discussion (`cmv_thread_matched`, mean of 3 seeds) | 0.715 (sd 0.011) |
| ModernBERT: OP's earlier CMV texts + post + discussion (`cmv_thread_history`, mean of 3 seeds) | 0.717 (sd 0.004) |
| Ensemble of the six runs | 0.733 [0.713, 0.754] |
| Ensemble of the six runs + posting date | 0.737 [0.715, 0.757] |

- Do not compare with the T5 tables above: the test sets differ, and here the model reads the discussion.
- Part of the signal is how threads end: where the OP never replied (442 of the 2,588 threads), date and shape alone reach 0.811; where the OP replied at least once, the post + discussion ensemble reaches 0.692 against 0.621 without text.

## RQ2: transfer between CMV and DDO (`ddo_common`, `cmv_common`, `joint_common`)

Both tasks in one format: the claim, the listener's position before, and the arguments for the other
side, labelled persuaded or not (branch `rq2` of the private dataset repo). Three seeds per run; the
full tables and paired tests are in `analysis/2026-11-20_rq2-transfer/` (text only) and
`analysis/2026-11-28_rq2-profiles/` (with the listener's inferred profile).

Text only:

| Trained on | DDO test AUROC (5,845 votes) | CMV test AUROC (1,074 pairs) | CMV pairwise accuracy |
|---|---|---|---|
| DDO only | 0.703 ± 0.006 | 0.556 ± 0.000 | 58.2% |
| CMV only | 0.586 ± 0.006 | 0.648 ± 0.003 | 67.3% |
| CMV first, then DDO | 0.700 ± 0.009 | 0.574 ± 0.008 | 60.5% |
| CMV and DDO together | 0.700 ± 0.004 | 0.648 ± 0.003 | 67.2% |
| Length only, fitted on the other platform | 0.532 | 0.516 | 52.9% |

- **Persuasion signals transfer in both directions, weakly:** the model trained on the other
  platform is above the length-only baseline (+0.054, p = 0.017 on DDO; +0.040, p = 0.0005 on CMV)
  and about 0.1 below the model trained on the platform itself.
- **CMV data does not help on DDO:** −0.003 for CMV first, then DDO (p = 0.43) and −0.003 for
  training on both (p = 0.47).
- The CMV split is that of `cmv` on Hub branch `main` (1,074 test pairs), not the split of the T1 run
  above (1,019 pairs on `t1-t2`), so 67.3% here and 66.1% there are not a paired comparison.

With the listener's profile as the T3 model inferred it (`--audience inferred`: a DDO voter's from
`ddo_profiles_inferred`, a CMV poster's from `cmv_profiles_inferred`):

| Trained on | DDO test AUROC | Change against text only | CMV test AUROC | Change against text only | CMV pairwise accuracy |
|---|---|---|---|---|---|
| DDO only | 0.729 ± 0.012 | +0.026 (p = 0.0005) | 0.551 ± 0.007 | −0.005 (p = 0.19) | 57.6% |
| CMV only | 0.589 ± 0.008 | +0.003 (p = 0.54) | 0.648 ± 0.005 | −0.000 (p = 0.94) | 67.0% |
| CMV first, then DDO | 0.736 ± 0.014 | +0.036 (p = 0.0005) | 0.577 ± 0.007 | +0.002 (p = 0.57) | 59.9% |
| CMV and DDO together | 0.735 ± 0.007 | +0.035 (p = 0.0005) | 0.641 ± 0.008 | −0.008 (p = 0.013) | 66.4% |

- **The profile adds to the text on DDO and changes nothing on CMV.** The two replies of a CMV pair
  answer the same post and get the same profile line, so a profile can help there only through which
  arguments work on which listener.
- **The profile does not transfer,** and CMV data still does not clearly help on DDO: with profiles,
  CMV first, then DDO is +0.007 above DDO only (p = 0.093) and training on both +0.005 (p = 0.27).
- 61.4% of the DDO test votes use labels predicted for a user the T3 model was trained on, so on DDO
  the inferred profile is close to the reported one for most votes.
- The models of both sets of runs are in `outputs/` on Gilbreth scratch only (runs without `--push`).
