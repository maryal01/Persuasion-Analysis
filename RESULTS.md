# Results

Test-set results for each trained model. Each row is one training run; add new rows as runs finish.

## T1: CMV persuasion (`cmv`)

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
- All five means lie within 67.4-68.1%, inside one seed's spread (std up to 1.2 points): no configuration is separated from the baseline.
- Seeds 43/44: local run folders `outputs/<run>-seed43|44` (no `--push`), written by `jobs/run_t1_seeds_local.sh` on 1 GPU each (RTX 6000 Ada, batch 1 x 32 accumulation; seed 42 used 4 x 8 on an A100/A40). No Slurm job ids (local runs, 3 December 2026).
- Full table with validation accuracy/AUROC per seed: `/data/datasets/tezcanb/nlp_outputs/t1_vote_seeds/table.md` (`scripts/t1_seed_report.py`).

## Report tables: filled cells (T1 timing AUROC, T2 F1, T5 date rows)

Details and commands: `analysis/2026-12-03_fill-report-tables/`. Test metrics.

| Table | Cell | Value | Source |
|---|---|---|---|
| T1 | LR on reply timing, AUROC | 0.650 (pairwise 65.55%) | new run, deterministic (CPU) |
| T2 decided voters | LR (initial stance + year), F1 of switched | 0.154 (AUROC 0.643) | rerun of `listener_baseline.py` with F1 |
| T2 decided voters | LR (profile), F1 | 0.175 (AUROC 0.677; table: 0.678) | same |
| T2 earlier voting history | LR (earlier years only), F1 | 0.164 (AUROC 0.674) | same |
| T2 earlier voting history | MB (text + earlier voting history), F1 | 0.244 (AUROC 0.767, seed 42, one run) | eval-only of `nlp-project-modernbert-ddo_switch-record-earlier` |
| T5a | LR post + Receptiviti + date (770 posts) | 0.731 | `analysis/2026-12-02_t5_date_rows/` |
| T5a | MB post + LIWC + Receptiviti + date (770 posts) | 0.722 ± 0.004 (3 seeds) | same |
| T5a | MB post + history text + date (2,588 posts) | 0.673 ± 0.001 (3 seeds) | same |

- F1 is the F1 of the switched class at the model's own decision (ModernBERT: argmax; LR: class-weighted, score above 0); no threshold was tuned. Job ids: none (local runs on porsche).
- The timing LR's AUROC (0.650) is above the text models' (0.648) in the T1 table; it is a pooled row-wise AUROC on a strong cue, not a text result.
- The T5 cells were not rerun here; their models and logs are on ferrari.

## T2: DDO voter switching (`ddo_switch`, `ddo_undecided`)

Not trained yet.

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

