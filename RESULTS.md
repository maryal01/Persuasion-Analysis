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

## CMV thread outcome (`cmv_thread`)

Given a post and its whole discussion up to the OP's first award attempt, predict whether the OP
awards a delta. Test set: 3,704 threads (34.8% delta), split by post like `cmv`, so 576 of the 578
T1 test posts are in it.

- Delta threads are shorter because they stop at the award, and the delta rate rose from 2013 to
  2017. A model has to beat these numbers to show that it reads the arguments.
- Do not compare with T1's AUROC (0.629): T1 ranks single replies to posts that all received a
  delta, this ranks whole threads. 565 of the 576 shared test posts are delta threads.

## T2: DDO voter switching (`ddo_switch`, `ddo_undecided`)

Not trained yet.
