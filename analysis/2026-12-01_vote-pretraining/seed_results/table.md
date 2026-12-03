| configuration | metric | seed 42 | seed 43 | seed 44 | mean ± std |
|---|---|---|---|---|---|
| ModernBERT pairwise baseline | test acc. | 67.6 | 68.8 | 66.4 | 67.6 ± 1.2 (n=3) |
|  | test AUROC | - | 60.1 | 58.0 | 59.0 ± 1.5 (n=2) |
|  | validation acc. | - | 67.0 | 65.9 | 66.5 ± 0.8 (n=2) |
|  | validation AUROC | - | 58.3 | 57.7 | 58.0 ± 0.4 (n=2) |
| Vote pretraining + T1 | test acc. | 67.9 | 67.0 | 67.2 | 67.4 ± 0.5 (n=3) |
|  | test AUROC | - | 61.0 | 60.9 | 61.0 ± 0.0 (n=2) |
|  | validation acc. | - | 68.4 | 67.8 | 68.1 ± 0.5 (n=2) |
|  | validation AUROC | - | 60.6 | 60.4 | 60.5 ± 0.1 (n=2) |
| Length-matched vote pretraining + T1 | test acc. | 68.0 | 68.0 | 67.5 | 67.8 ± 0.3 (n=3) |
|  | test AUROC | 59.6 | 59.3 | 59.4 | 59.4 ± 0.2 (n=3) |
|  | validation acc. | 65.8 | 66.3 | 65.5 | 65.9 ± 0.4 (n=3) |
|  | validation AUROC | 58.9 | 58.3 | 58.7 | 58.6 ± 0.3 (n=3) |
| ModernBERT + OP replies | test acc. | 68.2 | 67.8 | 67.0 | 67.7 ± 0.6 (n=3) |
|  | test AUROC | 60.1 | 59.7 | 61.3 | 60.4 ± 0.8 (n=3) |
|  | validation acc. | 70.9 | 68.6 | 70.6 | 70.1 ± 1.2 (n=3) |
|  | validation AUROC | 59.5 | 59.2 | 61.8 | 60.2 ± 1.4 (n=3) |
| Two-stage discussion (top) + T1 with OP replies | test acc. | 68.6 | 68.1 | 67.5 | 68.1 ± 0.6 (n=3) |
|  | test AUROC | 60.6 | 61.0 | 60.6 | 60.7 ± 0.3 (n=3) |
|  | validation acc. | 62.7 | 65.0 | 65.3 | 64.3 ± 1.4 (n=3) |
|  | validation AUROC | 59.3 | 59.4 | 59.2 | 59.3 ± 0.1 (n=3) |
