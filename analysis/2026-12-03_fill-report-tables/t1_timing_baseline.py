"""T1 baseline on posting times only: logistic regression on how late a branch's comments came after the post.

Rows, labels, pair ids and splits come from the Hub config `cmv` (the rows ModernBERT is scored on); the times
come from the same line of Webis-CMV-20 `pairs.jsonl` (pair_id = line index, as scripts/create_dataset.py
build_cmv). A row's features, from the comments of its branch (`delta_comment` / `nodelta_comment`):
  first   log(1 + seconds from the post to the branch's first comment)
  both    first, and log(1 + seconds from the post to the branch's last comment)
  all     both, and the number of comments of the branch
Class-weighted logistic regression, C chosen on validation AUROC (as scripts/t1_t2/listener_baseline.py), test
pairwise accuracy and row-wise AUROC computed as scripts/train_delta.py does (AUROC over all test rows of the
score decision_function; pairwise accuracy: the delta row outscores its no-delta row, ties half).

Usage (from the repository root):
    python analysis/2026-12-03_fill-report-tables/t1_timing_baseline.py \
        --pairs /data/datasets/tezcanb/nlp_datasets/webis_cmv_20/pairs.jsonl.bz2 --output <out>.json
"""
import argparse
import bz2
import json
import os
from collections import defaultdict

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
FEATURE_SETS = {"first": [0], "both": [0, 1], "all": [0, 1, 2]}


def branch_features(pairs_path, wanted):
    """{(pair_id, label): [log first delay, log last delay, n comments]} for the pair ids in `wanted`."""
    out = {}
    with bz2.open(pairs_path, "rt") as fh:
        for pair_id, line in enumerate(fh):
            if pair_id not in wanted:
                continue
            r = json.loads(line)
            posted = float(r["submission"]["created_utc"])
            for key, label in (("delta_comment", 1), ("nodelta_comment", 0)):
                times = sorted(float(c["created_utc"]) for c in r[key]["comments"])
                out[(pair_id, label)] = [np.log1p(max(times[0] - posted, 0)), np.log1p(max(times[-1] - posted, 0)), len(times)]
    return out


def pairwise_acc(scores, labels, pair_ids):
    pairs = defaultdict(dict)
    for s, l, p in zip(scores, labels, pair_ids):
        pairs[p][int(l)] = s
    return float(np.mean([float(d[1] > d[0]) + 0.5 * float(d[1] == d[0]) for d in pairs.values() if len(d) == 2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dataset-repo", default="nlp-final-project11/persuasion-datasets")
    ap.add_argument("--dataset-config", default="cmv")
    ap.add_argument("--dataset-revision", default="main")
    args = ap.parse_args()
    ds = load_dataset(args.dataset_repo, args.dataset_config, revision=args.dataset_revision, token=os.environ.get("HF_TOKEN"))
    ds = {k: v.select_columns(["label", "pair_id"]) for k, v in ds.items()}
    rows = {k: (np.array(v["label"]), [int(p) for p in v["pair_id"]]) for k, v in ds.items()}
    feats = branch_features(args.pairs, {p for _, ids in rows.values() for p in ids})
    x = {k: np.array([feats[(p, int(l))] for l, p in zip(*rows[k])]) for k in rows}
    result = {"dataset": {"repo": args.dataset_repo, "config": args.dataset_config, "revision": args.dataset_revision,
                          "rows": {k: len(v[0]) for k, v in rows.items()}}, "models": {}}
    for name, cols in FEATURE_SETS.items():
        mean, std = x["train"][:, cols].mean(0), x["train"][:, cols].std(0) + 1e-12
        z = {k: (x[k][:, cols] - mean) / std for k in x}
        best = None
        for c in C_GRID:
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(z["train"], rows["train"][0])
            val = roc_auc_score(rows["validation"][0], model.decision_function(z["validation"]))
            if best is None or val > best[0]:
                best = (val, c, model)
        val, c, model = best
        score = model.decision_function(z["test"])
        result["models"][name] = {"C": c, "validation_auroc": float(val), "coef": model.coef_[0].tolist(),
                                  "test_auroc": float(roc_auc_score(rows["test"][0], score)),
                                  "test_pairwise_acc": pairwise_acc(score, rows["test"][0], rows["test"][1]),
                                  "validation_pairwise_acc": pairwise_acc(model.decision_function(z["validation"]), *rows["validation"])}
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in result["models"][name].items() if k != "coef"}, "coef", np.round(model.coef_[0], 3))
    # reference: the earlier branch wins (first comment), no fitting
    first = x["test"][:, 0]
    result["earlier_first_comment_wins"] = {"test_pairwise_acc": pairwise_acc(-first, *rows["test"]), "test_auroc": float(roc_auc_score(rows["test"][0], -first))}
    print("earlier first comment wins", result["earlier_first_comment_wins"])
    json.dump(result, open(args.output, "w"), indent=2)


if __name__ == "__main__":
    main()
