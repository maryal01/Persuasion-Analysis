"""T1 baseline that reads no text: when each reply was posted.

For every pair of the T1 config `cmv` (a delta and a no-delta reply branch to one post), the feature of a reply
is how long after the post its first comment came, as log(seconds). A logistic regression fit on the training
pairs' rows scores the test rows. Its coefficient is negative, so it ranks the earlier reply higher: its pairwise
accuracy is that of the rule "the earlier reply wins". The script prints that accuracy and the row-wise test
AUROC, the two numbers ModernBERT is reported with, each with a 95% interval from a bootstrap over posts.

Pairs, filters and splits are those of create_dataset.py's `cmv` (same pair ids, same split function), read
from Webis-CMV-20's pairs.jsonl, since the Hub config has no posting times.

Usage (from the repository root; pairs.jsonl from `bash scripts/setup.sh --data`):
    python scripts/t1_t2/timing_baseline.py --pairs cmv/pairs.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from create_dataset import MISSING, split_of  # noqa: E402  (the T1 split and filters)
from train_delta import binary_auroc, pairwise_accuracy  # noqa: E402  (team metric definitions)

SEED = 42


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="T1 baseline from the replies' posting times.")
    ap.add_argument("--pairs", default="cmv/pairs.jsonl", help="Webis-CMV-20 pairs.jsonl (default: %(default)s)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples of the test posts")
    return ap.parse_args()


def read_rows(path: str) -> Dict[str, Dict[str, list]]:
    """Per split: log delay of each reply, label, pair id and post id; two rows per pair, as in `cmv`."""
    rows: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with open(path) as fh:
        for pair_id, line in enumerate(fh):  # pair ids are line numbers, as in create_dataset.build_cmv
            r = json.loads(line)
            post = r["submission"]
            op = post.get("author")
            if op in MISSING or op in (r["delta_comment"]["author"], r["nodelta_comment"]["author"]):
                continue  # the same pairs build_cmv drops
            split = rows[split_of(op)]
            for key, label in (("delta_comment", 1), ("nodelta_comment", 0)):
                first = min(float(c["created_utc"]) for c in r[key]["comments"])
                split["x"].append(np.log(max(first - float(post["created_utc"]), 1.0)))
                split["label"].append(label)
                split["pair"].append(pair_id)
                split["post"].append(r["submission_id"])
    return rows


def bootstrap(scores: np.ndarray, labels: np.ndarray, pairs: List[int], posts: List[str], n: int) -> Dict[str, tuple]:
    """95% intervals of AUROC and pairwise accuracy over resamples of whole posts."""
    by_post = defaultdict(list)
    for i, post in enumerate(posts):
        by_post[post].append(i)
    groups = list(by_post.values())
    rng = np.random.default_rng(SEED)
    aurocs, accs = [], []
    for _ in range(n):
        draws = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in draws])
        draw_of_row = np.concatenate([np.full(len(groups[g]), k) for k, g in enumerate(draws)])
        aurocs.append(binary_auroc(scores[idx], labels[idx]))
        # a post drawn twice counts twice: each draw's pairs get their own ids
        accs.append(pairwise_accuracy(scores[idx], labels[idx], [(d, pairs[i]) for d, i in zip(draw_of_row, idx)]))
    return {"auroc": tuple(np.percentile(aurocs, [2.5, 97.5])), "pairwise": tuple(np.percentile(accs, [2.5, 97.5]))}


def main() -> None:
    args = parse_args()
    rows = read_rows(args.pairs)
    print(", ".join(f"{s} {len(rows[s]['label']) // 2} pairs" for s in ("train", "validation", "test")))
    train, test = rows["train"], rows["test"]
    model = LogisticRegression().fit(np.array(train["x"])[:, None], train["label"])
    scores = model.decision_function(np.array(test["x"])[:, None])
    labels = np.array(test["label"])
    ci = bootstrap(scores, labels, test["pair"], test["post"], args.bootstrap)
    print(f"coefficient of log(seconds after the post): {model.coef_[0, 0]:+.3f} (negative: earlier replies score higher)")
    print(f"test pairwise accuracy {pairwise_accuracy(scores, labels, test['pair']):.4f} "
          f"(95% interval {ci['pairwise'][0]:.3f}-{ci['pairwise'][1]:.3f})")
    print(f"test AUROC {binary_auroc(scores, labels):.4f} (95% interval {ci['auroc'][0]:.3f}-{ci['auroc'][1]:.3f}), "
          f"over {len(labels)} replies; {args.bootstrap} resamples of {len(set(test['post']))} posts")


if __name__ == "__main__":
    main()
