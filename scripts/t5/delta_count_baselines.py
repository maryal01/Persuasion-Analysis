"""T5 with the deltas the OP awarded before: logistic regression on the Hub config cmv_thread_own_history_curated.

Every row of that config starts its history with one line, "Earlier posts: N. Deltas they awarded before: K (J in their own posts).".
This script uses the three numbers as inputs (no text, or together with the date and the TF-IDF of the post) and compares inputs
with a paired bootstrap over OPs: does the count add anything to the posting date, and to the post text? Whether the numbers count only
awards made before the post was checked against Webis-CMV-20 in analysis/2026-11-30_t5_delta_count.

Penalty and C are chosen on validation AUROC like history_baselines.py; test AUROC and PR-AUC get 95% intervals from a bootstrap over
OPs; a difference between two inputs is the test AUROC of the first minus the second, with an interval and a two-sided bootstrap p
from the same resamples.

Usage (from the repository root; one core, a few minutes; needs a Hugging Face login or HF_TOKEN):
    python scripts/t5/delta_count_baselines.py --output-dir <out_dir>/delta_count
"""
import argparse
import datetime
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from datasets import load_dataset
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from t5_common import CURATED_CONFIG, CURATED_COUNTS, HUB_REPO, SPLIT_NAMES, bootstrap_by_author, clean_text, interval, metrics, posts_by_author, split_curated

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
PENALTIES = ("l1", "l2")
# (first input, second input): first minus second is reported
COMPARISONS = (("count", "date"), ("date_count", "date"), ("post_date_count", "post_date"), ("post_date_count", "date_count"),
               ("count_awarded_only", "date"))


@dataclass
class CountSplit:
    authors: List[str]
    years: np.ndarray          # year of the post with the fraction of the year
    earlier_posts: np.ndarray  # N
    awarded: np.ndarray        # K, deltas awarded before the post, in any thread
    awarded_own: np.ndarray    # J, of which in the OP's own posts
    posts: List[str]           # cleaned post
    labels: np.ndarray


def to_split(table) -> CountSplit:
    parts = [split_curated(original) for original in table["original"]]
    numbers = np.array([[int(g) for g in CURATED_COUNTS.fullmatch(counts).groups()] for counts, _, _ in parts], dtype=float)
    dates = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc) for t in table["created_utc"]]
    return CountSplit(authors=table["author"], years=np.array([d.year + d.timetuple().tm_yday / 366 for d in dates]),
                      earlier_posts=numbers[:, 0], awarded=numbers[:, 1], awarded_own=numbers[:, 2],
                      posts=[clean_text(post) for _, _, post in parts], labels=np.array(table["label"]))


def dense_columns(splits: List[CountSplit], values) -> Tuple[np.ndarray, ...]:
    """The columns computed by values(split) (n x k), standardized with the training mean and deviation."""
    columns = [np.asarray(values(split), dtype=float).reshape(len(split.labels), -1) for split in splits]
    mean, std = columns[0].mean(axis=0), columns[0].std(axis=0)
    std[std == 0] = 1.0
    return tuple((column - mean) / std for column in columns)


def tfidf(splits: List[CountSplit]) -> Tuple[Any, ...]:
    vectorizer = TfidfVectorizer(max_features=20000, min_df=3, sublinear_tf=True).fit(splits[0].posts)
    return tuple(vectorizer.transform(split.posts) for split in splits)


def side_by_side(*inputs: Tuple[Any, ...]) -> Tuple[Any, ...]:
    return tuple(hstack([csr_matrix(m) for m in matrices]).tocsr() for matrices in zip(*inputs))


def fit_logistic(matrices: Tuple[Any, ...], splits: List[CountSplit]) -> Tuple[Dict[str, Any], np.ndarray]:
    """(results, test scores) of the (penalty, C) with the best validation AUROC."""
    train, validation, test = splits
    fitted = []
    for penalty, c in product(PENALTIES, C_GRID):
        model = LogisticRegression(penalty=penalty, C=c, solver="liblinear", class_weight="balanced", max_iter=2000, random_state=0)
        model.fit(matrices[0], train.labels)
        fitted.append((roc_auc_score(validation.labels, model.predict_proba(matrices[1])[:, 1]), penalty, c, model))
    _, penalty, c, model = max(fitted, key=lambda candidate: candidate[0])
    test_scores = model.predict_proba(matrices[2])[:, 1]
    return ({"penalty": penalty, "C": c, "val": metrics(model.predict_proba(matrices[1])[:, 1], validation.labels),
             "test": metrics(test_scores, test.labels), "test_ci95": bootstrap_by_author(test_scores, test.labels, test.authors)}, test_scores)


def paired_difference(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray, authors: List[str],
                      n_resamples: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """AUROC of a minus AUROC of b on the test posts, with a 95% interval and a two-sided p from resampling whole OPs."""
    author_posts = posts_by_author(authors)
    rng = np.random.default_rng(seed)
    differences: List[float] = []
    for _ in range(n_resamples):
        posts = np.concatenate([author_posts[i] for i in rng.integers(0, len(author_posts), len(author_posts))])
        if len(set(labels[posts])) < 2:
            continue
        differences.append(roc_auc_score(labels[posts], scores_a[posts]) - roc_auc_score(labels[posts], scores_b[posts]))
    p = 2 * min(np.mean(np.array(differences) <= 0), np.mean(np.array(differences) >= 0))
    return {"difference": float(roc_auc_score(labels, scores_a) - roc_auc_score(labels, scores_b)),
            "ci95": interval(differences), "p_two_sided": float(max(p, 1 / len(differences)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-revision", default="main")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_dataset(HUB_REPO, CURATED_CONFIG, revision=args.hub_revision)
    splits = [to_split(dataset[name]) for name in SPLIT_NAMES]
    test = splits[2]
    results: Dict[str, Any] = {
        "config": CURATED_CONFIG, "revision": args.hub_revision,
        "n": {name: len(split.labels) for name, split in zip(SPLIT_NAMES, splits)},
        "delta_rate": {name: float(split.labels.mean()) for name, split in zip(SPLIT_NAMES, splits)},
        "share_with_no_earlier_award": {name: float((split.awarded == 0).mean()) for name, split in zip(SPLIT_NAMES, splits)},
    }
    date = dense_columns(splits, lambda split: split.years)
    count = dense_columns(splits, lambda split: np.log1p(np.stack([split.earlier_posts, split.awarded, split.awarded_own], axis=1)))
    awarded_only = dense_columns(splits, lambda split: np.log1p(split.awarded))
    post = tfidf(splits)
    inputs = {
        "date": date,
        "count": count,
        "count_awarded_only": awarded_only,
        "date_count": side_by_side(date, count),
        "post": post,
        "post_date": side_by_side(post, date),
        "post_date_count": side_by_side(post, date, count),
    }
    scores: Dict[str, np.ndarray] = {}
    for name, matrices in inputs.items():
        results[name], scores[name] = fit_logistic(matrices, splits)
        t, (low, high) = results[name]["test"], results[name]["test_ci95"]["auroc"]
        print(f"{name:20s} val {results[name]['val']['auroc']:.3f}  test AUROC {t['auroc']:.3f} [{low:.3f},{high:.3f}]  "
              f"PR-AUC {t['pr_auc']:.3f}  {results[name]['penalty']} C={results[name]['C']}", flush=True)
    results["paired"] = {}
    for first, second in COMPARISONS:
        results["paired"][f"{first} - {second}"] = paired_difference(scores[first], scores[second], test.labels, test.authors)
        d = results["paired"][f"{first} - {second}"]
        print(f"{first} - {second}: {d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]  p = {d['p_two_sided']:.4f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "delta_count_baselines.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
