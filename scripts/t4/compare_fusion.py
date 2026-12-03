"""Paired comparison of T4 models on the test split: accuracy, AUROC and macro-F1 with 95% intervals from a bootstrap
over debates (all votes of a debate are drawn together, since they share the debate text), and paired
differences between models.

A model is given as NAME=FILE[,FILE...]: the `predictions_test.json` files of scripts/t4/train_fusion.py,
one per seed. The score of a row is the average over the seeds of (logit of `con` - logit of `pro`); the
prediction is `con` if it is positive. All files of all models must hold the same rows in the same order.
The p-value of a difference is the bootstrap one: twice the smaller share of replicates on either side
of zero. Nothing is trained.

Usage (from the repository root):
    python scripts/t4/compare_fusion.py \
        --model "A user=runs/a-seed42/predictions_test.json,runs/a-seed43/predictions_test.json" \
        --model "F pair=runs/f-seed42/predictions_test.json,runs/f-seed43/predictions_test.json" \
        --compare "F pair,A user" --output outputs/t4_compare_politics.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from train_delta import per_class_scores  # noqa: E402

REPLICATES = 10000
SEED = 0


def load_scores(files: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """(scores averaged over files, labels, debate ids, voters) of one model; the files must agree on the rows."""
    margins, first = [], None
    for path in files:
        with open(path) as fh:
            data = json.load(fh)
        rows = (data["debate_id"], data["voter"], data["label"])
        if first is None:
            first = rows
        elif rows != first:
            raise SystemExit(f"{path} holds other rows than {files[0]}")
        logits = np.array(data["logits"])
        margins.append(logits[:, 1] - logits[:, 0])
    return np.mean(margins, axis=0), np.array(first[2]), first[0], first[1]


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Chance a random positive outscores a random negative, ties counting half; nan if a class is absent."""
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    if not pos or not neg:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def macro_f1(predictions: np.ndarray, labels: np.ndarray) -> float:
    """Mean F1 of pro and con, with `per_class_scores` of scripts/train_delta.py (the macro-F1 of T1 to T3)."""
    return float(np.mean([f1 for _, _, f1 in per_class_scores(predictions, labels, 2)]))


def metrics(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    predictions = (scores > 0).astype(int)
    return {"accuracy": float((predictions == labels).mean()), "auroc": auroc(scores, labels),
            "macro_f1": macro_f1(predictions, labels)}


def bootstrap_indices(debates: List[str], replicates: int) -> List[np.ndarray]:
    """Row indices of each replicate: debates drawn with replacement, all their rows kept."""
    rows_of = defaultdict(list)
    for i, debate in enumerate(debates):
        rows_of[debate].append(i)
    groups = [np.array(rows) for rows in rows_of.values()]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(replicates)]


def interval(values: List[float]) -> Tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def main():
    ap = argparse.ArgumentParser(description="Bootstrap over debates for T4 models.")
    ap.add_argument("--model", action="append", required=True, metavar="NAME=FILE[,FILE...]")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME1,NAME2", help="report NAME1 minus NAME2")
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    ap.add_argument("--output", help="write the results as JSON")
    args = ap.parse_args()

    models, reference = {}, None
    for spec in args.model:
        name, files = spec.split("=", 1)
        scores, labels, debates, voters = load_scores(files.split(","))
        if reference is None:
            reference = (labels.tolist(), debates, voters)
        elif (labels.tolist(), debates, voters) != reference:
            raise SystemExit(f"{name} holds other rows than the first model")
        models[name] = scores
    labels, debates = np.array(reference[0]), reference[1]
    print(f"{len(labels)} test votes from {len(set(debates))} debates; majority side = {max(np.mean(labels), 1 - np.mean(labels)):.3f} of the test votes")

    draws = bootstrap_indices(debates, args.replicates)
    boot = {name: [metrics(scores[idx], labels[idx]) for idx in draws] for name, scores in models.items()}
    results: dict = {"models": {}, "comparisons": {}}
    for name, scores in models.items():
        point = metrics(scores, labels)
        results["models"][name] = {k: {"value": point[k], "ci95": interval([b[k] for b in boot[name]])} for k in point}
        print(f"{name:20s} accuracy {point['accuracy']:.3f} {tuple(round(x, 3) for x in results['models'][name]['accuracy']['ci95'])}   "
              f"AUROC {point['auroc']:.3f} {tuple(round(x, 3) for x in results['models'][name]['auroc']['ci95'])}   "
              f"macro-F1 {point['macro_f1']:.3f} {tuple(round(x, 3) for x in results['models'][name]['macro_f1']['ci95'])}")
    for pair in args.compare:
        first, second = pair.split(",")
        entry = {}
        for key in ("accuracy", "auroc", "macro_f1"):
            diffs = np.array([a[key] - b[key] for a, b in zip(boot[first], boot[second])])
            value = results["models"][first][key]["value"] - results["models"][second][key]["value"]
            p = max(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)), 1 / len(diffs))
            entry[key] = {"difference": value, "ci95": interval(diffs.tolist()), "p": float(min(p, 1.0))}
        results["comparisons"][pair] = entry
        print(f"{first} - {second}: accuracy {entry['accuracy']['difference']:+.3f} {tuple(round(x, 3) for x in entry['accuracy']['ci95'])} "
              f"p={entry['accuracy']['p']:.4f}   AUROC {entry['auroc']['difference']:+.3f} {tuple(round(x, 3) for x in entry['auroc']['ci95'])} p={entry['auroc']['p']:.4f}   "
              f"macro-F1 {entry['macro_f1']['difference']:+.3f} {tuple(round(x, 3) for x in entry['macro_f1']['ci95'])} p={entry['macro_f1']['p']:.4f}")
    if args.output:
        with open(args.output, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
