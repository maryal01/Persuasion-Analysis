"""Paired comparison of T5 input modes over seeds, on the same test posts.

Each mode has runs with seeds 0, 1 and 2 whose test scores were saved by analysis/2026-11-23_t5_thread_history/paired_test.py
(test_scores_<run>.npz next to the result_<run>.json files). For two modes the difference is the mean over the seeds of
AUROC(mode A, seed s) - AUROC(mode B, seed s). Its 95% interval and two-sided p come from resampling whole OPs (the same OPs for
every run). The table of single runs is the mean and the standard deviation of the test AUROC over the seeds.

Usage (from the repository root, no GPU):
    python analysis/2026-11-30_t5_delta_count/seed_paired_test.py --runs-dir outputs/t5_curated --runs-dir outputs/t5_own_history \
        --output outputs/seed_paired_test.json
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

# (first mode, second mode): first minus second is reported
COMPARISONS = (("post_count", "post"), ("post_curated", "post_count"), ("post_counts", "post"), ("post_counts", "post_count"),
               ("post_counts_date", "post_counts"), ("post_history_counts", "post_count"), ("post_history_counts", "post"),
               ("post_structured_titles", "post_count"), ("post_structured", "post_structured_titles"), ("post_structured", "post_count"),
               ("post_structured_titles", "post"))
RUN_NAME = re.compile(r"test_scores_(?P<config>cmv_thread_[a-z_]*?|structured_history)_(?P<mode>post[a-z_]*?)_len\d+_seed(?P<seed>\d+)_grouped\.npz")


def load_runs(runs_dirs: List[Path]) -> Dict[str, Dict[int, Dict[str, np.ndarray]]]:
    """mode -> seed -> {scores, labels, authors}."""
    runs: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {}
    for runs_dir in runs_dirs:
        for path in sorted(runs_dir.glob("test_scores_*.npz")):
            match = RUN_NAME.fullmatch(path.name)
            if match:
                runs.setdefault(match["mode"], {})[int(match["seed"])] = dict(np.load(path))
    return runs


def align(reference: Dict[str, np.ndarray], run: Dict[str, np.ndarray]) -> np.ndarray:
    """The scores of `run` in the order of the reference test posts; the label and author of every post must agree."""
    order = {}
    for index, (author, label) in enumerate(zip(run["authors"], run["labels"])):
        order.setdefault((author, int(label)), []).append(index)
    positions = [order[(author, int(label))].pop(0) for author, label in zip(reference["authors"], reference["labels"])]
    return run["scores"][positions]


def author_groups(authors: np.ndarray) -> List[np.ndarray]:
    groups: Dict[str, List[int]] = {}
    for index, author in enumerate(authors):
        groups.setdefault(author, []).append(index)
    return [np.array(posts) for posts in groups.values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-resamples", type=int, default=2000)
    args = parser.parse_args()

    runs = load_runs(args.runs_dir)
    reference = next(iter(runs["post"].values()))
    labels, groups = reference["labels"], author_groups(reference["authors"])
    scores: Dict[str, Dict[int, np.ndarray]] = {mode: {seed: align(reference, run) for seed, run in seeds.items()} for mode, seeds in runs.items()}

    report: Dict[str, dict] = {"modes": {}, "comparisons": {}}
    for mode, seeds in sorted(scores.items()):
        aurocs = [roc_auc_score(labels, seeds[seed]) for seed in sorted(seeds)]
        report["modes"][mode] = {"seeds": sorted(seeds), "test_auroc": aurocs, "mean": float(np.mean(aurocs)), "sd": float(np.std(aurocs))}
        print(f"{mode:22s} seeds {sorted(seeds)}  AUROC " + " ".join(f"{a:.3f}" for a in aurocs) + f"  mean {np.mean(aurocs):.3f}  sd {np.std(aurocs):.3f}")

    rng = np.random.default_rng(0)
    resamples = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(args.n_resamples)]
    resamples = [posts for posts in resamples if labels[posts].min() != labels[posts].max()]
    for first, second in COMPARISONS:
        if first not in scores or second not in scores:
            continue
        seeds = sorted(set(scores[first]) & set(scores[second]))
        observed = np.mean([roc_auc_score(labels, scores[first][s]) - roc_auc_score(labels, scores[second][s]) for s in seeds])
        differences = np.array([np.mean([roc_auc_score(labels[p], scores[first][s][p]) - roc_auc_score(labels[p], scores[second][s][p]) for s in seeds])
                                for p in resamples])
        p = max(2 * min((differences <= 0).mean(), (differences >= 0).mean()), 1 / len(differences))
        report["comparisons"][f"{first} - {second}"] = {"seeds": seeds, "difference": float(observed), "ci95": [float(np.percentile(differences, 2.5)),
                                                        float(np.percentile(differences, 97.5))], "p_two_sided": float(p)}
        print(f"{first} - {second}: {observed:+.3f} [{np.percentile(differences, 2.5):+.3f}, {np.percentile(differences, 97.5):+.3f}]  p = {p:.4f}  (seeds {seeds})")
    args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
