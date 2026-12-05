"""Three-seed table of the five prioritised T1 vote-pretraining configurations.

Seeds 43 and 44 are read from the local run folders written by jobs/run_t1_seeds_local.sh
(outputs/<run>/metrics-test.json, scores-{validation,test}.jsonl); seed 42 from the branches of the Hub model
repo (metrics-test.json, scores-*.jsonl). The two first-experiment runs of seed 42 (`baseline`, `vote_all_t1`)
were never pushed and their checkpoints are not available: seed 42 is a rerun of them (local folders
outputs/cmv-pairwise and outputs/cmv-pairwise-from-cmv_vote_pairs_all-pairwise, run on 3 December 2026). The
original job-log test accuracies (67.6, 67.9) are kept in `original_log_acc` of summary.json, not in the statistics.
Without a rerun folder the log accuracy is used and AUROC stays empty (never estimated).

Test metrics are the ones train_delta.py computed (pairwise accuracy, row-level AUROC of score = logit1 - logit0).
Validation metrics are recomputed from scores-validation.jsonl with the same definitions.
Mean and standard deviation are over the seeds that have the metric (sample std, ddof=1); n is printed.

Usage:
    python -I scripts/t1_seed_report.py --outputs outputs --out-dir /data/datasets/tezcanb/nlp_outputs/t1_vote_seeds
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from huggingface_hub import hf_hub_download

MODEL_REPO = "nlp-final-project11/nlp-project-modernbert"
LM = "cmv_vote_pairs_length_matched-pairwise-rev0de2ac2"
DISC_TOP = f"cmv_discussion_pairs_top-pairwise-rev0f996bf-from-{LM}"
REV_DISC = "rev9329496"

# name -> (label, run folder names without the seed part (current name of train_delta.py first, then the name before
# 3 December 2026), seed-42 Hub branch or None, seed-42 log accuracy)
CONFIGS = {
    "baseline": ("ModernBERT pairwise baseline", ["cmv-pairwise-len8192", "cmv-pairwise"], None, 0.676),
    "vote_all_t1": ("Vote pretraining + T1",
                    ["cmv-pairwise-len8192-init-cmv_vote_pairs_all-pairwise", "cmv-pairwise-from-cmv_vote_pairs_all-pairwise"],
                    None, 0.679),
    "lm_vote_t1": ("Length-matched vote pretraining + T1",
                   [f"cmv-pairwise-len8192-init-{LM}", f"cmv-pairwise-from-{LM}"], f"cmv-pairwise-from-{LM}", None),
    "modernbert_op_replies": ("ModernBERT + OP replies",
                              [f"cmv_discussion-pairwise-{REV_DISC}-len8192", f"cmv_discussion-pairwise-{REV_DISC}"],
                              f"cmv_discussion-pairwise-{REV_DISC}", None),
    "twostage_disc_top": ("Two-stage discussion (top) + T1 with OP replies",
                          [f"cmv_discussion-pairwise-{REV_DISC}-len8192-init-{DISC_TOP}",
                           f"cmv_discussion-pairwise-{REV_DISC}-from-{DISC_TOP}"],
                          f"cmv_discussion-pairwise-{REV_DISC}-from-{DISC_TOP}", None),
}


def load_local(outputs, bases, seed):
    """The first local run folder of this seed that exists and holds metrics and scores, or None."""
    for name in run_folders(bases, seed):
        run = load_run("local", outputs, run=name)
        if run is not None:
            return run
    return None


def run_folders(bases, seed):
    """Candidate folder names of a run: the name train_delta.py gives it (seed 42 has no seed part; before 3 December
    2026 the seed part came before `-from-<model>`, since then it is last)."""
    names = []
    for base in bases:
        if seed == 42:
            names.append(base)
        else:
            names.append(f"{base}-seed{seed}")
            if "-from-" in base:  # old order: <config>-seed<N>-from-<model>
                head, tail = base.split("-from-", 1)
                names.append(f"{head}-seed{seed}-from-{tail}")
    return names


def read_scores(path):
    """scores-*.jsonl -> (scores, labels, pair ids) as arrays."""
    rows = [json.loads(line) for line in open(path)]
    return (np.array([r["score"] for r in rows]), np.array([r["label"] for r in rows]),
            [r["pair_id"] for r in rows])


def pairwise_acc(scores, labels, pair_ids):
    """Share of pairs whose label-1 row outscores the label-0 row (ties half), as train_delta.pairwise_accuracy."""
    pairs = defaultdict(dict)
    for s, l, p in zip(scores, labels, pair_ids):
        pairs[p][int(l)] = s
    wins = [float(d[1] > d[0]) + 0.5 * float(d[1] == d[0]) for d in pairs.values() if len(d) == 2]
    return float(np.mean(wins))


def auroc(scores, labels):
    """Rank-based AUROC with ties averaged, as train_delta.binary_auroc."""
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def split_metrics(scores_path):
    scores, labels, pair_ids = read_scores(scores_path)
    return {"pairwise_acc": pairwise_acc(scores, labels, pair_ids), "auroc": auroc(scores, labels)}


def load_run(source, outputs, branch=None, run=None):
    """{'validation': {...}, 'test': {...}} for a local run folder or a Hub branch; None if missing."""
    try:
        if branch:
            fetch = lambda f: hf_hub_download(MODEL_REPO, f, revision=branch)
        else:
            folder = os.path.join(outputs, run)
            fetch = lambda f: os.path.join(folder, f) if os.path.exists(os.path.join(folder, f)) else (_ for _ in ()).throw(FileNotFoundError(f))
        test = json.load(open(fetch("metrics-test.json")))
        return {"test": {"pairwise_acc": test["pairwise_acc"], "auroc": test["auroc"]},
                "test_recomputed": split_metrics(fetch("scores-test.jsonl")),
                "validation": split_metrics(fetch("scores-validation.jsonl"))}
    except (FileNotFoundError, OSError):
        return None


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else None), len(values)


def fmt(m, s, n, scale=100, digits=1):
    if m is None:
        return "-"
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f} (n={n})" if s is not None else f"{m * scale:.{digits}f} (n={n})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs", help="folder with the local run folders (default: %(default)s)")
    ap.add_argument("--out-dir", required=True, help="where summary.json and table.md are written")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()

    summary = {}
    for key, (label, bases, branch42, log_acc42) in CONFIGS.items():
        per_seed = {}
        for seed in args.seeds:
            if seed == 42:
                run = load_run("hub", args.outputs, branch=branch42) if branch42 else None
                if run is None and log_acc42 is not None:
                    run = load_local(args.outputs, bases, seed)
                if run is None and log_acc42 is not None:
                    run = {"test": {"pairwise_acc": log_acc42, "auroc": None}, "validation": None,
                           "note": "test accuracy from the job log (README); run was not pushed"}
            else:
                run = load_local(args.outputs, bases, seed)
            per_seed[seed] = run
        summary[key] = {"label": label, "seeds": per_seed}
        if log_acc42 is not None:
            summary[key]["original_log_acc"] = log_acc42

    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)

    lines = ["| configuration | metric | " + " | ".join(f"seed {s}" for s in args.seeds) + " | mean ± std |", "|---|---|" + "---|" * (len(args.seeds) + 1)]
    for key, entry in summary.items():
        for split, metric in (("test", "pairwise_acc"), ("test", "auroc"), ("validation", "pairwise_acc"), ("validation", "auroc")):
            values = [(r[split][metric] if r and r.get(split) else None) for r in entry["seeds"].values()]
            m, s, n = mean_std(values)
            cells = [f"{v * 100:.1f}" if v is not None else "-" for v in values]
            name = entry["label"] if (split, metric) == ("test", "pairwise_acc") else ""
            lines.append(f"| {name} | {split} {'acc.' if metric == 'pairwise_acc' else 'AUROC'} | " + " | ".join(cells) + f" | {fmt(m, s, n)} |")
    table = "\n".join(lines)
    open(os.path.join(args.out_dir, "table.md"), "w").write(table + "\n")
    print(table)

    # consistency check: the Trainer's test metrics against the ones recomputed from the saved scores
    for key, entry in summary.items():
        for seed, r in entry["seeds"].items():
            if r and r.get("test_recomputed"):
                d_acc = abs(r["test"]["pairwise_acc"] - r["test_recomputed"]["pairwise_acc"])
                d_auc = abs(r["test"]["auroc"] - r["test_recomputed"]["auroc"])
                if max(d_acc, d_auc) > 1e-4:
                    print(f"WARNING: {key} seed {seed}: metrics-test.json and scores-test.jsonl differ ({d_acc:.5f}, {d_auc:.5f})")


if __name__ == "__main__":
    main()
