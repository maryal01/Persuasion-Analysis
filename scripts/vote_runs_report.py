"""Tables of the pairwise (T1 / vote) runs that train_delta.py --push wrote to the Hub.

Every run is a branch <run> of the model repo (default nlp-final-project11/nlp-project-modernbert) holding
metrics-test.json and scores-test.jsonl. This script prints, as Markdown tables:
  - each run's test pairwise accuracy, its accuracy on the pairs whose label-1 reply is the shorter one,
    and the per-kind / per-level accuracies train_delta.py reports (recomputed from the scores as a check);
  - with --baseline CONFIG@REVISION, how often the longer reply wins in that config's test split
    (words as in train_delta.py: whitespace-separated tokens of the reply);
  - with --compare A B, the paired difference A - B in pairwise accuracy over the pairs both runs scored,
    with a 95% interval from BOOTSTRAP resamples of whole posts.

The model repo is public; the dataset repo is private, so --baseline needs HF_TOKEN.

Usage:
  python scripts/vote_runs_report.py
  python scripts/vote_runs_report.py --baseline cmv@main \
      --baseline cmv_vote_pairs_length_matched@0de2ac276e48e44172158faeeb0eaa48aad90edc \
      --compare cmv-pairwise-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2 \
                cmv-pairwise-eval-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2
"""
import argparse
import json
import os
import random
from collections import defaultdict

from huggingface_hub import HfApi, hf_hub_download

MODEL_REPO = "nlp-final-project11/nlp-project-modernbert"
DATASET_REPO = "nlp-final-project11/persuasion-datasets"
BOOTSTRAP = 2000
SEED = 42
HF_TOKEN = os.environ.get("HF_TOKEN")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tables of the pairwise runs pushed to the model repo's branches.")
    ap.add_argument("runs", nargs="*", help="branches to list (default: every branch but main)")
    ap.add_argument("--repo", default=MODEL_REPO, help="model repo (default: %(default)s)")
    ap.add_argument("--baseline", action="append", default=[], metavar="CONFIG@REVISION",
                    help="report how often the longer reply wins in this test split; repeatable")
    ap.add_argument("--compare", action="append", nargs=2, default=[], metavar=("A", "B"),
                    help="paired difference in pairwise accuracy, run A minus run B; repeatable")
    return ap.parse_args()


def pair_outcomes(rows: list[dict]) -> dict:
    """scores-test.jsonl rows -> {pair_id: (1 / 0.5 / 0 for the label-1 reply scoring above / tied / below, post_id)}."""
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["pair_id"]][int(row["label"])] = row
    return {pid: (float(d[1]["score"] > d[0]["score"]) + 0.5 * float(d[1]["score"] == d[0]["score"]), d[1]["post_id"])
            for pid, d in pairs.items() if len(d) == 2}


class Runs:
    """Reads (and caches) each run's metrics and scores from its branch of the model repo."""

    def __init__(self, repo: str):
        self.repo, self.scores = repo, {}

    def metrics(self, run: str) -> dict:
        path = hf_hub_download(self.repo, "metrics-test.json", revision=run, token=HF_TOKEN)
        with open(path) as fh:
            return json.load(fh)

    def outcomes(self, run: str) -> dict:
        if run not in self.scores:
            path = hf_hub_download(self.repo, "scores-test.jsonl", revision=run, token=HF_TOKEN)
            with open(path) as fh:
                self.scores[run] = pair_outcomes([json.loads(line) for line in fh])
        return self.scores[run]


def runs_table(runs: Runs, names: list[str]) -> None:
    print("| run | test pairs | pairwise acc. | shorter won | by kind / level | recomputed |")
    print("|---|---|---|---|---|---|")
    for run in names:
        m, outcomes = runs.metrics(run), runs.outcomes(run)
        recomputed = sum(o for o, _ in outcomes.values()) / len(outcomes)
        groups = ", ".join(f"{k.removeprefix('pairwise_acc_')} {100 * v:.1f}" for k, v in sorted(m.items())
                           if k.startswith("pairwise_acc_") and k != "pairwise_acc_shorter_won")
        print(f"| `{run}` | {len(outcomes):,} | {100 * m['pairwise_acc']:.1f} | "
              f"{100 * m['pairwise_acc_shorter_won']:.1f} | {groups or '-'} | {100 * recomputed:.1f} |")


def baseline_table(specs: list[str]) -> None:
    from datasets import load_dataset  # only needed here

    print("\n| test split | revision | pairs | longer reply wins | label-1 reply shorter |")
    print("|---|---|---|---|---|")
    for spec in specs:
        config, revision = spec.split("@", 1)
        ds = load_dataset(DATASET_REPO, config, revision=revision, split="test", token=HF_TOKEN)
        pairs = defaultdict(dict)
        for reply, label, pid in zip(ds["reply"], ds["label"], ds["pair_id"]):
            pairs[pid][int(label)] = len(reply.split())
        full = [d for d in pairs.values() if len(d) == 2]
        longer = sum(float(d[1] > d[0]) + 0.5 * float(d[1] == d[0]) for d in full) / len(full)
        shorter = sum(d[1] < d[0] for d in full) / len(full)
        print(f"| `{config}` | `{revision[:7]}` | {len(full):,} | {100 * longer:.1f} | {100 * shorter:.1f}% |")


def compare_table(runs: Runs, comparisons: list[list[str]]) -> None:
    print(f"\n| A | B | pairs | A | B | A - B | 95% interval ({BOOTSTRAP} resamples of posts) |")
    print("|---|---|---|---|---|---|---|")
    for a, b in comparisons:
        oa, ob = runs.outcomes(a), runs.outcomes(b)
        shared = sorted(set(oa) & set(ob))
        by_post = defaultdict(list)
        for pid in shared:
            by_post[oa[pid][1]].append(oa[pid][0] - ob[pid][0])
        posts, rng, diffs = sorted(by_post), random.Random(SEED), []
        for _ in range(BOOTSTRAP):
            sample = [d for post in (rng.choice(posts) for _ in posts) for d in by_post[post]]
            diffs.append(sum(sample) / len(sample))
        diffs.sort()
        acc_a = sum(oa[p][0] for p in shared) / len(shared)
        acc_b = sum(ob[p][0] for p in shared) / len(shared)
        low, high = diffs[int(0.025 * BOOTSTRAP)], diffs[int(0.975 * BOOTSTRAP) - 1]
        print(f"| `{a}` | `{b}` | {len(shared):,} | {100 * acc_a:.1f} | {100 * acc_b:.1f} | "
              f"{100 * (acc_a - acc_b):+.1f} | [{100 * low:+.1f}, {100 * high:+.1f}] |")


def main() -> None:
    args = parse_args()
    runs = Runs(args.repo)
    names = args.runs or sorted(b.name for b in HfApi(token=HF_TOKEN).list_repo_refs(args.repo).branches
                                if b.name != "main")
    runs_table(runs, names)
    if args.baseline:
        baseline_table(args.baseline)
    if args.compare:
        compare_table(runs, args.compare)


if __name__ == "__main__":
    main()
