"""How often the longer reply wins on the test split of a pairs config (default cmv_vote_pairs_all).

Words are counted as scripts/train_delta.py counts them (whitespace-separated tokens of the reply). A pair is a win
when the label-1 reply is longer; equal lengths count half. Printed overall and per `kind` when the config has it
(cmv_vote_pairs_all: delta / votes). Needs no model; reads only the test split of the Hub config.

Usage:
    python -I analysis/2026-12-03_fill-report-tables/vote_test_length_baseline.py --revision 511ad19
"""
import argparse
import os
from collections import defaultdict

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-repo", default="nlp-final-project11/persuasion-datasets")
    ap.add_argument("--config", default="cmv_vote_pairs_all")
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()
    ds = load_dataset(args.dataset_repo, args.config, revision=args.revision, split="test", token=os.environ.get("HF_TOKEN"))
    kinds = ds["kind"] if "kind" in ds.column_names else ["all"] * len(ds)
    pairs = defaultdict(dict)
    for reply, label, pair_id, kind in zip(ds["reply"], ds["label"], ds["pair_id"], kinds):
        pairs[pair_id][int(label)] = (len(reply.split()), kind)
    totals = defaultdict(lambda: [0.0, 0])
    for sides in pairs.values():
        if len(sides) != 2:
            continue
        win = float(sides[1][0] > sides[0][0]) + 0.5 * float(sides[1][0] == sides[0][0])
        for key in ("all", sides[1][1]):
            totals[key][0] += win
            totals[key][1] += 1
    print(f"{args.config}@{args.revision} test: {len(ds)} rows")
    for key, (wins, n) in sorted(totals.items()):
        print(f"  longer reply wins, {key:8s}: {100 * wins / n:.2f}% of {n} pairs")


if __name__ == "__main__":
    main()
