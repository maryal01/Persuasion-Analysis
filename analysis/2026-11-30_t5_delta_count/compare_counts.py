"""Compare the `curated` header counts ("Deltas they awarded before: K (J in their own posts)") with counts
recomputed from Webis-CMV-20 award times, and score the recomputed numbers against the label.

Recomputed, for a row (author A, post P created at t):
  own_before   = deltas A awarded in A's own threads other than P, with award time < t
  total_before = deltas A awarded in any thread other than P, with award time < t
  own_all      = deltas A awarded in own threads other than P, at any time (what a leaky count would include)
No model is fitted. AUROC of a single number is scored on the rows' own label.

Usage: python -I compare_counts.py <curated_rows.json> <awards.json>
"""
import json
import sys
from collections import Counter


def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main(rows_path: str, awards_path: str) -> None:
    rows = json.load(open(rows_path))
    awards = json.load(open(awards_path))
    for row in rows:
        mine = [a for a in awards.get(row["author"], []) if a[2] != row["post_id"]]
        t = row["created_utc"]
        row["own_before"] = sum(1 for a in mine if a[1] == 1 and a[0] < t)
        row["total_before"] = sum(1 for a in mine if a[0] < t)
        row["own_all"] = sum(1 for a in mine if a[1] == 1)
        row["own_after"] = row["own_all"] - row["own_before"]
    for split in ("val", "test"):
        part = [r for r in rows if r["split"] == split]
        print(f"== {split}: {len(part)} rows")
        for name, header, mine in (("own posts", "header_own", "own_before"), ("total", "header_total", "total_before")):
            diff = Counter((r[header] > r[mine]) - (r[header] < r[mine]) for r in part)
            print(f"  header {name} vs recomputed 'before': equal {diff[0]}, header larger {diff[1]}, header smaller {diff[-1]}")
        diff_all = Counter((r["header_own"] > r["own_before"]) for r in part)
        later = [r for r in part if r["header_own"] > r["own_before"]]
        print(f"  header_own counts awards made AFTER the post in {len(later)} rows; in {sum(1 for r in later if r['header_own'] == r['own_all'])} of them it equals the all-time count")
        y = [r["label"] for r in part]
        print("  AUROC alone:", {k: round(auroc([r[k] for r in part], y), 3) for k in ("header_total", "header_own", "own_before", "total_before", "own_all")})
        for k in (0, 1, 2, 3):
            g = [r["label"] for r in part if (r["own_before"] == k if k < 3 else r["own_before"] >= 3)]
            print(f"  own_before {'>=3' if k == 3 else k}: {len(g)} rows, delta rate {sum(g) / max(len(g), 1):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
