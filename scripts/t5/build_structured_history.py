"""T5: build a structured history of the OP's earlier posts, with a label for each post and for the arguments under it.

For every row of the Hub config cmv_thread_own_history_curated (train, validation and test, read from parquet files) the OP's earlier threads are
looked up in Webis-CMV-20 `threads.jsonl.bz2`: the threads of the same author created before the target post. Per earlier thread (newest
first, at most --max-posts):

    [earlier post] <title>
    Delta awarded: Yes | No                   the OP awarded a delta in that thread, counting only awards made BEFORE the target post
    Argument (delta received: 1): <text>      the comment the OP's delta went to (up to --max-positive per thread, earliest first)
    Argument (delta received: 0): <text>      a top-level comment without a delta (the --max-negative with the highest score)

A delta is a DeltaBot reply "Confirmed..." to a comment of the OP; the argument that received it is the parent of that comment of the OP, and
the award time is the time of that comment of the OP (the same rule as analysis/2026-11-30_t5_delta_count). An award made after the target
post is treated as not existing, and the comment that received it is not shown as "delta received: 0". The text of the comment is cut at --max-words.
Two columns are written: `blocks_titles` (the titles and "Delta awarded" only) and `blocks_full` (with the arguments).

Output: <output-dir>/{train,validation,test}.parquet with post_id, author, created_utc, label, post (the raw post), counts (the line "Earlier
posts: N. Deltas they awarded before: K (J in their own posts)."), blocks_titles, blocks_full and n_earlier (earlier threads found).

Usage (one core, about 30 minutes; needs only pyarrow):
    python -I scripts/t5/build_structured_history.py --threads <cmv_dir>/threads.jsonl.bz2 --curated-dir <dir with train/validation/test.parquet> \
        --output-dir <out_dir>/structured_history
"""
import argparse
import bz2
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

SPLITS = ("train", "validation", "test")
COUNTS = re.compile(r"Earlier posts: \d+\. Deltas they awarded before: \d+ \(\d+ in their own posts\)\.")
SEPARATOR = " [SEP] "


def walk(comments: Optional[List[dict]], parent: Optional[dict] = None, grandparent: Optional[dict] = None) -> Iterator[Tuple[dict, Optional[dict], Optional[dict]]]:
    for comment in comments or []:
        yield comment, parent, grandparent
        yield from walk(comment.get("children"), comment, parent)


def usable(comment: dict) -> bool:
    body = (comment.get("body") or "").strip()
    return bool(body) and body not in ("[deleted]", "[removed]") and comment.get("author") not in (None, "[deleted]", "DeltaBot")


def clean(body: str, max_words: int) -> str:
    words = re.sub(r"\s+", " ", html.unescape(body)).strip().split(" ")
    return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


def thread_record(post: dict, max_negative: int) -> Dict[str, Any]:
    """Title, creation time, the awards (time of the OP's comment, the argument that received it) and the best top-level comments."""
    op = post.get("author")
    awards = []
    for comment, parent, grandparent in walk(post.get("comments")):
        if (comment.get("author") == "DeltaBot" and (comment.get("body") or "").startswith("Confirmed")
                and parent is not None and parent.get("author") == op):
            argument = grandparent if grandparent is not None and usable(grandparent) and grandparent.get("author") != op else None
            awards.append({"time": int(parent["created_utc"]), "id": argument.get("id") if argument else None,
                           "text": argument.get("body") if argument else None})
    top_level = [c for c in post.get("comments") or [] if usable(c) and c.get("author") != op]
    top_level.sort(key=lambda c: -(c.get("score") or 0))
    return {"title": post.get("title") or "", "created": int(post["created_utc"]), "awards": sorted(awards, key=lambda a: a["time"]),
            "others": [{"id": c.get("id"), "text": c.get("body")} for c in top_level[:max_negative + 3]]}


def blocks(threads: List[Dict[str, Any]], before: int, args: argparse.Namespace) -> Tuple[str, str]:
    """(titles blocks, full blocks) of the earlier threads of one target post created at `before`."""
    titles: List[str] = []
    full: List[str] = []
    for thread in threads[:args.max_posts]:
        known = [a for a in thread["awards"] if a["time"] < before]
        head = f"[earlier post] {clean(thread['title'], 40)}\nDelta awarded: {'Yes' if known else 'No'}"
        titles.append(head)
        awarded_ids = {a["id"] for a in thread["awards"] if a["id"]}  # also the awards made after the target post
        lines = [f"Argument (delta received: 1): {clean(a['text'], args.max_words)}" for a in known if a["text"]][:args.max_positive]
        lines += [f"Argument (delta received: 0): {clean(c['text'], args.max_words)}" for c in thread["others"] if c["id"] not in awarded_ids][:args.max_negative]
        full.append("\n".join([head] + lines))
    return "\n\n".join(titles), "\n\n".join(full)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=Path, required=True)
    parser.add_argument("--curated-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-posts", type=int, default=5)
    parser.add_argument("--max-positive", type=int, default=2)
    parser.add_argument("--max-negative", type=int, default=2)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument("--max-threads", type=int, default=None, help="read only the first threads of the file (a quick test)")
    args = parser.parse_args()

    rows = {name: pq.read_table(args.curated_dir / f"{name}.parquet", columns=["post_id", "author", "created_utc", "label", "original"]).to_pylist()
            for name in SPLITS}
    authors = {row["author"] for part in rows.values() for row in part}
    threads: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)  # author -> thread id -> record
    n_threads = 0
    with bz2.open(args.threads, "rt") as handle:
        for line in handle:
            post = json.loads(line)
            n_threads += 1
            if args.max_threads and n_threads > args.max_threads:
                break
            if post.get("author") in authors:
                threads[post["author"]][post.get("name") or "t3_" + str(post["id"])] = thread_record(post, args.max_negative)
            if n_threads % 10000 == 0:
                print(n_threads, "threads", flush=True)
    print("threads read:", n_threads, "; authors with threads:", len(threads), "of", len(authors), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in rows.items():
        out = defaultdict(list)
        missing_target = 0
        for row in part:
            history, post = row["original"].rsplit(SEPARATOR, 1)
            counts = COUNTS.search(history).group(0)
            own = threads.get(row["author"], {})
            missing_target += row["post_id"] not in own
            earlier = sorted((t for tid, t in own.items() if tid != row["post_id"] and t["created"] < row["created_utc"]), key=lambda t: -t["created"])
            titles, full = blocks(earlier, row["created_utc"], args)
            for key, value in (("post_id", row["post_id"]), ("author", row["author"]), ("created_utc", row["created_utc"]), ("label", row["label"]),
                               ("post", post), ("counts", counts), ("blocks_titles", titles), ("blocks_full", full), ("n_earlier", len(earlier))):
                out[key].append(value)
        pq.write_table(pa.table(dict(out)), args.output_dir / f"{name}.parquet")
        n = len(part)
        print(f"{name}: {n} rows; target thread found in threads.jsonl for {n - missing_target}; rows with at least one earlier thread: "
              f"{sum(k > 0 for k in out['n_earlier'])}; mean earlier threads {sum(out['n_earlier']) / n:.2f}", flush=True)


if __name__ == "__main__":
    main()
