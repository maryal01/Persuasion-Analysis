"""Collect, for a set of authors, every delta they awarded in Webis-CMV-20 threads and when, to check the
"Deltas they awarded before" number in the `curated` Hub configs.

A delta is awarded when DeltaBot replies "Confirmed: ..." to a comment written by user U. The award time is the
created_utc of that parent comment (the comment containing the delta). `own` means U is the OP of the thread.
Streams threads.jsonl.bz2 once; keeps only the authors listed in the rows file.

Usage: python -I award_times.py <threads.jsonl.bz2> <curated_rows.json> <out.json>
"""
import bz2
import json
import sys
from collections import defaultdict


def walk(comments, parent=None):
    for comment in comments or []:
        yield comment, parent
        yield from walk(comment.get("children"), comment)


def main(threads_path: str, rows_path: str, out_path: str) -> None:
    authors = {row["author"] for row in json.load(open(rows_path))}
    awards = defaultdict(list)   # author -> [[award_time, own_thread(0/1), thread_id, thread_created]]
    n_threads = 0
    with bz2.open(threads_path, "rt") as handle:
        for line in handle:
            post = json.loads(line)
            n_threads += 1
            op = post.get("author")
            thread_id = post.get("name") or ("t3_" + str(post.get("id")))
            thread_created = int(post["created_utc"])
            for comment, parent in walk(post.get("comments")):
                if (comment.get("author") == "DeltaBot" and (comment.get("body") or "").startswith("Confirmed")
                        and parent is not None and parent.get("author") in authors):
                    awards[parent["author"]].append([int(parent["created_utc"]), int(parent.get("author") == op), thread_id, thread_created])
            if n_threads % 5000 == 0:
                print(n_threads, "threads", flush=True)
    json.dump(awards, open(out_path, "w"))
    print("done:", n_threads, "threads;", sum(len(v) for v in awards.values()), "awards for", len(awards), "of", len(authors), "authors", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
