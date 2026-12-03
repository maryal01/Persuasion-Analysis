"""Export (post_id, author, created_utc, label, header counts) of the curated validation and test rows to a small JSON file.
Usage: python -I export_rows.py <val.parquet> <test.parquet> <out.json>"""
import sys, re, json
import pyarrow.parquet as pq
rows = []
for split, path in (("val", sys.argv[1]), ("test", sys.argv[2])):
    d = pq.read_table(path).to_pydict()
    for i in range(len(d["post_id"])):
        m = re.search(r"Earlier posts: (\d+)\. Deltas they awarded before: (\d+) \((\d+) in their own posts\)", d["original"][i])
        rows.append({"split": split, "post_id": d["post_id"][i], "author": d["author"][i], "created_utc": int(d["created_utc"][i]),
                     "label": int(d["label"][i]), "earlier_posts": int(m[1]), "header_total": int(m[2]), "header_own": int(m[3])})
json.dump(rows, open(sys.argv[3], "w"))
print(len(rows), "rows;", len({r["author"] for r in rows}), "authors; created_utc sample", rows[0]["created_utc"])
