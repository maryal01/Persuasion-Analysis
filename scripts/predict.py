"""Score (original, reply) texts with a model trained by scripts/train_delta.py, loaded from the Hugging Face Hub
or a local folder. No training, and no dataset access unless you score a Hub dataset config.

Each input is two texts tokenized together, as in training: `original` (a CMV post's title and text, or a
debate's resolution and the voter's side) and `reply` (a reply, a thread or a debate). For each input the script
gives the probability of each class and the score that pairwise accuracy ranks by: the logit of the last class
minus the first (delta minus nodelta for T1). Given several replies to one post, the reply with the highest score
is the one the model finds most persuasive.

Models (--model):
  nlp-final-project11/nlp-project-modernbert@<branch>  the public repo, one model per branch, no token needed;
      e.g. T1 after vote pretraining: @cmv-pairwise-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2
  nlp-final-project11/nlp-project-modernbert-<run>      private repos of the org (export HF_TOKEN)
  outputs/<run>                                         a model trained here with train_delta.py

Usage:
  # which of two replies is more persuasive?
  python scripts/predict.py \\
      --model nlp-final-project11/nlp-project-modernbert@cmv-pairwise-from-cmv_vote_pairs_length_matched-pairwise-rev0de2ac2 \\
      --original "CMV: Remote work is better for most office jobs. ..." --reply "first reply" --reply "second reply"
  # a JSONL file with one {"original": ..., "reply": ...} per line (optional "pair_id", "label")
  python scripts/predict.py --model <model> --input pairs.jsonl --output scores.jsonl
  # a split of a dataset config, built locally (create_dataset.py --save-dir data) or from the Hub (needs access)
  python scripts/predict.py --model <model> --dataset-config cmv --dataset-dir data --split test --limit 200
With labels, the script also prints accuracy, AUROC (two classes) and, with pair_id, pairwise accuracy.
"""
import argparse
import json
import os
import sys

from common.environment import require_project_environment

require_project_environment()  # before the imports that fail, less clearly, in an older environment

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_delta import MODEL_NAME, binary_auroc, load_config, pairwise_accuracy, split_model_ref

PRINT_ROWS = 20  # print every input up to this many; more go to --output only


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--model", required=True,
                    help="<repo>@<branch>, a Hub repo, or a local folder with a model saved by train_delta.py")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--reply", action="append", help="a reply to --original; repeat to rank several")
    source.add_argument("--input", help="JSONL file, one object per line with 'original' and 'reply' "
                                        "(optional 'pair_id', and 'label' as a class name or index)")
    source.add_argument("--dataset-config", help="score a split of this dataset config, e.g. cmv or ddo_switch")
    ap.add_argument("--original", help="the text the replies answer (with --reply)")
    ap.add_argument("--dataset-dir", help="with --dataset-config: load <dataset-dir>/<config> "
                                          "(create_dataset.py --save-dir) instead of the Hub")
    ap.add_argument("--dataset-revision", default="main",
                    help="with --dataset-config from the Hub: branch or commit (default: %(default)s)")
    ap.add_argument("--split", default="test", help="with --dataset-config (default: %(default)s)")
    ap.add_argument("--limit", type=int, help="score only the first N inputs; a pair cut in two is left out of pairwise accuracy")
    ap.add_argument("--max-length", type=int, default=8192,
                    help="tokens per input: use what the model was trained with. 8,192 for every model on the "
                         "public repo; runs of the current train_delta.py without -len<N> in their name used "
                         "4,096 (default: %(default)s)")
    ap.add_argument("--truncation-side", choices=("right", "left"), default="right",
                    help="cut over-long inputs at the end (right) or the start (left); the cmv_thread models "
                         "were trained with left (default: %(default)s)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--output", help="write one JSON line per input to this file")
    args = ap.parse_args()
    if args.reply and not args.original:
        ap.error("--reply needs --original")
    return args


def read_inputs(args: argparse.Namespace) -> list[dict]:
    """The inputs as dicts with 'original' and 'reply', and 'pair_id' / 'label' where known."""
    if args.reply:
        rows = [{"original": args.original, "reply": reply} for reply in args.reply]
    elif args.input:
        with open(args.input) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        for i, row in enumerate(rows, 1):
            if "original" not in row or "reply" not in row:
                raise SystemExit(f"{args.input} line {i} has no 'original' or 'reply'")
    else:
        dsd, where = load_config(args.dataset_config, args.dataset_revision, args.dataset_dir)
        ds = dsd[args.split]
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        print(f"[DATA] {args.dataset_config} {args.split} from {where}: {len(ds)} rows")
        columns = [c for c in ("original", "reply", "label", "pair_id") if c in ds.column_names]
        rows = [dict(zip(columns, values)) for values in zip(*(ds[c] for c in columns))]
    return rows[:args.limit] if args.limit else rows  # (a dataset split is already cut)


def device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


@torch.no_grad()
def score(rows: list[dict], tok, model, args: argparse.Namespace, device: str) -> np.ndarray:
    """Logits, one row per input, in input order; inputs are batched by length to pad less."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["original"]) + len(rows[i]["reply"]))
    logits = np.zeros((len(rows), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), args.batch_size):
        batch = order[start:start + args.batch_size]
        enc = tok([rows[i]["original"] for i in batch], [rows[i]["reply"] for i in batch],
                  truncation="longest_first", max_length=args.max_length, padding=True, return_tensors="pt")
        out = model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu().numpy()
        logits[batch] = out
        print(f"\r[SCORE] {min(start + args.batch_size, len(order))}/{len(order)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return logits


def label_index(label, label2id: dict) -> int:
    """A label given as an index or a class name -> the class index."""
    if isinstance(label, str) and not label.isdigit():
        if label not in label2id:
            raise SystemExit(f"label {label!r} is not a class of this model ({', '.join(label2id)})")
        return label2id[label]
    return int(label)


def main() -> None:
    args = parse_args()
    rows = read_inputs(args)
    if not rows:
        raise SystemExit("no inputs")

    repo, revision = split_model_ref(args.model)
    token = os.environ.get("HF_TOKEN")
    device, dtype = device_and_dtype()
    try:
        tok = AutoTokenizer.from_pretrained(repo, revision=revision, token=token)
    except OSError:  # a model saved without its tokenizer: every model here uses ModernBERT-base's
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tok.truncation_side = args.truncation_side
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision, token=token, dtype=dtype)
    model.to(device).eval()
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    print(f"[MODEL] {args.model} on {device}; classes {', '.join(names)}; score = logit({names[-1]}) - logit({names[0]})")

    logits = score(rows, tok, model, args, device)
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    scores = logits[:, -1] - logits[:, 0]

    results = []
    for i, row in enumerate(rows):
        result = {"index": i, **{k: row[k] for k in ("pair_id", "label") if k in row},
                  "prediction": names[int(probs[i].argmax())],
                  "probabilities": {n: round(float(p), 4) for n, p in zip(names, probs[i])},
                  "score": round(float(scores[i]), 4)}
        results.append(result)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as fh:
            for result in results:
                fh.write(json.dumps(result) + "\n")
        print(f"[OUTPUT] {len(results)} lines -> {args.output}")

    if len(rows) <= PRINT_ROWS:
        ranks = {i: r for r, i in enumerate(np.argsort(-scores), 1)}
        for i, result in enumerate(results):
            text = " ".join(rows[i]["reply"].split())
            print(f"  reply {i + 1} (rank {ranks[i]}): score {result['score']:+.3f}, "
                  + ", ".join(f"P({n})={p:.3f}" for n, p in result["probabilities"].items())
                  + f"  | {text[:70]}{'...' if len(text) > 70 else ''}")
    elif not args.output:
        print(f"[NOTE] {len(rows)} inputs: pass --output to keep the scores of each")

    if all("label" in row for row in rows):
        labels = np.array([label_index(row["label"], model.config.label2id) for row in rows])
        print(f"[METRICS] accuracy {(probs.argmax(1) == labels).mean():.4f} on {len(rows)} inputs")
        if len(names) == 2:
            print(f"[METRICS] AUROC {binary_auroc(scores, labels):.4f}")
        if all("pair_id" in row for row in rows) and len(names) == 2:
            n_pairs = len({row["pair_id"] for row in rows})
            print(f"[METRICS] pairwise accuracy {pairwise_accuracy(scores, labels, [r['pair_id'] for r in rows]):.4f}"
                  f" on {n_pairs} pairs (complete pairs only)")


if __name__ == "__main__":
    main()
