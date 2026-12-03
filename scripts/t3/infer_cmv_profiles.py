"""T3 for CMV posters: a profile for the author of every CMV post of the common format, with the trained T3 model.

The T3 model (scripts/t3/train.py) was trained on DDO users: it reads what a user wrote and predicts
six stance labels. The proposal applies it "to CMV posters' posts and posting history". This script does
that for the posts of `cmv_common` (RQ2, scripts/t1_t2/build_common.py), whose author is the listener
there. One row per post (config `cmv_profiles_inferred`):

    post_id                the CMV post
    <label column>         the predicted class, with the model's class names (one column per label)
    <label column>_probs   the model's probability of each class
    tokens                 how many tokens the model read
    n_history              how many earlier items of the author were in the document

The document of a post, both parts from config `cmv_thread_history`: the post itself (title and body),
then what its author wrote on CMV before it (comments in other threads, replies in their own earlier
threads, earlier posts), in a seeded random order as in T3 training, cut to the model's token limit. A
post without earlier writing gets its profile from the post alone. A post that the config does not hold
gets no row, so its author has no profile.

Why not the post text of config `cmv`: it is the post as crawled, and about a third of those hold notes
the author added after the discussion ("Edit: ...", some naming the delta they awarded), which would
put the outcome into the profile. `cmv_thread_history` stores the post without most of them. Nothing
the author wrote in the discussion of the post itself is read.

Nobody reports these labels on CMV, so the predictions cannot be scored there. The summary says how they
spread over the classes. The table holds guessed stances of Reddit users (among others on religion and
politics): keep it in the private dataset repo. The author's name is not written.

Usage (from the repository root):
    python scripts/t3/infer_cmv_profiles.py --smoke --cpu --model <path of a trained T3 model>
On Gilbreth:
    sbatch -A <account> jobs/train.sub t3_cmv_profiles_infer --bf16 --push
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Value, load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines import SPLITS  # noqa: E402
from infer_profiles import HUB_REVISION, label_columns, predict  # noqa: E402
from train import CHARS_PER_TOKEN, HF_TOKEN, MAX_LENGTH, MODEL_NAME, MODEL_REPO, SMOKE_USERS, user_document  # noqa: E402

RUN_NAME = "t3_cmv_profiles_infer"  # outputs/<RUN_NAME>/ and the name for jobs/train.sub
HUB_CONFIG = "cmv_profiles_inferred"
# cmv_thread_history writes the author's earlier items in front of the post: "[comment] ...", blank line,
# "[reply in own thread] ...", ..., then SEPARATOR and the post; NO_HISTORY where there is none.
SEPARATOR = "[SEP]"
NO_HISTORY = "[no history]"
ITEM_START = re.compile(r"(?:^|\n\n)\[(?:comment|reply in own thread|post)\] ")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Predict a profile for the author of every CMV post of the common format.")
    ap.add_argument("--dataset-repo", default="nlp-final-project11/persuasion-datasets")
    ap.add_argument("--posts-config", default="cmv_common", help="the posts that get a profile, with their split (default: %(default)s)")
    ap.add_argument("--posts-revision", default="rq2", help="branch that holds --posts-config (default: %(default)s)")
    ap.add_argument("--history-config", default="cmv_thread_history",
                    help="the author's earlier CMV writing and then the post, in `original` (default: %(default)s)")
    ap.add_argument("--dataset-revision", default="main", help="branch that holds --history-config (default: %(default)s)")
    ap.add_argument("--model", default=MODEL_REPO, help="trained T3 model: a path or a Hub repo (default: %(default)s)")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH, help="tokens read per post; use the training value (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=42, help="order of the earlier items (default: %(default)s)")
    ap.add_argument("--batch-size", type=int, default=8, help="posts per batch (default: %(default)s)")
    ap.add_argument("--push", action="store_true",
                    help=f"upload the table as config {HUB_CONFIG} to branch --hub-revision of the dataset repo")
    ap.add_argument("--hub-revision", default=HUB_REVISION, help="branch that --push uploads to (default: %(default)s)")
    ap.add_argument("--smoke", action="store_true", help="tiny/fast pipeline check; never pushes")
    ap.add_argument("--bf16", action="store_true", help="run the model with bf16 mixed precision, as in a --bf16 training run")
    ap.add_argument("--cpu", action="store_true", help="do not use a GPU (local checks only)")
    return ap.parse_args()


def model_classes(model: AutoModelForSequenceClassification, source: str) -> Dict[str, List[str]]:
    """Label column -> class names, read from the model's outputs ("<label column>=<class>", as
    scripts/t3/train.py names them)."""
    classes: Dict[str, List[str]] = {}
    for i in range(model.config.num_labels):
        column, sep, name = model.config.id2label[i].partition("=")
        if not sep:
            raise SystemExit(f"{source} is not a T3 model: its output {i} is named {model.config.id2label[i]!r}")
        classes.setdefault(column, []).append(name)
    return classes


def post_and_history(original: str) -> Tuple[str, List[str]]:
    """A row of the history config as the post and the author's earlier items, without their markers."""
    history, separator, post = original.rpartition(SEPARATOR)
    if not separator:
        raise SystemExit(f"a row of the history config has no {SEPARATOR}, so its post cannot be told from the history")
    items = [] if history.strip() in ("", NO_HISTORY) else [item.strip() for item in ITEM_START.split(history) if item.strip()]
    return post.strip(), items


def load_posts(repo: str, config: str, revision: str) -> Dict[str, str]:
    """post id -> split, for every post of the common format."""
    ds = load_dataset(repo, config, revision=revision, columns=["post_id"], streaming=True, token=HF_TOKEN)
    return {row["post_id"]: split for split in SPLITS for row in ds[split]}


def load_originals(repo: str, config: str, revision: str, wanted: Dict[str, str]) -> Dict[str, str]:
    """post id -> `original` of a config with one or more rows per post, for the wanted posts."""
    ds = load_dataset(repo, config, revision=revision, columns=["post_id", "original"], streaming=True, token=HF_TOKEN)
    out: Dict[str, str] = {}
    for split in ds.values():
        for row in split:
            if row["post_id"] in wanted:
                out.setdefault(row["post_id"], row["original"])
    return out


def documents(posts: Dict[str, str], originals: Dict[str, str], seed: int, max_chars: int) -> Tuple[List[str], List[str], List[int]]:
    """Post ids, their documents and their numbers of earlier items, for the posts the history config
    holds. The post comes first, so it is always read; the earlier items follow in the order of
    scripts/t3/train.py (random, fixed by seed and post)."""
    ids, docs, counts = [], [], []
    for post in posts:
        if post not in originals:
            continue
        text, items = post_and_history(originals[post])
        earlier = user_document(items, post, seed, max_chars) if items else ""
        ids.append(post)
        docs.append(f"{text}\n\n{earlier}" if earlier else text)
        counts.append(len(items))
    return ids, docs, counts


def main() -> None:
    args = parse_args()
    max_length = 256 if args.smoke else args.max_length
    posts = load_posts(args.dataset_repo, args.posts_config, args.posts_revision)
    if args.smoke:  # the first few posts of every split
        few: Dict[str, str] = {}
        for post, split in posts.items():
            if sum(s == split for s in few.values()) < SMOKE_USERS:
                few[post] = split
        posts = few
    originals = load_originals(args.dataset_repo, args.history_config, args.dataset_revision, posts)
    ids, docs, n_history = documents(posts, originals, args.seed, max_length * CHARS_PER_TOKEN)
    print(f"[POSTS] {len(posts)} posts in {args.posts_config}; {len(ids)} are in {args.history_config} and get a profile; "
          f"{sum(n > 0 for n in n_history)} of them have earlier writing of the author")

    model = AutoModelForSequenceClassification.from_pretrained(args.model, token=HF_TOKEN)
    class_names = model_classes(model, args.model)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[MODEL] {args.model} on {device.type}, {'bf16 mixed precision' if use_bf16 else 'fp32'}, {max_length} tokens per post")
    logits, tokens = predict(model, tok, docs, max_length, args.batch_size, device, use_bf16)

    predicted, predicted_features = label_columns(logits, class_names)
    table = Dataset.from_dict({"post_id": ids, **predicted, "tokens": tokens.tolist(), "n_history": n_history},
                              features=Features({"post_id": Value("string"), **predicted_features,
                                                 "tokens": Value("int32"), "n_history": Value("int32")}))
    splits = DatasetDict({split: table.select([i for i, post in enumerate(ids) if posts[post] == split]) for split in SPLITS})

    with_history = np.array(n_history) > 0
    summary = {}
    print("\n=== predicted classes (share of posts; nobody reports these labels on CMV, so there is no score) ===")
    for column, classes in class_names.items():
        values = np.array(predicted[column])
        summary[column] = {name: {"all": float((values == k).mean()),
                                  "with_earlier_writing": float((values[with_history] == k).mean()) if with_history.any() else None,
                                  "post_only": float((values[~with_history] == k).mean()) if (~with_history).any() else None}
                           for k, name in enumerate(classes)}
        print(f"  {column}: " + ", ".join(f"{name} {share['all']:.1%}" for name, share in summary[column].items()))
    print(f"  tokens read: median {np.median(tokens):.0f}, {np.mean(tokens >= max_length):.1%} of the posts cut at {max_length}")

    outputdir = f"outputs/{RUN_NAME}" + ("-smoke" if args.smoke else "")
    os.makedirs(outputdir, exist_ok=True)
    for split in SPLITS:
        splits[split].to_parquet(f"{outputdir}/{split}.parquet")
    with open(f"{outputdir}/summary.json", "w") as fh:
        json.dump({"dataset": {"repo": args.dataset_repo, "posts": [args.posts_config, args.posts_revision],
                               "history": [args.history_config, args.dataset_revision]},
                   "model": args.model, "options": {"max_length": max_length, "seed": args.seed, "bf16": use_bf16, "smoke": args.smoke},
                   "posts": {split: len(splits[split]) for split in SPLITS}, "posts_without_a_profile": len(posts) - len(ids),
                   "posts_with_earlier_writing": int(with_history.sum()),
                   "tokens": {"median": float(np.median(tokens)), "cut_at_limit": float(np.mean(tokens >= max_length))},
                   "predicted_class_shares": summary}, fh, indent=2)
    print(f"\nWrote {outputdir}/train.parquet, validation.parquet, test.parquet and summary.json: "
          + ", ".join(f"{split} {len(splits[split])}" for split in SPLITS) + " posts")

    if args.push and not args.smoke:
        HfApi().create_branch(args.dataset_repo, repo_type="dataset", branch=args.hub_revision, exist_ok=True, token=HF_TOKEN)
        splits.push_to_hub(args.dataset_repo, config_name=HUB_CONFIG, revision=args.hub_revision, private=True, token=HF_TOKEN)
        print(f"Pushed config {HUB_CONFIG} -> https://huggingface.co/datasets/{args.dataset_repo} (branch {args.hub_revision}, private)")


if __name__ == "__main__":
    main()
