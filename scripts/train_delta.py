"""Fine-tune ModernBERT on a persuasion dataset config of the Hub (T1, T2, RQ2, the CMV thread configs).

Rows are (original, reply, label); configs with pair_id (T1 `cmv`, the vote and case pairs) also report
pairwise accuracy, and --pairwise trains on the pairs themselves. Every run writes outputs/<run>/ (its name
says which options differ from the defaults; see run_name) with the final model, the test metrics and the
validation and test predictions.

Usage (on Gilbreth through jobs/train.sub; --smoke for a 4-step check):
  python scripts/train_delta.py --dataset-config ddo_switch --audience self --bf16 --push
  python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --bf16 --save-scores
  python scripts/train_delta.py --dataset-config cmv --dataset-dir data --pairwise --smoke  # create_dataset.py --save-dir data
  python scripts/train_delta.py --dataset-config cmv --pairwise --max-length 8192 --bf16 \
      --init-from nlp-final-project11/nlp-project-modernbert@cmv_vote_pairs_length_matched-pairwise-rev0de2ac2
  python scripts/train_delta.py --dataset-config cmv_thread_matched --dataset-revision 511ad194da7a68e25f29ee2e6407842292435107 \
      --max-length 8192 --truncation-side left --bf16 --seed 43 --save-scores --push-branch
"""
import argparse
import glob
import json
import os
import re
import shutil
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from huggingface_hub import HfApi
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common.audience import AUDIENCE_SOURCES, add_post_ids, add_profiles
from common.environment import require_project_environment
from common.splits import SPLIT_KINDS, temporal_split
from common.voter_record import RECORD_KINDS, add_records

DATASET_REPO = "nlp-final-project11/persuasion-datasets"
# Hub branch main holds the current cmv split (by OP) and the same ddo, ddo_switch and ddo_undecided files as
# branch t1-t2, whose cmv is the earlier split by post. Configs built later sit on other branches or commits.
DATASET_REVISION = "main"
MODEL_NAME = "answerdotai/ModernBERT-base"
# --push: a private repo {MODEL_REPO}-<run>; --push-branch: branch <run> of this public repo
MODEL_REPO = "nlp-final-project11/nlp-project-modernbert"
MAX_LENGTH = 4096
EFFECTIVE_BATCH = 32  # rows (pairs with --pairwise) per optimizer step over all GPUs; gradient accumulation makes up the rest
BATCH_SIZE = 4  # default rows (pairs) per GPU per forward pass (--batch-size)
EPOCHS = 3
LR = 2e-5
SAVE_STEPS = 500  # eval + checkpoint interval; bounds the work lost when a job hits its time limit
DEFAULT_SEED = 42  # the seed of the first runs; a run with this seed has no -seed<N> in its name
ID_COLUMNS = ("post_id", "pair_id")  # written next to each score by --save-scores, to line rows up later
COMMIT = re.compile(r"[0-9a-f]{7,40}")  # a --dataset-revision that names a commit rather than a branch

HF_TOKEN = os.environ.get("HF_TOKEN")

def parse_args():
    ap = argparse.ArgumentParser(description="Fine-tune ModernBERT on a persuasion dataset.")
    ap.add_argument("--dataset-config", default = "cmv",
                    help="dataset config/subset name (cmv, cmv_thread_matched, ddo_switch, ddo_undecided, ...)")
    ap.add_argument("--dataset-revision", default=DATASET_REVISION,
                    help="branch or commit of the dataset repo to load, e.g. t1-t2, rq2 or an older build of a "
                         "config; a run on a commit has -rev<first 7 characters> after the config in its name "
                         "(default: %(default)s)")
    ap.add_argument("--push", action="store_true",
                    help=f"push the model to a private repo, {MODEL_REPO}-<run> (the Trainer uploads at every checkpoint)")
    ap.add_argument("--push-branch", action="store_true",
                    help=f"upload the final model once, when training ends, to branch <run> of the public repo "
                         f"{MODEL_REPO}, with its metrics (and scores, with --save-scores); load it as "
                         f"{MODEL_REPO}@<run>. With --eval-only, only the metrics and scores are uploaded. "
                         "Prediction files are never uploaded (they can hold voter names)")
    ap.add_argument("--smoke", action="store_true", help="tiny/fast pipeline check")
    ap.add_argument("--bf16", action="store_true", help="train with bf16 mixed precision (default: fp32, as the T1 baseline)")
    ap.add_argument("--freeze", action="store_true", help="freeze the encoder, train only the classifier head (cheap, lower accuracy)")
    ap.add_argument("--dataset-dir", default=None,
                    help="load the config from <dataset-dir>/<config>, as saved by create_dataset.py --save-dir, "
                         "instead of the Hub (no dataset access needed; --dataset-revision is then unused)")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH,
                    help="tokens read per input; a longer debate is cut at its end (default: %(default)s; "
                         "ModernBERT reads up to 8192). A run with another limit has -len<N> in its name, "
                         "before the seed")
    ap.add_argument("--truncation-side", choices=("right", "left"), default="right",
                    help="which end of an over-long text is cut; left keeps the end of the reply, "
                         "i.e. the latest comments of a cmv_thread discussion (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help="training seed: the classifier's start weights and the order of the training rows "
                         "(default: %(default)s). A run with another seed gets -seed<N> at the end of its name: "
                         "its own outputs/ folder and model repo")
    ap.add_argument("--split", choices=SPLIT_KINDS, default="random",
                    help="random = the split by debate that is stored on the Hub; temporal = train on debates "
                         "through 2015 and test on later ones (DDO configs only; the proposal's robustness check, "
                         "see scripts/common/splits.py). Such a run has -temporal after the config in its name "
                         "(default: %(default)s)")
    ap.add_argument("--audience", choices=AUDIENCE_SOURCES, default="none",
                    help="write the listener's profile in front of the arguments: self = the labels a DDO voter "
                         "reported (ddo_users); inferred = the labels the T3 model predicted from their text "
                         "(ddo_profiles_inferred; for the author of a CMV post in the common format, "
                         "cmv_profiles_inferred); filled = reported where known, predicted otherwise. CMV rows "
                         "take inferred only. Such a run is named <config>-audience-<source> (default: %(default)s)")
    ap.add_argument("--audience-revision", default="main",
                    help="branch of the dataset repo that holds the profile tables (default: %(default)s)")
    ap.add_argument("--eval-only", nargs="?", const="", metavar="MODEL",
                    help="skip training and score the test split with a trained model: a path, a Hub repo, or a "
                         "branch of one as <repo>@<branch>; without a value, the private repo --push writes for "
                         "this run. Name the outputs of a model trained on something else with --tag")
    ap.add_argument("--voter-record", choices=RECORD_KINDS, default="none",
                    help="write the voter's voting record in front of the debate (DDO configs only): how often their "
                         "votes in training debates ended in each class; all = every training debate except the "
                         "row's own, earlier = only debates from earlier years. Not in the project proposal: an "
                         "extension. Such a run has -record-<kind> in its name (default: %(default)s)")
    ap.add_argument("--shuffle-audience", action="store_true",
                    help="control, with --eval-only: every test voter gets another voter's profile and voting record")
    ap.add_argument("--init-from", metavar="MODEL",
                    help="start training from this fine-tuned model (a path, a Hub repo, or a branch of one as "
                         "<repo>@<branch>) instead of the pretrained encoder, e.g. a model trained on CMV before it "
                         "is trained on DDO, or a vote model before T1. It must have as many classes as the dataset; "
                         "its class i becomes the dataset's class i (vote pairs' 'higher' -> cmv's 'delta'). Such a "
                         "run has -init-<model name> in its name (the branch, for <repo>@<branch>), before the seed")
    ap.add_argument("--tag", metavar="TEXT",
                    help="appended to the run name as -<TEXT> (before the seed), to keep the outputs of this run apart "
                         "from another run of the same config, e.g. --eval-only with a model trained on another dataset")
    ap.add_argument("--pairwise", action="store_true",
                    help="train on pairs (configs with pair_id: cmv, the vote, case and discussion pairs): each step "
                         "scores both replies of a pair and the loss pushes the label-1 reply's score above the "
                         "other's; the best checkpoint is picked by validation pairwise accuracy. The run name "
                         "has -pairwise after the config")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                    help=f"rows per GPU per forward pass; gradient accumulation keeps {EFFECTIVE_BATCH} rows per "
                         "optimizer step for any batch size and GPU count (default: %(default)s)")
    ap.add_argument("--epochs", type=float, default=EPOCHS, help="passes over the training split (default: %(default)s)")
    ap.add_argument("--early-stopping", type=int, default=0, metavar="EVALS",
                    help="stop once the validation metric (AUROC; macro-F1 for 3 classes; pairwise accuracy with "
                         f"--pairwise) has not improved for this many evaluations, {SAVE_STEPS} steps apart; "
                         "0 trains every epoch (default: %(default)s)")
    ap.add_argument("--gradient-checkpointing", action="store_true",
                    help="recompute activations in the backward pass: less GPU memory, about 30%% slower")
    ap.add_argument("--save-scores", action="store_true",
                    help="also write each validation and test row's score (logit 1 - logit 0) with its label and ids "
                         "to outputs/<run>/scores-<split>.jsonl, for scripts/combine_scores.py and "
                         "scripts/vote_runs_report.py (uploaded with --push-branch)")
    ap.add_argument("--print-output-dir", action="store_true",
                    help="print the run's output folder and exit (jobs/train.sub keeps its DONE/FAILED markers there)")
    args = ap.parse_args()
    if args.shuffle_audience and (args.eval_only is None or (args.audience == "none" and args.voter_record == "none")):
        ap.error("--shuffle-audience needs --eval-only and --audience or --voter-record")
    if args.init_from and args.eval_only is not None:
        ap.error("--init-from starts a training run; with --eval-only name the model to score after --eval-only")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        ap.error("--tag may hold letters, digits, '_', '.' and '-' only")
    if args.push and args.push_branch:
        ap.error("--push and --push-branch upload to different places; pick one")
    if args.push_branch and args.eval_only and not args.tag:
        ap.error("--push-branch with --eval-only MODEL needs a --tag, or the metrics land on the branch of the "
                 "run that trained on this config")
    return args

def load_config(config, revision=DATASET_REVISION, dataset_dir=None):
    """A dataset config, from <dataset_dir>/<config> (create_dataset.py --save-dir) or else from the Hub repo at
    `revision`; returns (DatasetDict, a description of where it came from)."""
    if dataset_dir:
        path = os.path.join(dataset_dir, config)
        if not os.path.isdir(path):
            raise SystemExit(f"{path} does not exist; build it with: python scripts/create_dataset.py "
                             f"--sources <source> --save-dir {dataset_dir}")
        return load_from_disk(path), path
    return load_dataset(DATASET_REPO, config, revision=revision, token=HF_TOKEN), f"{DATASET_REPO} at revision {revision}"

def split_model_ref(ref):
    """'<repo>@<branch>' -> (repo, branch); a local folder or plain repo -> (ref, None)."""
    if "@" in ref and not os.path.exists(ref):
        repo, branch = ref.rsplit("@", 1)
        return repo, branch
    return ref, None

def model_name(model):
    """Short name of a fine-tuned model for a run name: the branch of <repo>@<branch>, or else the last part
    of its path or repo, without the prefix of this project's model repos."""
    repo, branch = split_model_ref(model)
    if branch:
        return branch
    name = os.path.basename(repo.rstrip("/"))
    prefix = os.path.basename(MODEL_REPO) + "-"
    return name[len(prefix):] if name.startswith(prefix) else name

def run_name(args):
    """Name of the run's outputs/ folder and model repo (or branch): the config, then a part for every option
    that changes what is trained, so that such a run never resumes from or overwrites another one."""
    return (args.dataset_config
            + ("-pairwise" if args.pairwise else "")
            + (f"-rev{args.dataset_revision[:7]}" if COMMIT.fullmatch(args.dataset_revision) else "")
            + ("" if args.split == "random" else f"-{args.split}")
            + ("" if args.audience == "none" else f"-audience-{args.audience}")
            + ("" if args.voter_record == "none" else f"-record-{args.voter_record}")
            + ("" if args.max_length == MAX_LENGTH else f"-len{args.max_length}")
            + (f"-init-{model_name(args.init_from)}" if args.init_from else "")
            + (f"-{args.tag}" if args.tag else "")
            + ("" if args.seed == DEFAULT_SEED else f"-seed{args.seed}"))

def push_branch(outputdir, branch, what, only=None):
    """One commit of outputdir to branch <branch> of MODEL_REPO: everything but checkpoints, job markers and
    prediction files (a trained model, its metrics and scores), or only the files matching `only`."""
    api = HfApi(token=HF_TOKEN)
    api.create_branch(MODEL_REPO, branch=branch, exist_ok=True)
    api.upload_folder(folder_path=outputdir, repo_id=MODEL_REPO, revision=branch, allow_patterns=only,
                      ignore_patterns=["checkpoint-*", "checkpoint-*/**", "DONE", "FAILED", "runs/**", "predictions_*"],
                      commit_message=f"{branch}: {what}")
    print(f"\nPushed {what} -> https://huggingface.co/{MODEL_REPO}/tree/{branch}")

def binary_auroc(scores, labels):
    """Chance a random positive outscores a random negative (ties count half); nan if a class is absent."""
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    if not pos or not neg:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # 1-based ranks, averaged over ties
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

def per_class_scores(preds, labels, n_classes):
    """(precision, recall, F1) of every class; 0 where a class is never predicted or never present."""
    per_class = []
    for c in range(n_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        per_class.append((prec, rec, 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0))
    return per_class

def make_compute_metrics(pair_ids=None):
    """compute_metrics for the Trainer; with pair_ids (one per validation row, in order) it adds pairwise_acc
    when it scores the validation split."""
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits, labels = np.asarray(logits), np.asarray(labels)
        preds = logits.argmax(-1)
        per_class = per_class_scores(preds, labels, logits.shape[1])
        metrics = {"accuracy": float((preds == labels).mean()), "macro_f1": float(np.mean([f for _, _, f in per_class]))}
        if logits.shape[1] == 2:  # report the positive class (delta, switched)
            prec, rec, f1 = per_class[1]
            metrics.update(precision=prec, recall=rec, f1=f1, auroc=binary_auroc(logits[:, 1] - logits[:, 0], labels))
            if pair_ids is not None and len(pair_ids) == len(labels):
                metrics["pairwise_acc"] = pairwise_accuracy(logits[:, 1] - logits[:, 0], labels, pair_ids)
        return metrics
    return compute_metrics

def pairwise_accuracy(scores, labels, pair_ids, lengths=None):
    """T1: share of pairs whose label-1 reply (delta, higher) outscores the other one (ties count half).
    With lengths (words per row), only the pairs whose label-1 reply is the shorter one count: a model
    that just prefers longer replies gets those wrong, so it shows what the model reads past length."""
    pairs = defaultdict(dict)
    for i, (s, l, p) in enumerate(zip(scores, labels, pair_ids)):
        pairs[p][int(l)] = (s, lengths[i] if lengths is not None else 0)
    wins = [float(d[1][0] > d[0][0]) + 0.5 * float(d[1][0] == d[0][0]) for d in pairs.values()
            if len(d) == 2 and (lengths is None or d[1][1] < d[0][1])]
    return float(np.mean(wins)) if wins else float("nan")

def to_pairs(rows):
    """Rows of a pairs config (two per pair_id with the same original, labels 1 and 0) -> one example per
    pair: original, higher (the label-1 reply) and lower. A pair missing a row is left out."""
    by_pair = defaultdict(dict)
    for original, reply, label, pair_id in zip(rows["original"], rows["reply"], rows["labels"], rows["pair_id"]):
        by_pair[pair_id][label] = (original, reply)
    pairs = [d for d in by_pair.values() if len(d) == 2]
    return Dataset.from_dict({"original": [d[1][0] for d in pairs], "higher": [d[1][1] for d in pairs],
                              "lower": [d[0][1] for d in pairs]})

class PairCollator:
    """Pads a batch of pairs into one batch of sequences: the pairs' higher replies, then their lower ones.
    Evaluation batches are rows with labels (the Trainer uses one collator for both) and are padded as rows."""
    def __init__(self, tok):
        self.tok = tok
        self.rows = DataCollatorWithPadding(tokenizer=tok)

    def __call__(self, features):
        if "input_ids_hi" not in features[0]:
            return self.rows(features)
        rows = [{"input_ids": p[f"input_ids_{side}"], "attention_mask": p[f"attention_mask_{side}"]}
                for side in ("hi", "lo") for p in features]
        return self.tok.pad(rows, return_tensors="pt")

class PairwiseTrainer(Trainer):
    """Trains with a pairwise (Bradley-Terry) loss, -log sigmoid(score(higher) - score(lower)), as reward
    models are trained: only which reply of a pair scores higher matters, so a reply can win one pair and
    lose another. A reply's score is logit[1] - logit[0], the score the test ranks by. Evaluation batches
    are single rows with labels and get plain cross-entropy, so validation and test work as before."""
    loss_is_scaled_for_ga = False  # the pairwise loss is a per-batch mean: the Trainer divides it by the accumulation steps

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "labels" in inputs:  # evaluation rows
            outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
            loss = F.cross_entropy(outputs.logits.float(), inputs["labels"])
            return (loss, outputs) if return_outputs else loss
        outputs = model(**inputs)  # PairCollator: the first half are the higher replies, the second half the lower ones
        score = (outputs.logits[:, 1] - outputs.logits[:, 0]).float()
        higher, lower = score.chunk(2)
        loss = -F.logsigmoid(higher - lower).mean()
        return (loss, outputs) if return_outputs else loss

def weighted_cross_entropy(weights):
    """Class-weighted loss for Trainer(compute_loss_func=...). The Trainer expects such a loss to be
    normalized over the whole accumulated batch, so sum it and divide by that batch's label count.
    """
    def loss_fn(outputs, labels, num_items_in_batch=None):
        logits = outputs.logits
        loss = F.cross_entropy(logits, labels, weight=weights.to(logits.device, logits.dtype), reduction="sum")
        return loss / (num_items_in_batch if num_items_in_batch is not None else labels.numel())
    return loss_fn

def write_scores(path, predictions, labels, ids):
    """One JSON line per row, in split order: row index, label, ids (post_id, pair_id) and the score
    (logit 1 - logit 0), or every logit for configs with more than two labels."""
    with open(path, "w") as fh:
        for i, (logits, label) in enumerate(zip(predictions, labels)):
            row = {"row": i, "label": int(label), **{c: values[i] for c, values in ids.items()}}
            if len(logits) == 2:
                row["score"] = float(logits[1] - logits[0])
            else:
                row["logits"] = [float(x) for x in logits]
            fh.write(json.dumps(row) + "\n")
    print(f"[SCORES] {path}")

def last_complete_checkpoint(outputdir):
    """Newest checkpoint-N in outputdir, or None. The Trainer writes trainer_state.json last,
    so a checkpoint cut off mid-save (e.g. by a Slurm time limit) lacks it and is skipped.
    """
    states = glob.glob(os.path.join(outputdir, "checkpoint-*", "trainer_state.json"))
    if not states:
        return None
    return max((os.path.dirname(s) for s in states), key=lambda d: int(d.rsplit("-", 1)[1]))

def class_names(config):
    return [config.id2label[i] for i in range(config.num_labels)]

def check_classes(model, model_labels, label_names, config):
    """A fine-tuned model must have as many classes as the dataset; class i keeps its meaning under the
    dataset's name (e.g. vote pairs' lower/higher -> cmv's nodelta/delta)."""
    if len(model_labels) != len(label_names):
        raise SystemExit(f"{model} predicts {model_labels}, but {config} has the classes {label_names}")
    if model_labels != label_names:
        print(f"[CLASSES] {model}: " + ", ".join(f"{a} -> {b}" for a, b in zip(model_labels, label_names)))

def main():
    require_project_environment()  # here, not on import, so scripts that only import helpers are not stopped
    args = parse_args()
    name = run_name(args)
    # smoke runs get their own dir so a real run never resumes from a smoke checkpoint
    outputdir = f"outputs/{name}" + ("-smoke" if args.smoke else "")
    if args.print_output_dir:
        print(outputdir)
        return
    model_repo = f"{MODEL_REPO}-{name}"
    evaluate_only = args.eval_only is not None

    n_gpus = int(os.environ.get("WORLD_SIZE", 1))  # set by torchrun, one process per GPU
    if not args.smoke and EFFECTIVE_BATCH % (args.batch_size * n_gpus):
        raise SystemExit(f"--batch-size {args.batch_size} x {n_gpus} GPUs does not divide {EFFECTIVE_BATCH}")
    epochs     = 1   if args.smoke else args.epochs
    max_steps  = 4   if args.smoke else -1
    batch_size = 1   if args.smoke else args.batch_size
    grad_accum = 1   if args.smoke else EFFECTIVE_BATCH // (args.batch_size * n_gpus)
    max_length = 256 if args.smoke else args.max_length
    save_steps = 2   if args.smoke else SAVE_STEPS
    unit = "pairs" if args.pairwise else "rows"
    print(f"[BATCH] {batch_size} per GPU x {n_gpus} GPUs x {grad_accum} accumulation = {batch_size * n_gpus * grad_accum} {unit} per step")

    ds, source = load_config(args.dataset_config, args.dataset_revision, args.dataset_dir)
    ds = ds.rename_column("label", "labels")
    print(f"[DATA] {args.dataset_config} from {source}: " + ", ".join(f"{k} {len(v)}" for k, v in ds.items()))
    if args.split == "temporal":  # before a smoke run picks its rows, so that it has rows in every part
        ds = temporal_split(ds)
    if args.smoke:
        ds = DatasetDict({k: v.select(range(32)) for k, v in ds.items()})
    if args.audience != "none":
        ds = add_post_ids(ds, DATASET_REPO, args.dataset_revision)  # joint_common: the CMV rows' post ids
        ds = add_profiles(ds, args.audience, args.shuffle_audience, revision=args.audience_revision)
    if args.voter_record != "none":  # after the profile, so the input is: resolution, side before, profile, record, debate
        ds = add_records(ds, args.voter_record, shuffle=args.shuffle_audience)

    label_names = ds["train"].features["labels"].names
    counts = np.bincount(list(ds["train"]["labels"]), minlength=len(label_names))
    # inverse-frequency weights, averaging 1 over the training set; all 1s for balanced configs
    class_weights = torch.tensor(counts.sum() / (len(label_names) * np.maximum(counts, 1)), dtype=torch.float32)
    print("[CLASSES] " + ", ".join(f"{n}={c} (weight {w:.2f})" for n, c, w in zip(label_names, counts, class_weights.tolist())))
    has_pairs = "pair_id" in ds["test"].column_names
    if args.pairwise and (not has_pairs or len(label_names) != 2):
        raise SystemExit(f"--pairwise needs a config with pair_id and two labels; {args.dataset_config} has neither or more labels")
    pair_ids = {k: v["pair_id"] if "pair_id" in v.column_names else None for k, v in ds.items()}
    test_words = [len(reply.split()) for reply in ds["test"]["reply"]]
    # cmv_vote_pairs_all: test accuracy is also reported per kind (votes, delta) and per level (top_level)
    test_groups = {c: ds["test"][c] for c in ("kind", "top_level") if c in ds["test"].column_names}

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
    tok.truncation_side = args.truncation_side

    def tokenize(batch):
        return tok(batch["original"], batch["reply"], truncation="longest_first", max_length=max_length)

    def tokenize_pairs(batch):
        higher = tok(batch["original"], batch["higher"], truncation="longest_first", max_length=max_length)
        lower = tok(batch["original"], batch["lower"], truncation="longest_first", max_length=max_length)
        return {"input_ids_hi": higher["input_ids"], "attention_mask_hi": higher["attention_mask"],
                "input_ids_lo": lower["input_ids"], "attention_mask_lo": lower["attention_mask"]}

    if args.pairwise:
        # training sees whole pairs; validation and test stay rows, scored one by one as in row training
        train_pairs = to_pairs(ds["train"])
        print(f"[PAIRWISE] {len(train_pairs)} training pairs from {len(ds['train'])} rows")
        train_set = train_pairs.map(tokenize_pairs, batched=True, remove_columns=["original", "higher", "lower"])
        ds = DatasetDict({k: v for k, v in ds.items() if k != "train"})
    ds = ds.map(tokenize, batched=True, remove_columns=["original", "reply"])
    # every column that is not model input (ids, voter, label), written next to the predictions below
    kept = [c for c in ds["test"].column_names if c not in tok.model_input_names]
    meta = {split: ds[split].select_columns(kept) for split in ("validation", "test")}
    if args.pairwise:
        # the Trainer keeps every column (the pairs' columns are not model inputs), so pass only model inputs
        ds = DatasetDict({k: v.select_columns([c for c in ("input_ids", "attention_mask", "labels") if c in v.column_names])
                          for k, v in ds.items()})
    else:
        train_set = ds["train"]

    if evaluate_only:
        source = args.eval_only or model_repo
        repo, revision = split_model_ref(source)
        model = AutoModelForSequenceClassification.from_pretrained(repo, revision=revision, token=HF_TOKEN)
        check_classes(source, class_names(model.config), label_names, args.dataset_config)
        print(f"[EVAL ONLY] scoring the test split with {source}; nothing is trained")
    else:
        # The classifier on top of the encoder starts from random weights, drawn here. The Trainer sets
        # the seed only when it is built, which is after this, so set it now.
        set_seed(args.seed)
        repo, revision = split_model_ref(args.init_from) if args.init_from else (MODEL_NAME, None)
        if args.init_from:  # a fine-tuned model: its classifier is kept
            start = AutoConfig.from_pretrained(repo, revision=revision, token=HF_TOKEN)
            check_classes(args.init_from, class_names(start), label_names, args.dataset_config)
            print(f"[INIT] training starts from {args.init_from}, not from {MODEL_NAME}")
        model = AutoModelForSequenceClassification.from_pretrained(
            repo, revision=revision, num_labels=len(label_names),
            id2label=dict(enumerate(label_names)),
            label2id={n: i for i, n in enumerate(label_names)},
            token=HF_TOKEN,
        )

    if args.freeze:
        for p in model.base_model.parameters():
            p.requires_grad = False
        print("[FREEZE] encoder frozen; training classifier head only")

    collator = DataCollatorWithPadding(tokenizer=tok)
    use_bf16 = args.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if args.bf16 and not use_bf16:
        print("[PRECISION] --bf16 requested but this GPU does not support it; using fp32")
    print(f"[PRECISION] {'bf16 mixed precision' if use_bf16 else 'fp32'}")
    targs = TrainingArguments(
        output_dir=outputdir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=LR,
        seed=args.seed,
        bf16=use_bf16,
        eval_strategy="steps",
        eval_steps=save_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=1,  # the newest checkpoint, plus the best one when it is older: at most 2 (about 1.8 GB each)
        logging_steps=25,
        load_best_model_at_end=not args.smoke,
        # AUROC ranks without a threshold; positive-class F1 rewards predicting that class often,
        # so on balanced cmv it preferred checkpoints that call most replies "delta"
        metric_for_best_model="pairwise_acc" if args.pairwise else "auroc" if len(label_names) == 2 else "macro_f1",
        remove_unused_columns=not args.pairwise,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to="none",
        push_to_hub=args.push and not args.smoke and not evaluate_only,
        hub_model_id=model_repo,
        hub_private_repo=True,  # only applies when the repo is created; change visibility on the Hub
        # no hub_token: it would be pickled into every checkpoint's training_args.bin and pushed
        # with the model; the Hub client reads HF_TOKEN from the environment instead
    )

    common = dict(
        model=model, args=targs, train_dataset=train_set, eval_dataset=ds["validation"],
        compute_metrics=make_compute_metrics(pair_ids["validation"]),
        # the best validation checkpoint is loaded at the end either way; this also stops training once
        # validation stops improving (smoke runs skip it: they keep no best checkpoint)
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping)]
                  if args.early_stopping and not args.smoke else None,
    )
    if args.pairwise:  # pairs are balanced by construction, so no class weights
        trainer = PairwiseTrainer(data_collator=PairCollator(tok), **common)
    else:
        trainer = Trainer(data_collator=collator, compute_loss_func=weighted_cross_entropy(class_weights), **common)

    if not evaluate_only:
        # Continue a run cut off by a time limit; delete outputs/<run> to start over.
        resume = None if args.smoke else last_complete_checkpoint(outputdir)
        if resume:
            print(f"[RESUME] continuing from {resume}")
        trainer.train(resume_from_checkpoint=resume)
        if torch.cuda.is_available():  # peak over this process, to size future runs
            print(f"[VRAM] peak allocated {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB")

    pred = trainer.predict(ds["test"])
    metrics = {k[5:]: v for k, v in pred.metrics.items() if k.startswith("test_")}
    if has_pairs:
        scores = pred.predictions[:, 1] - pred.predictions[:, 0]
        metrics["pairwise_acc"] = pairwise_accuracy(scores, pred.label_ids, pair_ids["test"])
        # pairs whose label-1 reply is the shorter one: below 0.5 means the model mostly ranks by length
        metrics["pairwise_acc_shorter_won"] = pairwise_accuracy(scores, pred.label_ids, pair_ids["test"], test_words)
        for column, values in test_groups.items():  # both rows of a pair share these
            for value in sorted(set(values)):
                keep = [i for i, v in enumerate(values) if v == value]
                metrics[f"pairwise_acc_{column}={value}"] = pairwise_accuracy(
                    scores[keep], pred.label_ids[keep], [pair_ids["test"][i] for i in keep])
    print("\n=== TEST METRICS ===")
    for metric, v in metrics.items():
        print(f"  {metric:10s}: {v:.4f}" if isinstance(v, float) else f"  {metric}: {v}")
    predicted = pred.predictions.argmax(-1)
    per_class = {}
    print("  per class (precision, recall, F1, test rows):")
    for label, (prec, rec, f1) in zip(label_names, per_class_scores(predicted, pred.label_ids, len(label_names))):
        per_class[label] = {"precision": prec, "recall": rec, "f1": f1, "rows": int((pred.label_ids == label_names.index(label)).sum())}
        print(f"    {label:10s}: {prec:.4f}  {rec:.4f}  {f1:.4f}  {per_class[label]['rows']}")
    validation = trainer.predict(ds["validation"])  # every GPU process predicts; one writes the files
    main_process = trainer.is_world_process_zero()

    # The model first: if writing the files below fails, a finished model is not lost.
    if evaluate_only or args.smoke:
        pass  # nothing to keep
    elif args.push:
        trainer.push_to_hub()
        print(f"\nPushed model -> https://huggingface.co/{model_repo} (private)")
    else:
        trainer.save_model(outputdir)
        tok.save_pretrained(outputdir)
        print(f"\nSaved model locally -> {outputdir}/" + ("" if args.push_branch else "  (add --push or --push-branch to upload)"))

    # Scores per row, for paired comparisons between models and for combining a model with other
    # features (scripts/t1_t2/compare_models.py): every column that is not model input (ids, voter, label)
    # plus the logits. The validation split is saved too, so that a combination can be fitted without the
    # test split. The shuffled-profile control gets its own files.
    if main_process:
        suffix = "_shuffled" if args.shuffle_audience else ""
        os.makedirs(outputdir, exist_ok=True)
        for split, p in (("test", pred), ("validation", validation)):
            meta[split].add_column("logits", p.predictions.tolist()).to_parquet(f"{outputdir}/predictions_{split}{suffix}.parquet")
        with open(f"{outputdir}/test_metrics{suffix}.json", "w") as fh:
            json.dump({"run": name, "dataset": {"config": args.dataset_config, "revision": args.dataset_revision}
                                  | ({"dir": args.dataset_dir} if args.dataset_dir else {}),
                       "split": args.split, "audience": args.audience, "voter_record": args.voter_record,
                       "shuffled_audience": args.shuffle_audience, "seed": args.seed,
                       "model": (args.eval_only or model_repo) if evaluate_only else (args.init_from or MODEL_NAME),
                       "tag": args.tag, "max_length": max_length,
                       "metrics": metrics, "per_class": per_class}, fh, indent=2)
        print(f"\nWrote {outputdir}/predictions_test{suffix}.parquet, predictions_validation{suffix}.parquet and test_metrics{suffix}.json")
        # the flat test metrics and, with --save-scores, one score per row: what --push-branch uploads
        with open(os.path.join(outputdir, "metrics-test.json"), "w") as fh:
            json.dump({k: float(v) if isinstance(v, (float, np.floating, int, np.integer)) else v
                       for k, v in metrics.items()}, fh, indent=2)
        if args.save_scores:
            for split, p in (("validation", validation), ("test", pred)):
                ids = {c: meta[split][c] for c in ID_COLUMNS if c in meta[split].column_names}
                write_scores(os.path.join(outputdir, f"scores-{split}.jsonl"), p.predictions, p.label_ids, ids)

    if args.push_branch and not args.smoke and main_process:
        if evaluate_only:
            push_branch(outputdir, name, "metrics and scores", only=["metrics-test.json", "test_metrics.json", "scores-*.jsonl"])
        else:
            push_branch(outputdir, name, "final model")
            print(f"(load with --init-from {MODEL_REPO}@{name})")
    # The final (best) model is now in outputdir itself (and on the Hub with --push or --push-branch); the
    # checkpoints were only for resuming, so free their space (one GPU process deletes them)
    if not evaluate_only and not args.smoke and main_process:
        for checkpoint in glob.glob(os.path.join(outputdir, "checkpoint-*")):
            shutil.rmtree(checkpoint)
        print(f"[CLEANUP] deleted the checkpoints in {outputdir}/")

if __name__ == "__main__":
    main()
