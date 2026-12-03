import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import DatasetDict, load_dataset
from huggingface_hub import login
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common.audience import AUDIENCE_SOURCES, add_post_ids, add_profiles
from common.splits import SPLIT_KINDS, temporal_split
from common.voter_record import RECORD_KINDS, add_records

DATASET_REPO = "nlp-final-project11/persuasion-datasets"
DATASET_REVISION = "t1-t2"  # Hub branch holding the T1/T2 configs built by scripts/create_dataset.py
MODEL_NAME = "answerdotai/ModernBERT-base" 
MODEL_REPO = "nlp-final-project11/nlp-project-modernbert"  # pushed to {MODEL_REPO}-{config}
MAX_LENGTH = 4096
BATCH_SIZE = 4
GRAD_ACCUM = 8
EPOCHS = 3
LR = 2e-5
SAVE_STEPS = 500  # eval + checkpoint interval; bounds the work lost when a job hits its time limit
DEFAULT_SEED = 42  # the seed of the first runs; a run with this seed keeps the plain name <config>[-audience-<source>]

HF_TOKEN = os.environ.get("HF_TOKEN")

def parse_args():
    ap = argparse.ArgumentParser(description="Fine-tune ModernBERT on a persuasion dataset.")
    ap.add_argument("--dataset-config", default = "cmv", help="dataset config/subset name (cmv, ddo_switch, ddo_undecided); omit for default")
    ap.add_argument("--dataset-revision", default=DATASET_REVISION, help="branch of the dataset repo to load (default: %(default)s)")
    ap.add_argument("--push", action="store_true", help=f"push the model to a private repo, {MODEL_REPO}-<config>")
    ap.add_argument("--smoke", action="store_true", help="tiny/fast pipeline check")
    ap.add_argument("--bf16", action="store_true", help="train with bf16 mixed precision (default: fp32, as the T1 baseline)")
    ap.add_argument("--freeze", action="store_true", help="freeze the encoder, train only the classifier head (cheap, lower accuracy)")
    ap.add_argument("--max-length", type=int, default=MAX_LENGTH,
                    help="tokens read per input; a longer debate is cut at its end (default: %(default)s; "
                         "ModernBERT reads up to 8192). A run with another limit has -len<N> in its name, "
                         "before the seed")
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
                    help="skip training and score the test split with a trained model: a path or a Hub repo; "
                         "without a value, the repo this run pushes to")
    ap.add_argument("--voter-record", choices=RECORD_KINDS, default="none",
                    help="write the voter's voting record in front of the debate (DDO configs only): how often their "
                         "votes in training debates ended in each class; all = every training debate except the "
                         "row's own, earlier = only debates from earlier years. Not in the project proposal: an "
                         "extension. Such a run has -record-<kind> in its name (default: %(default)s)")
    ap.add_argument("--shuffle-audience", action="store_true",
                    help="control, with --eval-only: every test voter gets another voter's profile and voting record")
    ap.add_argument("--init-from", metavar="MODEL",
                    help="start training from this fine-tuned model (a path or a Hub repo) instead of the pretrained "
                         "encoder, e.g. a model trained on CMV before it is trained on DDO. Its classes must be the "
                         "dataset's. Such a run has -init-<model name> in its name, before the seed")
    ap.add_argument("--tag", metavar="TEXT",
                    help="appended to the run name as -<TEXT> (before the seed), to keep the outputs of this run apart "
                         "from another run of the same config, e.g. --eval-only with a model trained on another dataset")
    args = ap.parse_args()
    if args.shuffle_audience and (args.eval_only is None or (args.audience == "none" and args.voter_record == "none")):
        ap.error("--shuffle-audience needs --eval-only and --audience or --voter-record")
    if args.init_from and args.eval_only is not None:
        ap.error("--init-from starts a training run; with --eval-only name the model to score after --eval-only")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        ap.error("--tag may hold letters, digits, '_', '.' and '-' only")
    return args

def model_name(model):
    """Short name of a fine-tuned model for a run name: the last part of its path or repo, without the
    prefix of this project's model repos. jobs/train.sub derives the same name."""
    name = os.path.basename(model.rstrip("/"))
    prefix = os.path.basename(MODEL_REPO) + "-"
    return name[len(prefix):] if name.startswith(prefix) else name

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

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits, labels = np.asarray(logits), np.asarray(labels)
    preds = logits.argmax(-1)
    per_class = per_class_scores(preds, labels, logits.shape[1])
    metrics ={"accuracy": float((preds == labels).mean()), "macro_f1": float(np.mean([f for _, _, f in per_class]))}
    if logits.shape[1] == 2:  # report the positive class (delta, switched)
        prec, rec, f1 = per_class[1]
        metrics.update(precision=prec, recall=rec, f1=f1, auroc=binary_auroc(logits[:, 1] - logits[:, 0], labels))
    return metrics

def pairwise_accuracy(scores, labels, pair_ids):
    """T1: share of CMV pairs whose delta reply outscores its no-delta reply (ties count half)."""
    pairs = defaultdict(dict)
    for s, l, p in zip(scores, labels, pair_ids):
        pairs[p][int(l)] = s
    wins = [float(d[1] > d[0]) + 0.5 * float(d[1] == d[0]) for d in pairs.values() if len(d) == 2]
    return float(np.mean(wins)) if wins else float("nan")

def weighted_cross_entropy(weights):
    """Class-weighted loss for Trainer(compute_loss_func=...). The Trainer expects such a loss to be
    normalized over the whole accumulated batch, so sum it and divide by that batch's label count.
    """
    def loss_fn(outputs, labels, num_items_in_batch=None):
        logits = outputs.logits
        loss = F.cross_entropy(logits, labels, weight=weights.to(logits.device, logits.dtype), reduction="sum")
        return loss / (num_items_in_batch if num_items_in_batch is not None else labels.numel())
    return loss_fn

def last_complete_checkpoint(outputdir):
    """Newest checkpoint-N in outputdir, or None. The Trainer writes trainer_state.json last,
    so a checkpoint cut off mid-save (e.g. by a Slurm time limit) lacks it and is skipped.
    """
    states = glob.glob(os.path.join(outputdir, "checkpoint-*", "trainer_state.json"))
    if not states:
        return None
    return max((os.path.dirname(s) for s in states), key=lambda d: int(d.rsplit("-", 1)[1]))

def main():
    args = parse_args()
    login(token=HF_TOKEN)
    
    epochs     = 1   if args.smoke else EPOCHS
    max_steps  = 4   if args.smoke else -1
    batch_size = 1   if args.smoke else BATCH_SIZE
    grad_accum = 1   if args.smoke else GRAD_ACCUM
    max_length = 256 if args.smoke else args.max_length
    save_steps = 2   if args.smoke else SAVE_STEPS

    ds = load_dataset(DATASET_REPO, args.dataset_config, revision=args.dataset_revision, token=HF_TOKEN).rename_column("label", "labels")
    if args.split == "temporal":  # before a smoke run picks its rows, so that it has rows in every part
        ds = temporal_split(ds)
    if args.smoke:
        ds = DatasetDict({k: v.select(range(32)) for k, v in ds.items()})
    if args.audience != "none":
        ds = add_post_ids(ds, DATASET_REPO, args.dataset_revision)  # joint_common: the CMV rows' post ids
        ds = add_profiles(ds, args.audience, args.shuffle_audience, revision=args.audience_revision)
    if args.voter_record != "none":  # after the profile, so the input is: resolution, side before, profile, record, debate
        ds = add_records(ds, args.voter_record, shuffle=args.shuffle_audience)
    # a run with another split, a profile, a voting record, another token limit, another start model, a tag
    # or another seed keeps its own outputs and model repo; jobs/train.sub derives the same name
    run_name = (args.dataset_config + ("" if args.split == "random" else f"-{args.split}")
                + ("" if args.audience == "none" else f"-audience-{args.audience}")
                + ("" if args.voter_record == "none" else f"-record-{args.voter_record}")
                + ("" if args.max_length == MAX_LENGTH else f"-len{args.max_length}")
                + (f"-init-{model_name(args.init_from)}" if args.init_from else "")
                + (f"-{args.tag}" if args.tag else "")
                + ("" if args.seed == DEFAULT_SEED else f"-seed{args.seed}"))
    model_repo = f"{MODEL_REPO}-{run_name}"
    evaluate_only = args.eval_only is not None

    label_names = ds["train"].features["labels"].names
    counts = np.bincount(list(ds["train"]["labels"]), minlength=len(label_names))
    # inverse-frequency weights, averaging 1 over the training set; all 1s for balanced configs
    class_weights = torch.tensor(counts.sum() / (len(label_names) * np.maximum(counts, 1)), dtype=torch.float32)
    print("[CLASSES] " + ", ".join(f"{n}={c} (weight {w:.2f})" for n, c, w in zip(label_names, counts, class_weights.tolist())))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)

    def tokenize(batch):
        return tok(batch["original"], batch["reply"], truncation="longest_first", max_length=max_length)

    ds = ds.map(tokenize, batched=True, remove_columns=["original", "reply"])

    if evaluate_only:
        source = args.eval_only or model_repo
        model = AutoModelForSequenceClassification.from_pretrained(source, token=HF_TOKEN)
        model_labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if model_labels != label_names:
            raise SystemExit(f"{source} predicts {model_labels}, but {args.dataset_config} has the classes {label_names}")
        print(f"[EVAL ONLY] scoring the test split with {source}; nothing is trained or pushed")
    else:
        # The classifier on top of the encoder starts from random weights, drawn here. The Trainer sets
        # the seed only when it is built, which is after this, so set it now.
        set_seed(args.seed)
        if args.init_from:  # a fine-tuned model: its classifier is kept, so its classes must be this dataset's
            start = AutoConfig.from_pretrained(args.init_from, token=HF_TOKEN)
            start_labels = [start.id2label[i] for i in range(start.num_labels)]
            if start_labels != label_names:
                raise SystemExit(f"{args.init_from} predicts {start_labels}, but {args.dataset_config} has the classes {label_names}")
            print(f"[INIT] training starts from {args.init_from}, not from {MODEL_NAME}")
        model = AutoModelForSequenceClassification.from_pretrained(
            args.init_from or MODEL_NAME, num_labels=len(label_names),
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
    # smoke runs get their own dir so a real run never resumes from a smoke checkpoint
    outputdir = f"outputs/{run_name}" + ("-smoke" if args.smoke else "")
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
        save_total_limit=2,  # the best checkpoint is kept on top of this
        logging_steps=25,
        load_best_model_at_end=not args.smoke,
        # AUROC ranks without a threshold; positive-class F1 rewards predicting that class often,
        # so on balanced cmv it preferred checkpoints that call most replies "delta"
        metric_for_best_model="auroc" if len(label_names) == 2 else "macro_f1",
        report_to="none",
        push_to_hub=args.push and not args.smoke and not evaluate_only,
        hub_model_id=model_repo,
        hub_private_repo=True,  # only applies when the repo is created; change visibility on the Hub
        # no hub_token: it would be pickled into every checkpoint's training_args.bin and pushed
        # with the model; the Hub client reads HF_TOKEN from the environment instead
    )

    trainer = Trainer(
        model=model, args=targs,
        train_dataset=ds["train"], eval_dataset=ds["validation"],
        data_collator=collator, compute_metrics=compute_metrics,
        compute_loss_func=weighted_cross_entropy(class_weights),
    )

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
    if "pair_id" in ds["test"].column_names:
        scores = pred.predictions[:, 1] - pred.predictions[:, 0]
        metrics["pairwise_acc"] = pairwise_accuracy(scores, pred.label_ids, ds["test"]["pair_id"])
    print("\n=== TEST METRICS ===")
    for name, v in metrics.items():
        print(f"  {name:10s}: {v:.4f}" if isinstance(v, float) else f"  {name}: {v}")
    predicted = pred.predictions.argmax(-1)
    per_class = {}
    print("  per class (precision, recall, F1, test rows):")
    for name, (prec, rec, f1) in zip(label_names, per_class_scores(predicted, pred.label_ids, len(label_names))):
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "rows": int((pred.label_ids == label_names.index(name)).sum())}
        print(f"    {name:10s}: {prec:.4f}  {rec:.4f}  {f1:.4f}  {per_class[name]['rows']}")

    # The model first: if writing the files below fails, a finished model is not lost.
    if evaluate_only or args.smoke:
        pass  # nothing to keep
    elif args.push:
        trainer.push_to_hub()
        print(f"\nPushed model -> https://huggingface.co/{model_repo} (private)")
    else:
        trainer.save_model(outputdir)
        tok.save_pretrained(outputdir)
        print(f"\nSaved model locally -> {outputdir}/  (add --push to upload)")

    # Scores per row, for paired comparisons between models and for combining a model with other
    # features (scripts/t1_t2/compare_models.py): every column that is not model input (ids, voter, label)
    # plus the logits. The validation split is saved too, so that a combination can be fitted without the
    # test split. The shuffled-profile control gets its own files.
    suffix = "_shuffled" if args.shuffle_audience else ""
    os.makedirs(outputdir, exist_ok=True)
    kept = [c for c in ds["test"].column_names if c not in tok.model_input_names]
    for split, logits in (("test", pred.predictions), ("validation", trainer.predict(ds["validation"]).predictions)):
        ds[split].select_columns(kept).add_column("logits", logits.tolist()).to_parquet(f"{outputdir}/predictions_{split}{suffix}.parquet")
    with open(f"{outputdir}/test_metrics{suffix}.json", "w") as fh:
        json.dump({"run": run_name, "dataset": {"config": args.dataset_config, "revision": getattr(args, "dataset_revision", None)},
                   "split": args.split, "audience": args.audience, "voter_record": args.voter_record,
                   "shuffled_audience": args.shuffle_audience, "seed": args.seed,
                   "model": (args.eval_only or model_repo) if evaluate_only else (args.init_from or MODEL_NAME),
                   "tag": args.tag, "max_length": max_length,
                   "metrics": metrics, "per_class": per_class}, fh, indent=2)
    print(f"\nWrote {outputdir}/predictions_test{suffix}.parquet, predictions_validation{suffix}.parquet and test_metrics{suffix}.json")

if __name__ == "__main__":
    main()
