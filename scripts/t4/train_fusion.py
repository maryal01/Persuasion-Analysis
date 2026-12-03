"""T4: late fusion of debate text and voter information, instead of writing the voter into the text.

The voter's ideology and big-issues similarity are encoded apart from the debate and joined to the text
representation in front of the classifier, so they cannot get lost in a 4,096-token input. Variants
(`--variant`; the letters are the plan's experiment table, B and C are the runs of scripts/train_delta.py):

    user        A  MLP on the user features only
    late_mlp    D  ModernBERT(resolution, whole debate) + MLP(user features)
    late_bert   E  ModernBERT(resolution, whole debate) + a second ModernBERT on "Voter: X. Pro debater: Y. ..."
    pair        F  one ModernBERT with shared weights on (resolution, Pro turns) and (resolution, Con turns):
                   [h_pro; h_con; h_pro - h_con; h_user]
    --freeze    G  the encoder(s) frozen, embeddings computed once, only the head trained (with late_mlp or pair)

User features (built here from the dataset columns): one-hot ideology of voter, Pro and Con debater; whether
the voter matches Pro / Con; masked big-issues similarity to each (0 where missing) with a missing flag and the
number of shared issues. Pooling is the mean over tokens. The loss is class weighted as in train_delta.py;
the epoch with the best validation AUROC is the one whose test scores are reported.

Usage (from the repository root, HF_TOKEN set):
    python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant late_mlp --seed 42
    python scripts/t4/train_fusion.py --dataset-config ddo_winner_politics --variant pair --freeze
    python scripts/t4/train_fusion.py --smoke --dataset-config ddo_winner_politics --variant pair   # pipeline check
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_fusion import macro_f1  # noqa: E402  (the macro-F1 of scripts/train_delta.py)

DATASET_REPO = "nlp-final-project11/persuasion-datasets"
MODEL_NAME = "answerdotai/ModernBERT-base"
VARIANTS = ("user", "late_mlp", "late_bert", "pair")
HF_TOKEN = os.environ.get("HF_TOKEN")
TOTAL_ISSUES = 48
ENCODER_LR, HEAD_LR = 2e-5, 1e-3
EFFECTIVE_BATCH = 16  # rows per optimizer step when the encoder is trained


def user_features(rows: Dict[str, list], ideologies: List[str]) -> np.ndarray:
    """One row of numbers per vote, described in the module docstring."""
    index = {name: i for i, name in enumerate(ideologies)}

    def one_hot(name: str) -> List[float]:
        vector = [0.0] * len(ideologies)
        vector[index[name]] = 1.0
        return vector

    features = []
    for i in range(len(rows["label"])):
        voter, pro, con = rows["voter_ideology"][i], rows["pro_ideology"][i], rows["con_ideology"][i]
        sims = [rows["sim_pro"][i], rows["sim_con"][i]]
        features.append(one_hot(voter) + one_hot(pro) + one_hot(con)
                        + [float(voter == pro), float(voter == con)]
                        + [0.0 if s is None else s for s in sims] + [float(s is None) for s in sims]
                        + [rows["shared_pro"][i] / TOTAL_ISSUES, rows["shared_con"][i] / TOTAL_ISSUES])
    return np.array(features, dtype=np.float32)


def user_line(rows: Dict[str, list], i: int) -> str:
    return f"Voter: {rows['voter_ideology'][i]}. Pro debater: {rows['pro_ideology'][i]}. Con debater: {rows['con_ideology'][i]}."


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1)


class Encoder:
    """ModernBERT with mean pooling over pair inputs (first text, second text), tokenised on the fly."""

    def __init__(self, tokenizer, device: str, max_length: int, trainable: bool):
        self.tok, self.device, self.max_length = tokenizer, device, max_length
        self.model = AutoModel.from_pretrained(MODEL_NAME, token=HF_TOKEN).to(device)
        for p in self.model.parameters():
            p.requires_grad = trainable
        self.model.train(trainable)

    def embed(self, firsts: List[str], seconds: List[str]) -> torch.Tensor:
        batch = self.tok(firsts, seconds, truncation="longest_first" if self.max_length <= 128 else "only_second",
                         max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return mean_pool(hidden.float(), batch["attention_mask"])


class Head(nn.Module):
    """MLP over user features (or nothing) joined with the text representations, then a classifier."""

    def __init__(self, variant: str, hidden: int, user_dim: int):
        super().__init__()
        self.variant = variant
        self.user_mlp = nn.Sequential(nn.Linear(user_dim, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.GELU())
        joined = {"user": 64, "late_mlp": hidden + 64, "late_bert": 2 * hidden, "pair": 3 * hidden + 64,
                  "pair_text": 3 * hidden}[variant]  # pair_text: the Pro/Con text alone, used by scripts/t4/cv_frozen.py
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(joined, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 2))

    def forward(self, parts: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.variant == "user":
            joined = self.user_mlp(parts["user"])
        elif self.variant == "late_mlp":
            joined = torch.cat([parts["text"], self.user_mlp(parts["user"])], dim=-1)
        elif self.variant == "late_bert":
            joined = torch.cat([parts["text"], parts["user_text"]], dim=-1)
        elif self.variant == "pair_text":
            joined = torch.cat([parts["pro"], parts["con"], parts["pro"] - parts["con"]], dim=-1)
        else:
            joined = torch.cat([parts["pro"], parts["con"], parts["pro"] - parts["con"], self.user_mlp(parts["user"])], dim=-1)
        return self.classifier(joined)


def split_arrays(ds, ideologies: List[str]) -> dict:
    rows = {k: list(ds[k]) for k in ds.column_names if k not in ("original", "reply")}
    return {"rows": rows, "resolution": list(ds["original"]), "transcript": list(ds["reply"]),
            "user": torch.tensor(user_features(rows, ideologies)), "labels": torch.tensor(rows["label"]),
            "user_line": [user_line(rows, i) for i in range(len(rows["label"]))]}


def compute_parts(variant: str, enc: Dict[str, Optional[Encoder]], data: dict, idx: List[int], device: str,
                  cache: Optional[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """The inputs of the head for the rows `idx`: from the cache of frozen embeddings if there is one."""
    parts = {"user": data["user"][idx].to(device)}
    if variant == "user":
        return parts
    if cache is not None:
        return {**parts, **{name: tensor[idx].to(device) for name, tensor in cache.items()}}
    res = [data["resolution"][i] for i in idx]
    if variant in ("late_mlp", "late_bert"):
        parts["text"] = enc["text"].embed(res, [data["transcript"][i] for i in idx])
    if variant == "late_bert":
        parts["user_text"] = enc["user"].embed([data["user_line"][i] for i in idx], [""] * len(idx))
    if variant == "pair":
        parts["pro"] = enc["text"].embed(res, [data["rows"]["pro_text"][i] for i in idx])
        parts["con"] = enc["text"].embed(res, [data["rows"]["con_text"][i] for i in idx])
    return parts


def frozen_cache(variant: str, enc: dict, data: dict, device: str, batch: int = 8) -> Dict[str, torch.Tensor]:
    """Embeddings of a split from the frozen encoder, computed once (rows of one debate share their text)."""
    names = {"late_mlp": ["text"], "pair": ["pro", "con"]}[variant]
    cache = {}
    with torch.no_grad():
        for name in names:
            chunks = []
            for start in range(0, len(data["labels"]), batch):
                idx = list(range(start, min(start + batch, len(data["labels"]))))
                sub = compute_parts(variant, enc, data, idx, device, None)
                chunks.append(sub[name].cpu())
            cache[name] = torch.cat(chunks)
    return cache


def predict(head: Head, variant: str, enc: dict, data: dict, device: str, cache, finetune: bool) -> np.ndarray:
    head.eval()
    for e in enc.values():
        if e is not None:
            e.model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(data["labels"]), 8):
            idx = list(range(start, min(start + 8, len(data["labels"]))))
            logits.append(head(compute_parts(variant, enc, data, idx, device, cache)).float().cpu())
    return torch.cat(logits).numpy()


def scores(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    margin = logits[:, 1] - logits[:, 0]
    both = len(set(labels.tolist())) == 2
    predictions = logits.argmax(1)
    return {"accuracy": float((predictions == labels).mean()), "auroc": float(roc_auc_score(labels, margin)) if both else float("nan"),
            "macro_f1": macro_f1(predictions, labels)}


def parse_args():
    ap = argparse.ArgumentParser(description="Late fusion of debate text and voter information (T4).")
    ap.add_argument("--dataset-config", required=True, choices=["ddo_persuaded_religion", "ddo_winner_politics"],
                    help="the plain configs: the user information is built here, not read from the text")
    ap.add_argument("--dataset-revision", default="t4")
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--freeze", action="store_true", help="G: freeze the encoder, embed once, train only the head")
    ap.add_argument("--max-length", type=int, default=4096, help="tokens of the whole debate (late_*); per side for pair uses half")
    ap.add_argument("--epochs", type=int, help="default: 6 when the encoder is trained, 60 otherwise")
    ap.add_argument("--micro-batch", type=int, default=4, help="rows per forward pass when the encoder is trained; "
                    "gradients are accumulated up to 16 rows per step (default: %(default)s; 2 fits a 48 GB GPU)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check")
    args = ap.parse_args()
    if args.freeze and args.variant not in ("late_mlp", "pair"):
        ap.error("--freeze goes with late_mlp or pair")
    return args


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(args.seed)
    ds = load_dataset(DATASET_REPO, args.dataset_config, revision=args.dataset_revision, token=HF_TOKEN)
    if args.smoke:
        ds = {k: v.select(range(32)) for k, v in ds.items()}
    ideologies = sorted({name for split in ds.values() for column in ("voter_ideology", "pro_ideology", "con_ideology") for name in split[column]})
    data = {split: split_arrays(ds[split], ideologies) for split in ("train", "validation", "test")}
    user_dim = data["train"]["user"].shape[1]

    max_length = 256 if args.smoke else (args.max_length // 2 if args.variant == "pair" else args.max_length)
    encoders: Dict[str, Optional[Encoder]] = {"text": None, "user": None}
    trainable = not args.freeze
    if args.variant != "user":
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN)
        encoders["text"] = Encoder(tok, device, max_length, trainable)
        if args.variant == "late_bert":
            encoders["user"] = Encoder(tok, device, 64, trainable)
    hidden = encoders["text"].model.config.hidden_size if encoders["text"] else 0
    head = Head(args.variant, hidden, user_dim).to(device)

    caches = {s: None for s in data}
    if args.freeze:
        caches = {s: frozen_cache(args.variant, encoders, data[s], device) for s in data}
    finetune = args.variant != "user" and not args.freeze
    epochs = 1 if args.smoke else (args.epochs or (6 if finetune else 60))
    batch, accum = (args.micro_batch, EFFECTIVE_BATCH // args.micro_batch) if finetune else (32, 1)

    counts = np.bincount(data["train"]["labels"].numpy(), minlength=2)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    groups = [{"params": head.parameters(), "lr": HEAD_LR}]
    if finetune:
        groups.append({"params": [p for e in encoders.values() if e is not None for p in e.model.parameters()], "lr": ENCODER_LR})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

    best = {"val_auroc": -1.0}
    n_train = len(data["train"]["labels"])
    for epoch in range(epochs):
        head.train()
        for e in encoders.values():
            if e is not None:
                e.model.train(finetune)
        order = torch.randperm(n_train).tolist()
        for step, start in enumerate(range(0, n_train, batch)):
            idx = order[start:start + batch]
            parts = compute_parts(args.variant, encoders, data["train"], idx, device, caches["train"])
            loss = F.cross_entropy(head(parts), data["train"]["labels"][idx].to(device), weight=weights) / accum
            loss.backward()
            if (step + 1) % accum == 0 or start + batch >= n_train:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                optimizer.step()
                optimizer.zero_grad()
        val = scores(predict(head, args.variant, encoders, data["validation"], device, caches["validation"], finetune), data["validation"]["labels"].numpy())
        test_logits = predict(head, args.variant, encoders, data["test"], device, caches["test"], finetune)
        test = scores(test_logits, data["test"]["labels"].numpy())
        print(f"epoch {epoch + 1:3d} val auroc {val['auroc']:.4f} acc {val['accuracy']:.4f} | test auroc {test['auroc']:.4f} acc {test['accuracy']:.4f}", flush=True)
        if val["auroc"] > best["val_auroc"]:  # nan never beats a number, so a one-class validation split keeps epoch 1
            best = {"val_auroc": val["auroc"], "epoch": epoch + 1, "metrics": test, "logits": test_logits.tolist()}

    name = f"{args.dataset_config}-fusion-{args.variant}{'-frozen' if args.freeze else ''}" + ("" if args.seed == 42 else f"-seed{args.seed}")
    outdir = f"outputs/{name}" + ("-smoke" if args.smoke else "")
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/test_metrics.json", "w") as fh:
        json.dump({"run": name, "dataset": {"config": args.dataset_config, "revision": args.dataset_revision}, "seed": args.seed,
                   "variant": args.variant + ("-frozen" if args.freeze else ""), "max_length": max_length, "epochs": epochs,
                   "best_epoch": best["epoch"], "val_auroc": best["val_auroc"], "metrics": best["metrics"]}, fh, indent=2)
    with open(f"{outdir}/predictions_test.json", "w") as fh:
        rows = data["test"]["rows"]
        json.dump({"debate_id": rows["debate_id"], "voter": rows["voter"], "label": rows["label"], "logits": best["logits"]}, fh)
    print(f"best epoch {best['epoch']} (val auroc {best['val_auroc']:.4f}); test {best['metrics']} -> {outdir}")


if __name__ == "__main__":
    main()
