"""T4: does the debate text improve personalised vote prediction beyond what is known about the voter?

A frozen ModernBERT embeds the Pro turns and the Con turns of every debate once (mean-pooled, resolution as
the first text, cached in a file). Small heads are then trained on the cached embeddings in 5-fold
cross-validation grouped by debate, so every vote of the task is scored once and the models are compared on
the same folds:

    majority    the majority side of the training folds
    LR user     logistic regression on the user features
    U           MLP on the user features only (voter / Pro / Con ideology, match, masked big-issues similarity)
    T           head on [h_pro; h_con; h_pro - h_con], the text alone
    P           head on [h_pro; h_con; h_pro - h_con; MLP(user)], text and voter

The question is P against U: the gain of the text beyond the voter's information. In each fold the training
debates give 10% to a validation set that picks the epoch (best validation AUROC); every head is trained with
`--seeds` initialisations and its score is the mean over them. `--repeats` repeats the whole thing with other
assignments of debates to folds; the first repeat is the main result, the others show how much it depends on the
assignment. Intervals and p-values are a bootstrap over debates of the pooled out-of-fold scores.

Usage (from the repository root, HF_TOKEN set; the embeddings need a GPU, the rest runs anywhere):
    python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --embed-only     # once per task; one shared cache
    python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --output outputs/t4_cv_politics.json
    python scripts/t4/cv_frozen.py --dataset-config ddo_winner_politics --smoke      # pipeline check
"""
import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from datasets import concatenate_datasets, load_dataset
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, set_seed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_fusion import bootstrap_indices, interval, metrics  # noqa: E402
from train_fusion import DATASET_REPO, HF_TOKEN, MODEL_NAME, Encoder, Head, user_features  # noqa: E402

FOLDS = 5
EPOCHS = 60
BATCH = 32
HEAD_LR = 1e-3
NEURAL = {"U": "user", "T": "pair_text", "P": "pair"}  # model name -> Head variant


def load_rows(config: str, revision: str, smoke: bool):
    """All splits of a config as one table (cross-validation replaces the stored split)."""
    ds = load_dataset(DATASET_REPO, config, revision=revision, token=HF_TOKEN)
    ds = concatenate_datasets([ds[name] for name in ("train", "validation", "test")])
    return ds.select(range(120)) if smoke else ds


def debate_embeddings(ds, cache_path: str, device: str, max_length: int) -> Dict[str, Dict[str, np.ndarray]]:
    """debate id -> {pro, con} frozen embeddings; computed for the debates missing from the cache file."""
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    if os.path.exists(cache_path):
        stored = np.load(cache_path, allow_pickle=False)
        cache = {d: {"pro": p, "con": c} for d, p, c in zip(stored["ids"], stored["pro"], stored["con"])}
    first_row = {}
    for i, debate in enumerate(ds["debate_id"]):
        first_row.setdefault(debate, i)
    missing = [d for d in first_row if d not in cache]
    print(f"{len(first_row)} debates, {len(missing)} to embed", flush=True)
    if missing:
        encoder = Encoder(AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN), device, max_length, trainable=False)
        with torch.no_grad():
            for debate in missing:
                row = ds[first_row[debate]]
                pro, con = (encoder.embed([row["original"]], [row[side]]).cpu().numpy()[0] for side in ("pro_text", "con_text"))
                cache[debate] = {"pro": pro, "con": con}
        ids = sorted(cache)
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, ids=np.array(ids), pro=np.stack([cache[d]["pro"] for d in ids]), con=np.stack([cache[d]["con"] for d in ids]))
    return cache


def fold_of_debates(debates: List[str], repeat: int) -> Dict[str, int]:
    """Debate -> fold, a random assignment (seeded by the repeat) with folds of equal size in debates."""
    unique = sorted(set(debates))
    order = np.random.default_rng(repeat).permutation(len(unique))
    return {unique[j]: position % FOLDS for position, j in enumerate(order)}


def fit_head(variant: str, parts: Dict[str, torch.Tensor], labels: torch.Tensor, train: np.ndarray, val: np.ndarray,
             test: np.ndarray, seed: int, epochs: int, device: str) -> np.ndarray:
    """Logits on `test` of a head trained on `train`, at the epoch with the best validation AUROC."""
    torch.manual_seed(seed)
    head = Head(variant, parts["pro"].shape[1], parts["user"].shape[1]).to(device)
    counts = np.bincount(labels[train].cpu().numpy(), minlength=2)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=0.01)

    def logits_of(idx: np.ndarray) -> torch.Tensor:
        return head({name: tensor[idx] for name, tensor in parts.items()})

    best_auroc, best_test = -1.0, None
    for _ in range(epochs):
        head.train()
        order = np.random.permutation(train)
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            loss = F.cross_entropy(logits_of(idx), labels[idx], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            val_logits = logits_of(val).float().cpu().numpy()
            val_auroc = roc_auc_score(labels[val].cpu().numpy(), val_logits[:, 1] - val_logits[:, 0])
            if best_test is None or val_auroc > best_auroc:  # a validation set with one class gives nan: keep the first epoch
                best_auroc, best_test = val_auroc, logits_of(test).float().cpu().numpy()
    return best_test


def run_repeat(repeat: int, parts, labels: torch.Tensor, user: np.ndarray, debates: List[str], seeds: int, epochs: int, device: str):
    """Out-of-fold scores (margin of the logits) of every model for one assignment of debates to folds."""
    fold = np.array([fold_of_debates(debates, repeat)[d] for d in debates])
    names = ["majority", "LR user", *NEURAL]
    scores = {name: np.zeros(len(debates)) for name in names}
    rng = np.random.default_rng(1000 + repeat)
    y = labels.cpu().numpy()
    for k in range(FOLDS):
        test = np.where(fold == k)[0]
        rest = np.where(fold != k)[0]
        rest_debates = sorted({debates[i] for i in rest})
        val_debates = set(rng.choice(rest_debates, size=max(1, len(rest_debates) // 10), replace=False))
        val = np.array([i for i in rest if debates[i] in val_debates])
        train = np.array([i for i in rest if debates[i] not in val_debates])
        scores["majority"][test] = 1.0 if np.bincount(y[rest], minlength=2).argmax() == 1 else -1.0
        scaler = StandardScaler().fit(user[rest])
        lr = LogisticRegressionCV(Cs=np.logspace(-4, 3, 8), cv=3, max_iter=3000).fit(scaler.transform(user[rest]), y[rest])
        scores["LR user"][test] = lr.decision_function(scaler.transform(user[test]))
        for name, variant in NEURAL.items():
            margins = []
            for seed in range(seeds):
                set_seed(seed)
                logits = fit_head(variant, parts, labels, train, val, test, seed, epochs, device)
                margins.append(logits[:, 1] - logits[:, 0])
            scores[name][test] = np.mean(margins, axis=0)
        print(f"  repeat {repeat} fold {k}: " + ", ".join(f"{n} {metrics(scores[n][test], y[test])['accuracy']:.3f}" for n in names), flush=True)
    return scores, fold


def main():
    ap = argparse.ArgumentParser(description="5-fold CV of heads on frozen Pro/Con embeddings (T4).")
    ap.add_argument("--dataset-config", required=True, choices=["ddo_persuaded_religion", "ddo_winner_politics"])
    ap.add_argument("--dataset-revision", default="t4")
    ap.add_argument("--embeddings", default="outputs/t4_frozen_embeddings.npz", help="cache of the debate embeddings, shared by both tasks")
    ap.add_argument("--max-length", type=int, default=2048, help="tokens per side (default: %(default)s)")
    ap.add_argument("--seeds", type=int, default=5, help="initialisations per head (default: %(default)s)")
    ap.add_argument("--repeats", type=int, default=3, help="assignments of debates to folds (default: %(default)s)")
    ap.add_argument("--replicates", type=int, default=10000, help="bootstrap replicates")
    ap.add_argument("--output", help="write the results as JSON")
    ap.add_argument("--embed-only", action="store_true", help="only fill the embedding cache (needs the GPU), then stop")
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds, repeats, epochs, replicates = (2, 1, 3, 200) if args.smoke else (args.seeds, args.repeats, EPOCHS, args.replicates)

    ds = load_rows(args.dataset_config, args.dataset_revision, args.smoke)
    cache = debate_embeddings(ds, args.embeddings.replace(".npz", "-smoke.npz") if args.smoke else args.embeddings, device,
                              128 if args.smoke else args.max_length)
    if args.embed_only:
        return
    rows = {k: list(ds[k]) for k in ds.column_names if k not in ("original", "reply", "pro_text", "con_text")}
    debates = rows["debate_id"]
    ideologies = sorted({n for c in ("voter_ideology", "pro_ideology", "con_ideology") for n in rows[c]})
    user = user_features(rows, ideologies)
    parts = {"user": torch.tensor(user, device=device),
             "pro": torch.tensor(np.stack([cache[d]["pro"] for d in debates]), device=device),
             "con": torch.tensor(np.stack([cache[d]["con"] for d in debates]), device=device)}
    labels = torch.tensor(rows["label"], device=device)
    y = np.array(rows["label"])
    print(f"{len(y)} votes from {len(set(debates))} debates, {args.dataset_config}; majority share {max(y.mean(), 1 - y.mean()):.3f}")

    results: dict = {"config": args.dataset_config, "votes": len(y), "debates": len(set(debates)), "repeats": []}
    for repeat in range(repeats):
        scores, _ = run_repeat(repeat, parts, labels, user, debates, seeds, epochs, device)
        results["repeats"].append({name: metrics(s, y) for name, s in scores.items()})
        if repeat == 0:
            main_scores = scores
    draws = bootstrap_indices(debates, replicates)
    boot = {name: [metrics(s[idx], y[idx]) for idx in draws] for name, s in main_scores.items()}
    results["main"] = {}
    print("\nmain repeat, pooled out-of-fold scores (accuracy, AUROC, macro-F1 with 95% bootstrap intervals over debates):")
    for name in main_scores:
        point = metrics(main_scores[name], y)
        results["main"][name] = {k: {"value": point[k], "ci95": interval([b[k] for b in boot[name]])} for k in point}
        print(f"  {name:9s} accuracy {point['accuracy']:.3f} {tuple(round(x, 3) for x in results['main'][name]['accuracy']['ci95'])}  "
              f"AUROC {point['auroc']:.3f} {tuple(round(x, 3) for x in results['main'][name]['auroc']['ci95'])}  "
              f"macro-F1 {point['macro_f1']:.3f} {tuple(round(x, 3) for x in results['main'][name]['macro_f1']['ci95'])}")
    results["differences"] = {}
    for first, second in (("P", "U"), ("P", "LR user"), ("U", "LR user"), ("T", "majority"), ("P", "T")):
        entry = {}
        for key in ("accuracy", "auroc", "macro_f1"):
            diffs = np.array([a[key] - b[key] for a, b in zip(boot[first], boot[second])])
            value = results["main"][first][key]["value"] - results["main"][second][key]["value"]
            entry[key] = {"difference": value, "ci95": interval(diffs.tolist()),
                          "p": float(min(max(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)), 1 / len(diffs)), 1.0))}
        results["differences"][f"{first} - {second}"] = entry
        print(f"  {first} - {second}: accuracy {entry['accuracy']['difference']:+.3f} {tuple(round(x, 3) for x in entry['accuracy']['ci95'])} "
              f"p={entry['accuracy']['p']:.4f}   AUROC {entry['auroc']['difference']:+.3f} {tuple(round(x, 3) for x in entry['auroc']['ci95'])} p={entry['auroc']['p']:.4f}   "
              f"macro-F1 {entry['macro_f1']['difference']:+.3f} {tuple(round(x, 3) for x in entry['macro_f1']['ci95'])} p={entry['macro_f1']['p']:.4f}")
    gains = [tuple(r["P"][k] - r["U"][k] for k in ("accuracy", "auroc", "macro_f1")) for r in results["repeats"]]
    print("P - U in every repeat (accuracy, AUROC, macro-F1): " + ", ".join(f"({a:+.3f}, {b:+.3f}, {c:+.3f})" for a, b, c in gains))
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
