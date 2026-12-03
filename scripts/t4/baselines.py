"""T4 baselines in the style of Durmus and Cardie (2018): logistic regression, 5-fold cross-validation,
accuracy. Folds are grouped by debate (the paper does not say whether its folds are), and C is chosen by
3-fold cross-validation on the training part, as in the paper.

Feature blocks (a feature set is a '+' joined list of them):
    majority    the more common side of the training part (no features)
    match       the voter has the same ideology as the Pro / Con debater (2 indicators)
    sim         cosine similarity of big-issues vectors, voter to Pro / Con (2 numbers; rows that have both vectors)
    length      number of tokens of each side
    ling        the linguistic features that need no lexicon, for each side: length, references to the
                opponent, politeness cues, evidence cues, personal pronouns (1st/2nd/3rd), modal verbs, links,
                numbers, exclamation marks, questions. NOT built: sentiment, subjectivity, connotation,
                argument lexicon and spelling features of the paper (they need external lexicons)
    tfidf       unigram, bigram and trigram tf-idf of each side, fitted on the training part of each fold
Linguistic blocks describe the debate, so every voter of a debate gets the same values; `ceiling` is the
accuracy of a model that always predicts the majority label of the debate's own voters, i.e. the most
that language features alone can reach on the rows scored.

The AUROC is that of the out-of-fold decision scores pooled over the five folds (also given: the mean over the
folds); the majority side scores 0.5. Macro-F1 (the proposal's T4 metric) is the mean over the folds, like the
accuracy (also given: that of the pooled out-of-fold predictions); the majority side scores at most 0.5.

Subsets scored per config: all rows; the matching category (Religion / Politics, as in the paper's tables);
the rows with a big-issues similarity; for Task 1 also Atheist-vs-Christian debates only (the paper's example).

Usage (from the repository root):
    python scripts/t4/baselines.py --debates ddo/debates.json --users ddo/users.json --output outputs/t4_baselines.json
"""
import argparse
import json
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import build  # noqa: E402
from compare_fusion import macro_f1  # noqa: E402

warnings.filterwarnings("ignore")
FOLDS = 5
C_GRID = np.logspace(-5, 5, 11)  # the paper's range for C
FEATURE_SETS = ["majority", "match", "sim", "match+sim", "length", "ling", "tfidf",
                "match+length", "match+ling", "match+tfidf", "match+sim+ling"]
CATEGORY_OF = {"ddo_persuaded_religion": "Religion", "ddo_winner_politics": "Politics"}

COUNTED = {  # name -> regular expression, counted per side
    "opponent": r"\bmy opponent\b|\bopponent\b|\bcon\b|\bpro\b",
    "politeness": r"\bthank|\bwelcome\b|\bplease\b|\bsorry\b|\bappreciate",
    "evidence": r"according to|\bevidence\b|\bsource|\bstudy\b|\bstudies\b|\bresearch\b|\bstatistic|\bproves?\b|\bshows?\b|\"",
    "first_person": r"\b(?:i|me|my|mine|we|our|us)\b",
    "second_person": r"\b(?:you|your|yours)\b",
    "third_person": r"\b(?:he|she|it|they|them|their|his|her|its)\b",
    "modals": r"\b(?:can|could|may|might|must|shall|should|will|would)\b",
    "links": r"https?://|www\.",
    "numbers": r"\b\d+(?:[.,]\d+)?\b",
    "exclamations": r"!",
    "questions": r"\?",
}
COUNTERS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in COUNTED.items()}


def side_features(text: str) -> List[float]:
    """Token count and the counts of COUNTED for one side of a debate."""
    return [float(len(text.split()))] + [float(len(counter.findall(text))) for counter in COUNTERS.values()]


def dense_block(rows: Dict[str, list], name: str) -> np.ndarray:
    voter, pro, con = (np.array(rows[k]) for k in ("voter_ideology", "pro_ideology", "con_ideology"))
    if name == "match":
        return np.stack([voter == pro, voter == con], axis=1).astype(float)
    if name == "sim":
        return np.stack([rows["sim_pro"], rows["sim_con"]], axis=1).astype(float)
    per_side = np.array([side_features(p) + side_features(c) for p, c in zip(rows["pro_text"], rows["con_text"])])
    return per_side[:, [0, len(COUNTERS) + 1]] if name == "length" else np.log1p(per_side)  # log: counts are heavy-tailed


def ceiling(labels: np.ndarray, groups: np.ndarray) -> float:
    """Accuracy of always predicting the majority label among the voters of the same debate (ties: label 0)."""
    by_debate = defaultdict(list)
    for label, group in zip(labels, groups):
        by_debate[group].append(label)
    correct = sum(max(Counter(votes).values()) for votes in by_debate.values())
    return correct / len(labels)


def fit_score(blocks: List[str], rows: Dict[str, list], labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> Tuple[float, np.ndarray]:
    """(accuracy, scores) on `test` of a logistic regression on the blocks, fitted on `train`; the scores are the
    decision function (positive = Con). All preprocessing is fitted on the training rows only."""
    if blocks == ["majority"]:
        majority = np.bincount(labels[train]).argmax()
        return float((labels[test] == majority).mean()), np.full(len(test), 1.0 if majority == 1 else -1.0)
    parts_train, parts_test = [], []
    for name in blocks:
        if name == "tfidf":
            for field in ("pro_text", "con_text"):
                texts = np.array(rows[field], dtype=object)
                vectorizer = TfidfVectorizer(ngram_range=(1, 3), min_df=3, max_features=20000, sublinear_tf=True)
                parts_train.append(vectorizer.fit_transform(texts[train]))
                parts_test.append(vectorizer.transform(texts[test]))
            continue
        matrix = dense_block(rows, name)
        scaler = StandardScaler().fit(matrix[train]) if name in ("sim", "length", "ling") else None
        parts_train.append(sparse.csr_matrix(scaler.transform(matrix[train]) if scaler else matrix[train]))
        parts_test.append(sparse.csr_matrix(scaler.transform(matrix[test]) if scaler else matrix[test]))
    model = LogisticRegressionCV(Cs=C_GRID, cv=3, penalty="l2", max_iter=3000)
    model.fit(sparse.hstack(parts_train).tocsr(), labels[train])
    features_test = sparse.hstack(parts_test).tocsr()
    return float(model.score(features_test, labels[test])), model.decision_function(features_test)


def cross_validate(blocks: List[str], rows: Dict[str, list], labels: np.ndarray, groups: np.ndarray) -> Dict[str, object]:
    """Accuracy per fold, and the AUROC of the out-of-fold scores pooled over the folds and its mean over folds."""
    pooled = np.zeros(len(labels))
    accuracies, fold_aurocs, fold_f1s = [], [], []
    for train, test in GroupKFold(n_splits=FOLDS).split(labels, labels, groups):
        accuracy, scores = fit_score(blocks, rows, labels, train, test)
        accuracies.append(accuracy)
        pooled[test] = scores
        fold_aurocs.append(roc_auc_score(labels[test], scores) if len(set(labels[test])) == 2 else float("nan"))
        fold_f1s.append(macro_f1((scores > 0).astype(int), labels[test]))
    return {"folds": accuracies, "accuracy": float(np.mean(accuracies)),
            "auroc": float(roc_auc_score(labels, pooled)), "auroc_fold_mean": float(np.nanmean(fold_aurocs)),
            "macro_f1": float(np.mean(fold_f1s)), "macro_f1_pooled": macro_f1((pooled > 0).astype(int), labels)}


def subsets(config: str, rows: Dict[str, list]) -> Dict[str, np.ndarray]:
    """Boolean masks of the subsets that are scored for a config."""
    n = len(rows["label"])
    masks = {"all rows": np.ones(n, bool)}
    masks[f"category {CATEGORY_OF[config]}"] = np.array([c == CATEGORY_OF[config] for c in rows["category"]])
    masks["rows with similarity"] = np.array([a is not None and b is not None for a, b in zip(rows["sim_pro"], rows["sim_con"])])
    if config == "ddo_persuaded_religion":
        masks["Atheist vs Christian only"] = np.array([{p, c} == {"Atheist", "Christian"}
                                                       for p, c in zip(rows["pro_ideology"], rows["con_ideology"])])
    return masks


def run_config(config: str, dsd, results: dict, log: Callable[[str], None], feature_sets: List[str]) -> None:
    rows = {k: sum((list(dsd[s][k]) for s in dsd), []) for k in dsd["train"].column_names if k not in ("original", "reply")}
    for subset, mask in subsets(config, rows).items():
        sub = {k: [v for v, keep in zip(values, mask) if keep] for k, values in rows.items()}
        labels, groups = np.array(sub["label"]), np.array(sub["debate_id"])
        if len(labels) < 50 or len(set(groups)) < FOLDS:
            continue
        log(f"{config} | {subset}: n={len(labels)}, {len(set(groups))} debates, ceiling of language-only {ceiling(labels, groups):.4f}")
        results[f"{config} | {subset} | ceiling"] = {"n": len(labels), "accuracy": ceiling(labels, groups)}
        for feature_set in feature_sets:
            blocks = feature_set.split("+")
            if "sim" in blocks and subset != "rows with similarity":
                continue  # a missing similarity would have to be imputed; the subset says what the paper's feature covers
            result = cross_validate(blocks, sub, labels, groups)
            results[f"{config} | {subset} | {feature_set}"] = {"n": len(labels), **result}
            log(f"    {feature_set:16s} accuracy {result['accuracy']:.4f}  AUROC {result['auroc']:.4f} "
                f"(mean over folds {result['auroc_fold_mean']:.4f})  macro-F1 {result['macro_f1']:.4f} "
                f"(pooled {result['macro_f1_pooled']:.4f})  folds {np.round(result['folds'], 3).tolist()}")


def main():
    ap = argparse.ArgumentParser(description="Baselines for the T4 configs.")
    ap.add_argument("--debates", required=True)
    ap.add_argument("--users", required=True)
    ap.add_argument("--feature-sets", nargs="+", default=FEATURE_SETS, choices=FEATURE_SETS,
                    help="which feature sets to score (default: all)")
    ap.add_argument("--output", help="write the results as JSON")
    args = ap.parse_args()
    results: dict = {}
    for config, dsd in build(args.debates, args.users).items():
        if config in CATEGORY_OF:  # the *_ideology configs hold the same rows
            run_config(config, dsd, results, print, args.feature_sets)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        json.dump(results, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
