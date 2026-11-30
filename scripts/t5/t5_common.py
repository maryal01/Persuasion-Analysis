"""Code shared by the T5 scripts (build_dataset.py, baselines.py, train.py): the text clean-up, the dataset as arrays per split
(read from the Hugging Face Hub) and the metrics."""
import datetime
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from datasets import Dataset, load_dataset
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score


# --- text clean-up ----------------------------------------------------------------------------------------------------
# The stored posts contain things that do not belong to the original argument and can give the outcome away: the moderator footnote
# that is appended to every thread, paragraphs the OP added later that START with an edit or update marker ("Edit:", "Update -",
# "EDIT 2:", "**Edit**", ...) and delta symbols. Only paragraphs that start with such a marker are removed; the word "edit"
# elsewhere in a paragraph is left alone.

_FOOTNOTE = re.compile(
    r"(?is)\n\s*(?:[_\-*]{3,}\s*\n\s*)?(?:&gt;|>)?\s*\*?\s*(?:hello, users of cmv! )?"
    r"this is a footnote from (?:the cmv moderators|your moderators).*$")

_EDIT_MARKER = (
    r"^[\s>*_#]*(?:edit|update)s?"                     # "Edit", "UPDATE", "**Edit"
    r"\s*(?:#?\d+|[ivx]{1,4}\b|\([^)\n]{0,40}\)|\[[^\]\n]{0,30}\])?"  # optional number, "II" or "(date)"
    r"(?:\s+(?:for|to)\s+\w+)?"                        # optional "for clarity", "to clarify"
    r"\s*(?:[*_]+|[:\-–—~/]|$)"              # closing "**", ":", "-", ... or the end of the line
)
_EDIT_PARAGRAPH = re.compile(r"(?im)" + _EDIT_MARKER + r"(?s:.*?)(?:\n\s*\n|\Z)")   # the marker line up to the end of its paragraph

_DELTA_SYMBOL = re.compile(r"[∆Δ]|&amp;#8710;|!delta", re.IGNORECASE)


def clean_text(text: str, keep_delta_symbols: bool = False) -> str:
    """The post text without the moderator footnote, the OP's later edit/update paragraphs and delta symbols. The OP's earlier
    exchanges in a `curated` history keep their delta symbols (keep_delta_symbols): they show what the OP awarded before the post."""
    text = _FOOTNOTE.sub("", text)
    text = _EDIT_PARAGRAPH.sub("\n\n", text)  # keep a paragraph break where a paragraph was removed
    if not keep_delta_symbols:
        text = _DELTA_SYMBOL.sub(" ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- the dataset --------------------------------------------------------------------------------------------------------
# One Hub config row per post: the raw title + body, the DeltaBot label, the author, the time of the post and the 211 LIWC/Receptiviti
# values of the author. Reading it from the Hub (and recording the commit) keeps every run on the same data.

HUB_REPO = "nlp-final-project11/persuasion-datasets"
HUB_CONFIG = "cmv_malleability_liwc"
HUB_REVISION = "main"  # branch of the Hub repo that the scripts read from
SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class Split:
    """One split: index i of every field belongs to the same post."""
    authors: List[str]
    created_utc: np.ndarray  # Unix time of the post
    texts: List[str]         # cleaned title + body of the post
    features: np.ndarray     # (posts, 211) LIWC and Receptiviti values of the author
    labels: np.ndarray       # 1 if DeltaBot confirmed a delta that the author awarded
    history_items: Optional[List[List[str]]] = None  # history configs, chunk mode: the cleaned history items of each post, stored order

    def __len__(self) -> int:
        return len(self.labels)

    def first(self, n: int) -> "Split":
        """The first n posts."""
        items = None if self.history_items is None else self.history_items[:n]
        return Split(self.authors[:n], self.created_utc[:n], self.texts[:n], self.features[:n], self.labels[:n], items)

    def years(self) -> np.ndarray:
        """Year of the post with the fraction of the year that has passed (2015.5 = mid 2015)."""
        dates = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc) for t in self.created_utc]
        return np.array([d.year + d.timetuple().tm_yday / 366 for d in dates])


@dataclass
class T5Data:
    train: Split
    validation: Split
    test: Split
    feature_names: List[str]  # names of the 211 feature columns ("liwc_...", "recv_raw_...", "recv_pct_...")
    hub_commit: str           # commit of the Hub dataset that was read

    @property
    def splits(self) -> Tuple[Split, Split, Split]:
        return self.train, self.validation, self.test


def to_split(table: Dataset) -> Split:
    """The columns of one Hub split as arrays; the post text is cleaned here."""
    if table["label"] != table["label_deltabot"]:
        raise SystemExit("this dataset does not use the DeltaBot label; rebuild it with scripts/t5/build_dataset.py")
    return Split(authors=table["author"], created_utc=np.array(table["created_utc"]),
                 texts=[clean_text(text) for text in table["text"]],
                 features=np.array(table["features"], dtype=np.float64), labels=np.array(table["label"]))


def load_t5_data(revision: str = HUB_REVISION) -> T5Data:
    """Read the T5 config of the Hub dataset at the given branch (or commit); needs a Hugging Face login or HF_TOKEN."""
    commit = HfApi().dataset_info(HUB_REPO, revision=revision).sha
    tables = load_dataset(HUB_REPO, HUB_CONFIG, revision=commit)
    names_file = hf_hub_download(HUB_REPO, f"{HUB_CONFIG}/feature_names.json", repo_type="dataset", revision=commit)
    feature_names = json.loads(Path(names_file).read_text())
    return T5Data(*(to_split(tables[name]) for name in SPLIT_NAMES), feature_names=feature_names, hub_commit=commit)


# --- the configs with the OP's history ----------------------------------------------------------------------------------
# cmv_thread_history and cmv_thread_own_history (built by Manish) hold "<history items> [SEP] <post>" in `original`; each item starts
# with [comment], [post] or [reply in own thread]; a post without history has "[no history]". The items are written before the post
# (analysis/2026-11-23_t5_thread_history). Only `original` is used: `reply` is the discussion under the post, not part of T5.

HISTORY_CONFIGS = ("cmv_thread_history", "cmv_thread_own_history")
HISTORY_SEPARATOR = " [SEP] "
_HISTORY_ITEM = re.compile(r"(?:^|\n\n)(?=\[(?:comment|post|reply in own thread)\] )")


def split_original(original: str) -> Tuple[List[str], str]:
    """(history items in stored order, post) of an `original` field; no items when the post has no history."""
    history, post = original.rsplit(HISTORY_SEPARATOR, 1)
    if history.strip() == "[no history]":
        return [], post
    return [item.strip() for item in _HISTORY_ITEM.split(history) if item.strip()], post


def post_with_history(original: str, counts_line: Optional[str] = None) -> str:
    """The cleaned post, then the cleaned history items from the last stored to the first, so that cutting the text at the
    token limit drops the earliest items (the stored order is mostly, not always, chronological; see the analysis README).
    With counts_line (history_counts format) that line comes first in the history, before any cut."""
    items, post = split_original(original)
    history = [clean_text(item) for item in reversed(items)] or ["[no history]"]
    return clean_text(post) + "\n\n[HISTORY]\n\n" + ("" if counts_line is None else counts_line + "\n\n") + "\n\n".join(history)


HISTORY_FORMATS = ("none", "text", "items", "count", "curated", "fusion", "fusion_date", "history_counts")
# none: post only; text: post followed by the history as one text; items: post and the history items apart; count / curated: see below

# The `curated` config (Manish, Hub `main`) holds "[exchange] ... [exchange] ... [earlier post titles] ... [summary] <counts>. [SEP] <post>":
# the OP's earlier exchanges (User: ... OP: ..., a delta shows as "OP: ∆" or "OP: !delta"), the titles of the OP's earlier posts and one line
# "Earlier posts: N. Deltas they awarded before: K (J in their own posts)." (checked against Webis-CMV-20: it counts only awards made
# before the post, analysis/2026-11-30_t5_delta_count). Formats: count = the post and that line; curated = the post, that line, the titles
# and the exchanges from the last stored to the first.

CURATED_CONFIG = "cmv_thread_own_history_curated"
_CURATED_BLOCK = re.compile(r"(?:^|\n\n)(?=\[(?:exchange|earlier post titles|summary)\] )")
CURATED_COUNTS = re.compile(r"Earlier posts: (\d+)\. Deltas they awarded before: (\d+) \((\d+) in their own posts\)\.")


def split_curated(original: str) -> Tuple[str, List[str], str]:
    """(the counts line, the other blocks in stored order, the post) of a `curated` `original` field."""
    history, post = original.rsplit(HISTORY_SEPARATOR, 1)
    blocks = [block.strip() for block in _CURATED_BLOCK.split(history) if block.strip()]
    counts = [block for block in blocks if block.startswith("[summary] ")]
    if len(counts) != 1 or not CURATED_COUNTS.fullmatch(counts[0][len("[summary] "):]):
        raise ValueError(f"no counts line in: {history[-200:]!r}")
    return counts[0][len("[summary] "):], [block for block in blocks if not block.startswith("[summary] ")], post


def post_with_curated(original: str, with_exchanges: bool) -> str:
    """The cleaned post, the counts line and, with_exchanges, the titles and the exchanges (last stored first, so that cutting the text
    at the token limit drops the earliest ones; the counts line stays before any cut)."""
    counts, blocks, post = split_curated(original)
    parts = [clean_text(post), "[HISTORY]", counts]
    if with_exchanges:
        titles = [block for block in blocks if block.startswith("[earlier post titles]")]
        exchanges = [block for block in blocks if block.startswith("[exchange]")]
        parts += [clean_text(block, keep_delta_symbols=True) for block in titles + exchanges[::-1]]
    return "\n\n".join(parts)


# Three more formats for the curated numbers. fusion / fusion_date: the text is the cleaned post only and the numbers (log(1 + N), log(1 + K),
# log(1 + J), plus the year of the post in fusion_date) are `features`, standardized with the training posts and joined to the text vector like
# the LIWC numbers (late fusion). history_counts: the post, the counts line and the history items of cmv_thread_own_history (the earlier
# posts and the OP's replies in own threads), the counts line read from the curated config by post_id.

FUSION_FEATURES = ["log_earlier_posts", "log_awarded_before", "log_awarded_before_own_posts"]


def curated_numbers(table: Dataset, with_date: bool) -> np.ndarray:
    """The three numbers of the counts line of each row as log(1 + x), and the year of the post (with the fraction) when with_date."""
    numbers = np.array([[int(g) for g in CURATED_COUNTS.fullmatch(split_curated(original)[0]).groups()] for original in table["original"]], dtype=float)
    columns = [np.log1p(numbers)]
    if with_date:
        dates = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc) for t in table["created_utc"]]
        columns.append(np.array([d.year + d.timetuple().tm_yday / 366 for d in dates]).reshape(-1, 1))
    return np.hstack(columns)


# The structured history is built locally by build_structured_history.py (not on the Hub): per earlier post of the OP its title, whether the OP
# awarded a delta there before the target post and, in `post_structured`, the arguments that did and did not receive one.

LOCAL_CONFIG = "structured_history"


def load_structured_history(directory: Path, with_arguments: bool) -> T5Data:
    """The three parquet files of build_structured_history.py as the cleaned post, the counts line and the structured blocks."""
    splits = []
    for name in SPLIT_NAMES:
        table = pq.read_table(directory / f"{name}.parquet").to_pydict()
        blocks = table["blocks_full" if with_arguments else "blocks_titles"]
        texts = [clean_text(post) + "\n\n[HISTORY]\n\n" + counts + "\n\n" + block for post, counts, block in zip(table["post"], table["counts"], blocks)]
        splits.append(Split(authors=table["author"], created_utc=np.array(table["created_utc"]), texts=texts, features=np.zeros((len(texts), 0)),
                            labels=np.array(table["label"]), history_items=None))
    return T5Data(*splits, feature_names=[], hub_commit=f"local:{directory}")


def history_to_split(table: Dataset, history_format: str) -> Split:
    """One split of a history config; `features` is empty (no author numbers)."""
    if history_format in ("fusion", "fusion_date"):
        texts = [clean_text(split_curated(original)[2]) for original in table["original"]]
        return Split(authors=table["author"], created_utc=np.array(table["created_utc"]), texts=texts,
                     features=curated_numbers(table, history_format == "fusion_date"), labels=np.array(table["label"]), history_items=None)
    if history_format in ("count", "curated"):
        texts = [post_with_curated(original, with_exchanges=history_format == "curated") for original in table["original"]]
        return Split(authors=table["author"], created_utc=np.array(table["created_utc"]), texts=texts,
                     features=np.zeros((len(texts), 0)), labels=np.array(table["label"]), history_items=None)
    parsed = [split_original(original) for original in table["original"]]
    if history_format == "text":
        texts = [post_with_history(original) for original in table["original"]]
    else:
        texts = [clean_text(post) for _, post in parsed]
    items = [[clean_text(item) for item in history] for history, _ in parsed] if history_format == "items" else None
    return Split(authors=table["author"], created_utc=np.array(table["created_utc"]), texts=texts,
                 features=np.zeros((len(texts), 0)), labels=np.array(table["label"]), history_items=items)


def load_history_data(config: str, history_format: str, revision: str = HUB_REVISION) -> T5Data:
    """Read a history config at the given branch (or commit); history_format is one of HISTORY_FORMATS."""
    commit = HfApi().dataset_info(HUB_REPO, revision=revision).sha
    if history_format == "history_counts":  # cmv_thread_own_history with the counts line of the curated config of the same posts
        tables, curated = load_dataset(HUB_REPO, config, revision=commit), load_dataset(HUB_REPO, CURATED_CONFIG, revision=commit)
        counts = {post_id: split_curated(original)[0] for name in SPLIT_NAMES for post_id, original in zip(curated[name]["post_id"], curated[name]["original"])}
        splits = []
        for name in SPLIT_NAMES:
            texts = [post_with_history(original, counts[post_id]) for post_id, original in zip(tables[name]["post_id"], tables[name]["original"])]
            splits.append(Split(authors=tables[name]["author"], created_utc=np.array(tables[name]["created_utc"]), texts=texts,
                                features=np.zeros((len(texts), 0)), labels=np.array(tables[name]["label"]), history_items=None))
        return T5Data(*splits, feature_names=[], hub_commit=commit)
    tables = load_dataset(HUB_REPO, config, revision=commit)
    splits = [history_to_split(tables[name], history_format) for name in SPLIT_NAMES]
    feature_names: List[str] = []
    if history_format in ("fusion", "fusion_date"):
        feature_names = FUSION_FEATURES + (["year"] if history_format == "fusion_date" else [])
        scale = fit_scaler(splits[0].features, feature_names)
        for split in splits:
            split.features = scale(split.features)
    return T5Data(*splits, feature_names=feature_names, hub_commit=commit)


def fit_scaler(train_features: np.ndarray, feature_names: Sequence[str]) -> Callable[[np.ndarray], np.ndarray]:
    """A function that standardizes feature columns with the mean and standard deviation of the training posts.
    The LIWC word count has a very long tail, so its logarithm is taken first."""
    word_count = list(feature_names).index("liwc_wc") if "liwc_wc" in feature_names else None

    def prepare(features: np.ndarray) -> np.ndarray:
        features = np.array(features, dtype=float)
        if word_count is not None:
            features[:, word_count] = np.log1p(features[:, word_count])
        return features

    prepared = prepare(train_features)
    mean, std = prepared.mean(axis=0), prepared.std(axis=0) + 1e-6
    return lambda features: (prepare(features) - mean) / std


# --- metrics ------------------------------------------------------------------------------------------------------------

Interval = Tuple[float, float]  # lower and upper end of a 95% interval


def metrics(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """AUROC and PR-AUC of the scores (PR-AUC of a model without information = share of delta posts), and accuracy,
    balanced accuracy, F1 and macro-F1 at the threshold 0.5."""
    predictions = (scores >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1_delta": float(f1_score(labels, predictions, zero_division=0)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def posts_by_author(authors: Sequence[str]) -> List[np.ndarray]:
    """For each author, the indices of that author's posts."""
    indices: Dict[str, List[int]] = {}
    for index, author in enumerate(authors):
        indices.setdefault(author, []).append(index)
    return [np.array(posts) for posts in indices.values()]


def bootstrap_by_author(scores: np.ndarray, labels: np.ndarray, authors: Sequence[str],
                        n_resamples: int = 1000, seed: int = 0) -> Dict[str, Interval]:
    """95% intervals of AUROC and PR-AUC when whole authors (with all their posts) are resampled.
    Posts of one author are not independent, so resampling single posts would give intervals that are too narrow."""
    author_posts = posts_by_author(authors)
    rng = np.random.default_rng(seed)
    auroc: List[float] = []
    pr_auc: List[float] = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, len(author_posts), len(author_posts))
        posts = np.concatenate([author_posts[i] for i in chosen])
        if len(set(labels[posts])) < 2:
            continue
        auroc.append(roc_auc_score(labels[posts], scores[posts]))
        pr_auc.append(average_precision_score(labels[posts], scores[posts]))
    return {"auroc": interval(auroc), "pr_auc": interval(pr_auc)}


def interval(values: List[float]) -> Interval:
    """The 2.5th and 97.5th percentile of the values."""
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
