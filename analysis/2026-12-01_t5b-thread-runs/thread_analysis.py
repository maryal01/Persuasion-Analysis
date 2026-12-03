"""T5b thread outcome: every number of the cmv_thread_matched / cmv_thread_history runs, from their saved scores.

Downloads the test and validation scores that `scripts/train_delta.py --save-scores --push` uploaded with
each run (private repos nlp-final-project11/nlp-project-modernbert-<run>) and the two configs' validation
and test splits, then prints:
  - each run's validation and test AUROC, with a 95% interval from a bootstrap over OPs (authors);
  - seed agreement (Spearman correlation of the test scores);
  - ensembles (mean of scores standardized on validation) and logistic regressions on the date and the
    thread's shape (comments, characters, the OP's turns and their share), fit on validation;
  - paired differences on the same OP resamples;
  - subgroups: year, whether the OP has a history, cut vs uncut no-delta threads, input length, the OP's
    turns in the thread;
  - for the first, replaced cmv_thread_matched build (--first-revision), the no-text baseline only.
Needs HF_TOKEN (the repos are private). About 10 minutes on one core.

Usage:
  python analysis/2026-12-01_t5b-thread-runs/thread_analysis.py
"""
import argparse
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

DATASET_REPO = "nlp-final-project11/persuasion-datasets"
MODEL_REPO = "nlp-final-project11/nlp-project-modernbert"  # run <run> is the private repo <MODEL_REPO>-<run>
MATCHED = ["cmv_thread_matched-seed43", "cmv_thread_matched-seed44", "cmv_thread_matched-seed45"]
HISTORY = ["cmv_thread_history-seed43", "cmv_thread_history-seed44", "cmv_thread_history-seed45"]
VOTE = "cmv_thread_matched-from-cmv_vote_pairs_all-pairwise"
TURN = re.compile(r"^(OP|User \d+|Deleted user): ", re.M)
OP_TURN = re.compile(r"^OP: ", re.M)
SHAPE = ["log_turns", "log_chars", "log_op_turns", "op_share"]
HF_TOKEN = os.environ.get("HF_TOKEN")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Every number of the T5b thread runs, from their saved scores.")
    ap.add_argument("--dataset-revision", default="511ad194da7a68e25f29ee2e6407842292435107",
                    help="dataset commit the runs were trained on (Hub main on 27-28 Nov 2026; the thread configs "
                         "are unchanged since 70d86c2 / 483f96b, 15 Nov) (default: %(default)s)")
    ap.add_argument("--first-revision", default="a1d18ad55440e3ff6de3878eb8a92f5498d5b7f1",
                    help="the first cmv_thread_matched build, replaced on 15 Nov (default: %(default)s)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="resamples of test OPs (default: %(default)s)")
    return ap.parse_args()


def split_frame(config: str, split: str, revision: str) -> pd.DataFrame:
    path = hf_hub_download(DATASET_REPO, f"{config}/{split}-00000-of-00001.parquet", repo_type="dataset",
                           revision=revision, token=HF_TOKEN)
    return pd.read_parquet(path)


def load(split: str, revision: str) -> pd.DataFrame:
    """cmv_thread_matched rows with n_history and the history's length from cmv_thread_history (same rows)."""
    m = split_frame("cmv_thread_matched", split, revision)
    h = split_frame("cmv_thread_history", split, revision)[["post_id", "label", "original", "n_history"]]
    assert (m.post_id.values == h.post_id.values).all() and (m.label.values == h.label.values).all()
    m["n_history"] = h.n_history.values
    m["hist_chars"] = h.original.str.len().values - m.original.str.len().values
    return m


def run_scores(run: str, split: str, frame: pd.DataFrame) -> np.ndarray:
    path = hf_hub_download(f"{MODEL_REPO}-{run}", f"scores-{split}.jsonl", token=HF_TOKEN)
    rows = pd.read_json(path, lines=True)
    assert list(rows.post_id) == list(frame.post_id) and list(rows.label) == list(frame.label), run
    return rows.score.values.astype(float)


def features(d: pd.DataFrame) -> dict:
    turns = d.reply.map(lambda r: len(TURN.findall(r))).values.astype(float)
    op = d.reply.map(lambda r: len(OP_TURN.findall(r))).values.astype(float)
    return {"date": d.created_utc.values.astype(float), "log_turns": np.log1p(turns),
            "log_chars": np.log1p(d.reply.str.len().values.astype(float)),
            "log_op_turns": np.log1p(op), "op_share": op / np.maximum(turns, 1)}


def standardize(v: dict) -> dict:
    """Standardize each split with the validation mean and standard deviation."""
    mu, sd = v["validation"].mean(), v["validation"].std() or 1.0
    return {s: (v[s] - mu) / sd for s in v}


def fit_lr(X: np.ndarray, t: np.ndarray, l2: float = 1e-2, iterations: int = 50) -> np.ndarray:
    """Logistic regression by Newton's method, L2 penalty on the weights (not the intercept)."""
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    P = l2 * np.eye(len(w))
    P[0, 0] = 0
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + P, X.T @ (p - t) + P @ w)
    return w


def auroc_w(s: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    """AUROC with row weights (a bootstrap resample's counts); ties count half."""
    _, inv = np.unique(s, return_inverse=True)
    w = np.ones(len(s)) if w is None else w
    pw, nw = np.bincount(inv, w * t), np.bincount(inv, w * (1 - t))
    below = np.cumsum(nw) - nw
    return float((pw * (below + 0.5 * nw)).sum() / (pw.sum() * nw.sum()))


def first_build(revision: str) -> None:
    """The first cmv_thread_matched build: class balance, comment counts and the no-text baseline."""
    d = {s: split_frame("cmv_thread_matched", s, revision) for s in ("validation", "test")}
    f = {s: features(d[s]) for s in d}
    y = {s: d[s].label.values.astype(int) for s in d}
    inputs = {k: standardize({s: f[s][k] for s in d}) for k in f["validation"]}
    t = d["test"]
    print(f"\n== first cmv_thread_matched build ({revision[:7]}) ==")
    print(f"  test {len(t)} threads, {y['test'].mean():.3f} delta, {t.author.nunique()} OPs; median comments "
          f"delta {t.n_comments[y['test'] == 1].median():.0f}, no-delta {t.n_comments[y['test'] == 0].median():.0f}")
    for name, parts in (("date alone", ["date"]), ("thread shape alone", SHAPE), ("date + shape (no text)", ["date"] + SHAPE)):
        X = {s: np.column_stack([inputs[p][s] for p in parts]) for s in d}
        w = fit_lr(X["validation"], y["validation"])
        print(f"  {name:24s} {auroc_w(np.c_[np.ones(len(X['test'])), X['test']] @ w, y['test']):.4f}")


def main() -> None:
    args = parse_args()
    B = args.bootstrap
    rng = np.random.default_rng(42)
    data = {s: load(s, args.dataset_revision) for s in ("validation", "test")}
    scores = {r: {s: run_scores(r, s, data[s]) for s in data} for r in MATCHED + HISTORY + [VOTE]}
    feats = {s: features(data[s]) for s in data}
    y = {s: data[s].label.values.astype(int) for s in data}

    inputs = {r: standardize(scores[r]) for r in scores}
    inputs["ens_matched"] = {s: np.mean([inputs[r][s] for r in MATCHED], 0) for s in data}
    inputs["ens_history"] = {s: np.mean([inputs[r][s] for r in HISTORY], 0) for s in data}
    inputs["ens_all6"] = {s: np.mean([inputs[r][s] for r in MATCHED + HISTORY], 0) for s in data}
    for f in feats["validation"]:
        inputs[f] = standardize({s: feats[s][f] for s in data})

    def combo(parts: list[str]) -> np.ndarray:
        if len(parts) == 1:
            return inputs[parts[0]]["test"]
        X = {s: np.column_stack([inputs[p][s] for p in parts]) for s in data}
        w = fit_lr(X["validation"], y["validation"])
        return np.c_[np.ones(len(X["test"])), X["test"]] @ w

    test, yt = data["test"], y["test"]
    authors = pd.factorize(test.author)[0]
    n_auth = authors.max() + 1
    W = np.stack([rng.multinomial(n_auth, np.ones(n_auth) / n_auth)[authors] for _ in range(B)])  # row weights per resample

    def boot(s: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        m = np.ones(len(s), bool) if mask is None else mask
        return np.array([auroc_w(s[m], yt[m], W[b][m]) for b in range(B)])

    def ci(v: np.ndarray) -> np.ndarray:
        return np.percentile(v, [2.5, 97.5])

    results = {}  # name -> (point estimate, bootstrap values)

    def add(name: str, s: np.ndarray, mask: np.ndarray | None = None):
        m = np.ones(len(s), bool) if mask is None else mask
        results[name] = (auroc_w(s[m], yt[m]), boot(s, mask))
        return results[name]

    print(f"test: {len(test)} threads, {yt.mean():.3f} delta, {n_auth} OPs (max {Counter(authors).most_common(1)[0][1]} threads per OP)")
    print("\n== single runs (validation AUROC, test AUROC [95% CI over OPs]) ==")
    for r in MATCHED + HISTORY + [VOTE]:
        p, b = add(r, scores[r]["test"])
        print(f"  {r:55s} val {auroc_w(scores[r]['validation'], y['validation']):.4f}  test {p:.4f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]")
    for group, runs in (("matched", MATCHED), ("history", HISTORY)):
        v = [results[r][0] for r in runs]
        print(f"  {group} 3 seeds: mean {np.mean(v):.4f}, sd {np.std(v, ddof=1):.4f}, range {min(v):.4f}-{max(v):.4f}")

    print("\n== seed agreement (Spearman correlation of test scores) ==")
    rank = lambda v: pd.Series(v).rank().values
    for group, runs in (("matched", MATCHED), ("history", HISTORY)):
        cs = [np.corrcoef(rank(scores[a]["test"]), rank(scores[b]["test"]))[0, 1] for i, a in enumerate(runs) for b in runs[i + 1:]]
        print(f"  {group}: {', '.join(f'{c:.3f}' for c in cs)}")
    cross = [np.corrcoef(rank(scores[a]["test"]), rank(scores[b]["test"]))[0, 1] for a in MATCHED for b in HISTORY]
    print(f"  matched vs history: mean {np.mean(cross):.3f}")
    vote_corr = [np.corrcoef(rank(scores[VOTE]["test"]), rank(scores[a]["test"]))[0, 1] for a in MATCHED]
    print(f"  vote-init vs matched seeds: {', '.join(f'{c:.3f}' for c in vote_corr)}")

    print("\n== combinations (fit on validation; test AUROC [95% CI]) ==")
    combos = {
        "date alone": ["date"], "thread shape alone": SHAPE, "date + shape (no text)": ["date"] + SHAPE,
        "matched ensemble (3)": ["ens_matched"], "history ensemble (3)": ["ens_history"], "all 6 ensemble": ["ens_all6"],
        "matched ens + date": ["ens_matched", "date"], "matched ens + date + shape": ["ens_matched", "date"] + SHAPE,
        "history ens + date": ["ens_history", "date"], "history ens + date + shape": ["ens_history", "date"] + SHAPE,
        "all 6 + date": ["ens_all6", "date"], "all 6 + date + shape": ["ens_all6", "date"] + SHAPE,
    }
    cs = {}
    for name, parts in combos.items():
        cs[name] = combo(parts)
        p, b = add(name, cs[name])
        print(f"  {name:32s} {p:.4f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]")

    def diff(a: str, b: str, label: str) -> None:
        d = results[a][1] - results[b][1]
        lo, hi = ci(d)
        print(f"  {label:52s} {results[a][0] - results[b][0]:+.4f} [{lo:+.3f}, {hi:+.3f}]  P(<=0) {np.mean(d <= 0):.3f}")

    print("\n== paired differences (same OP resamples) ==")
    results["matched single mean"] = (np.mean([results[r][0] for r in MATCHED]), np.mean([results[r][1] for r in MATCHED], 0))
    results["history single mean"] = (np.mean([results[r][0] for r in HISTORY]), np.mean([results[r][1] for r in HISTORY], 0))
    diff("history single mean", "matched single mean", "history - matched (mean of single runs)")
    diff("history ensemble (3)", "matched ensemble (3)", "history ens - matched ens")
    diff("matched ensemble (3)", "matched single mean", "matched: ensemble - single run")
    diff("history ensemble (3)", "history single mean", "history: ensemble - single run")
    diff("all 6 ensemble", "history ensemble (3)", "all 6 - history ens")
    diff(VOTE, "matched single mean", "vote-init - matched single mean")
    diff("matched ens + date", "matched ensemble (3)", "matched ens: + date")
    diff("matched ens + date + shape", "matched ens + date", "matched ens + date: + shape")
    diff("history ens + date", "history ensemble (3)", "history ens: + date")
    diff("all 6 + date", "all 6 ensemble", "all 6: + date")
    diff("matched ensemble (3)", "date + shape (no text)", "matched ens - no-text baseline")
    diff("history ensemble (3)", "date + shape (no text)", "history ens - no-text baseline")

    print("\n== by year (delta rate, n, AUROC: matched ens / history ens / date+shape) ==")
    year = pd.to_datetime(test.created_utc, unit="s").dt.year.values
    strat = {"ens_matched": [], "ens_history": []}
    for yr in sorted(set(year)):
        m = year == yr
        if yt[m].min() == yt[m].max():
            continue
        row = [auroc_w(cs[k][m], yt[m]) for k in ("matched ensemble (3)", "history ensemble (3)", "date + shape (no text)")]
        print(f"  {yr}: n {m.sum():4d}, delta {yt[m].mean():.2f} | {row[0]:.3f} / {row[1]:.3f} / {row[2]:.3f}")
        strat["ens_matched"].append((m.sum(), row[0]))
        strat["ens_history"].append((m.sum(), row[1]))
    for k, v in strat.items():
        n = np.array([a for a, _ in v])
        a = np.array([b for _, b in v])
        print(f"  within-year AUROC, {k}: {np.sum(n * a) / n.sum():.4f} (weighted by n)")

    print("\n== OP history present vs absent (matched ens / history ens, paired diff) ==")
    for name, mask in (("with history", test.n_history.values > 0), ("no history", test.n_history.values == 0)):
        a = add(f"m|{name}", cs["matched ensemble (3)"], mask)
        b = add(f"h|{name}", cs["history ensemble (3)"], mask)
        d = b[1] - a[1]
        print(f"  {name:13s} n {mask.sum():4d} delta {yt[mask].mean():.2f} | {a[0]:.4f} / {b[0]:.4f} | diff {b[0] - a[0]:+.4f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]")
    nh = test.n_history.values[test.n_history.values > 0]
    print(f"  history items among OPs with history: median {np.median(nh):.0f}; delta rate with/without history: "
          f"{yt[test.n_history.values > 0].mean():.3f} / {yt[test.n_history.values == 0].mean():.3f}")

    print("\n== no-delta threads: cut to a delta thread's length vs ended naturally (matched ens) ==")
    tr = test.truncated.values.astype(bool)
    print(f"  no-delta threads: {(yt == 0).sum()}, of which cut: {(tr & (yt == 0)).sum()}; delta threads cut: {(tr & (yt == 1)).sum()}")
    for name, mask in (("delta vs cut no-delta", (yt == 1) | (tr & (yt == 0))), ("delta vs uncut no-delta", (yt == 1) | (~tr & (yt == 0)))):
        p, b = add(f"trunc|{name}", cs["matched ensemble (3)"], mask)
        p2 = auroc_w(cs["date + shape (no text)"][mask], yt[mask])
        print(f"  {name:25s} n {mask.sum():4d} model {p:.4f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]   date+shape {p2:.4f}")

    print("\n== thread length (approx. tokens = characters / 4 of post + thread) ==")
    tok = (test.original.str.len().values + test.reply.str.len().values) / 4
    for name, mask in (("<= 2,048", tok <= 2048), ("2,048-8,192", (tok > 2048) & (tok <= 8192)), ("> 8,192 (cut)", tok > 8192)):
        print(f"  {name:14s} n {mask.sum():4d} delta {yt[mask].mean():.2f} | matched ens {auroc_w(cs['matched ensemble (3)'][mask], yt[mask]):.4f} "
              f"| history ens {auroc_w(cs['history ensemble (3)'][mask], yt[mask]):.4f}")

    print("\n== number of OP turns in the thread (matched ens) ==")
    opn = np.rint(np.expm1(feats["test"]["log_op_turns"]))  # back to whole counts, so 2 is not 2.0000000001
    for name, mask in (("OP silent", opn == 0), ("1-2 OP turns", (opn >= 1) & (opn <= 2)), ("3+ OP turns", opn >= 3)):
        print(f"  {name:13s} n {mask.sum():4d} delta {yt[mask].mean():.2f} | AUROC {auroc_w(cs['matched ensemble (3)'][mask], yt[mask]):.4f}")

    print("\n== OP-silent threads: what separates them ==")
    sil = opn == 0
    for name, key in (("matched ens", "matched ensemble (3)"), ("date + shape", "date + shape (no text)"),
                      ("date alone", "date alone"), ("thread shape alone", "thread shape alone")):
        print(f"  {name:20s} {auroc_w(cs[key][sil], yt[sil]):.4f}")
    turns = np.expm1(feats["test"]["log_turns"])
    print(f"  median comments: delta {np.median(turns[sil & (yt == 1)]):.0f}, no-delta {np.median(turns[sil & (yt == 0)]):.0f}")
    print(f"  median year: delta {np.median(year[sil & (yt == 1)]):.0f}, no-delta {np.median(year[sil & (yt == 0)]):.0f}")

    print("\n== threads where the OP replied at least once ==")
    act = opn >= 1
    for name, key in (("matched ens", "matched ensemble (3)"), ("history ens", "history ensemble (3)"),
                      ("all 6 + date", "all 6 + date"), ("date + shape", "date + shape (no text)")):
        p, b = add(f"active|{name}", cs[key], act)
        print(f"  {name:14s} n {act.sum()} {p:.4f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]")

    first_build(args.first_revision)


if __name__ == "__main__":
    main()
