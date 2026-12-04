import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from functools import partial

import ijson
from datasets import ClassLabel, Dataset, DatasetDict
from huggingface_hub import login
from transformers import AutoTokenizer

REPO = "nlp-final-project11/persuasion-datasets"
TEST_SIZE = 0.1
VAL_SIZE = 0.1
SEED = 42

BEFORE = "Agreed with before the debate"
AFTER = "Agreed with after the debate"
# The corpus dates votes relative to its crawl. Votes dated "10 years ago" were cast before about
# September 2008, and 98.9% of them share one pattern: tied before and after, one debater marked on
# "Made more convincing arguments", everything else tied. Later votes rarely look like that (2.3% of
# those dated "9 years ago"), so the voting form of that period most likely did not ask for a stance.
OLD_FORM_VOTE_TIME = "10 years ago"
OTHER_CRITERIA = (
    "Who had better conduct",
    "Had better spelling and grammar",
    "Made more convincing arguments",
    "Used the most reliable sources",
)

DELTA_SYMBOL = re.compile(r"[∆Δ]|&(?:amp;)?#8710;|!delta", re.IGNORECASE)
DELTA_MENTION = re.compile(r"[∆Δ]|&(?:amp;)?#8710;|\bdelta", re.IGNORECASE)
MISSING = (None, "", "[deleted]", "[removed]")
BOTS = ("DeltaBot", "AutoModerator")
# a line that starts with "Edit:", "EDIT2 -", "**Update**", "Further edit:", ... up to the end of its paragraph
EDIT_NOTE = re.compile(r"(?ims)^(?:&gt;|[ \t>*_#(\[\-])*(?:\w+ )?(?:edit(?:ed|s)?|update[ds]?|eta)\s*#?\d*\b\s*[:\-–—*)\]].*?(?=\n\s*\n|\Z)")
MOD_FOOTNOTE = re.compile(r"(?is)[_\s]*(?:&gt;|>)?\s*\*?\s*(?:Hello, [^\n]{0,40}?[.!]\s*)?This is a footnote from (?:the |your )(?:CMV )?moderators.*\Z")

def split_of(group_id):
    """Deterministic split for a CMV post or DDO debate, so all of its rows land in the same split
    and every config built from the same source shares the assignment.
    """
    h = int(hashlib.md5(f"{SEED}:{group_id}".encode()).hexdigest(), 16) % 1000 / 1000
    if h < TEST_SIZE:
        return "test"
    if h < TEST_SIZE + VAL_SIZE:
        return "validation"
    return "train"

def to_splits(rows, label_names=None):
    """Rows (dicts with a 'split' key) -> DatasetDict(train, validation, test), with a ClassLabel
    'label' if label_names is given.
    """
    columns = defaultdict(lambda: defaultdict(list))
    for row in rows:
        split = row.pop("split")
        for k, v in row.items():
            columns[split][k].append(v)
    splits = {name: Dataset.from_dict(dict(columns[name])) for name in ("train", "validation", "test")}
    if label_names:
        splits = {name: ds.cast_column("label", ClassLabel(names=label_names)) for name, ds in splits.items()}
    return DatasetDict(splits)

def build_cmv(path):
    """T1. Webis-CMV-20 pairs.jsonl -> {original, reply, label, pair_id, post_id}, two rows per pair.

    Pairs are split by post, so a post's pairs never straddle train and test; score a pair by
    whether its delta row outscores its no-delta row. Pairs whose reply was written by the OP
    (21 no-delta branches) are dropped, since OPs don't award themselves deltas.
    """
    rows = []
    with open(path) as fh:
        for pair_id, line in enumerate(fh):
            r = json.loads(line)

            s = r["submission"]
            op = s.get("author")
            if op in MISSING or op in (r["delta_comment"]["author"], r["nodelta_comment"]["author"]):
                continue
            original = (s.get("title", "") + "\n\n" + s.get("selftext", "")).strip()
            split = split_of(op)
            
            for key, label in (("delta_comment", 1), ("nodelta_comment", 0)):
                reply = "\n\n".join(c.get("body", "") for c in r[key]["comments"]).strip()
                rows.append({"original": original, "reply": reply, "label": label,
                             "pair_id": pair_id, "post_id": r["submission_id"], "split": split})
    return {"cmv": to_splits(rows, ["nodelta", "delta"])}

def build_cmv_discussion(path):
    """T1 with the OP's side of each exchange. Webis-CMV-20 pairs.jsonl, plus threads.jsonl in the same
    folder -> cmv_discussion and cmv_discussion_op_only, the pairs, labels, pair_ids and splits of cmv.

    A Webis branch holds only the challenger's comments (the top-level reply and that author's later
    comments under it, ending at the comment that earned the delta); the OP's replies between them are
    left out. Here they are put back from threads.jsonl: the OP's comments that answer one of the
    challenger's comments in the branch, written before its last comment, so the OP's award (written
    after the delta comment) is never included; OP comments with a delta symbol are dropped too.
    cmv_discussion  the exchange in time order, one "Challenger: ..." / "OP: ..." turn per comment
    cmv_discussion_op_only  only the OP's turns ("" when the OP never answered), a baseline for how much
                    the OP's reactions alone give away
    Rows get n_op_turns. A pair whose post or comments are missing from threads.jsonl keeps the challenger's
    comments as they are in pairs.jsonl. Comment bodies are raw, as in cmv.
    """
    threads_path = os.path.join(os.path.dirname(path), "threads.jsonl")
    with open(path) as fh:
        pairs = [json.loads(line) for line in fh]
    wanted = {r["submission_id"] for r in pairs}  # "t3_..." in both files
    threads = {}  # post id -> {comment id: (comment, parent id)}
    with open(threads_path) as fh:
        for line in fh:
            s = json.loads(line)
            if s["id"] in wanted:
                threads[s["id"]] = {c["id"]: (c, None if p is None else p["id"]) for c, p in cmv_comments(s.get("comments"))}
    rows = {"cmv_discussion": [], "cmv_discussion_op_only": []}
    for pair_id, r in enumerate(pairs):
        s = r["submission"]
        op = s.get("author")
        if op in MISSING or op in (r["delta_comment"]["author"], r["nodelta_comment"]["author"]):
            continue  # the same pairs as cmv
        original = (s.get("title", "") + "\n\n" + s.get("selftext", "")).strip()
        split = split_of(op)
        thread = threads.get(r["submission_id"], {})
        for key, label in (("delta_comment", 1), ("nodelta_comment", 0)):
            branch = r[key]["comments"]
            ids = {c["id"] for c in branch}
            end = max(float(c["created_utc"]) for c in branch)
            op_turns = [c for c, parent in thread.values() if parent in ids and c.get("author") == op
                        and c.get("body") not in MISSING and float(c["created_utc"]) < end
                        and not DELTA_SYMBOL.search(c.get("body") or "")]
            turns = sorted([("Challenger", c) for c in branch] + [("OP", c) for c in op_turns],
                           key=lambda t: float(t[1]["created_utc"]))
            common = {"label": label, "pair_id": pair_id, "post_id": r["submission_id"], "split": split,
                      "original": original, "n_op_turns": len(op_turns)}
            rows["cmv_discussion"].append({**common, "reply": "\n\n".join(
                f"{who}: {c.get('body', '').strip()}" for who, c in turns)})
            rows["cmv_discussion_op_only"].append({**common, "reply": "\n\n".join(
                f"OP: {c.get('body', '').strip()}" for c in sorted(op_turns, key=lambda c: float(c["created_utc"])))})
    return {name: to_splits(r, ["nodelta", "delta"]) for name, r in rows.items()}

def debate_transcript(d):
    """Rounds as 'Round i' blocks of 'Pro: ...' / 'Con: ...' turns, dropping empty turns and the
    placeholder text 'forfeit' that DDO stores for a skipped turn.
    """
    rounds = []
    for i, rnd in enumerate(d.get("rounds", []), 1):
        turns = [f"{t['side']}: {t['text'].strip()}" for t in rnd
                 if (t.get("text") or "").strip().lower() not in ("", "forfeit")]
        if turns:
            rounds.append(f"Round {i}\n" + "\n\n".join(turns))
    return "\n\n".join(rounds)

def stance(votes_map, positions, field):
    """Side ('Pro', 'Con' or 'Tie') a voter marked for `field`, or None if not exactly one is marked."""
    sides = [("Tie" if name == "Tied" else positions.get(name))
             for name, marks in votes_map.items() if marks.get(field) is True]
    return sides[0] if len(sides) == 1 else None

def build_ddo_votes(path):
    """T2. debates.json -> one row per audience vote, in two configs:

    ddo_switch    voters with a side before and after the debate; label stayed / switched
    ddo_undecided voters tied before the debate; label tie / pro / con after it

    Side-to-tie votes are dropped, matching the proposal's ~66k decided votes. So are votes by the
    debaters themselves, repeat votes, and votes without before/after stances. `filled_other_criteria`
    flags voters who marked a debater on another criterion, since a pre-debate tie can mean "skipped".

    ddo_undecided also drops tied-before votes cast under the old voting form (see OLD_FORM_VOTE_TIME):
    their tie is a blank, not an answer. ddo_switch keeps its few votes from that period, because a
    voter who marked a side before and after was asked the question.
    """
    switch, undecided = [], []
    old_form_ties = 0
    with open(path, "rb") as fh:
        for debate_id, d in ijson.kvitems(fh, ""):
            positions = {d.get("participant_1_name"): d.get("participant_1_position"),
                         d.get("participant_2_name"): d.get("participant_2_position")}
            title = (d.get("title", "") or "").strip()
            year = int(d["start_date"].split("/")[-1]) if d.get("start_date") else None
            transcript = None
            seen = set()
            for v in d.get("votes", []):
                voter = v.get("user_name")
                if voter in positions or voter in seen:
                    continue
                seen.add(voter)
                votes_map = v.get("votes_map") or {}
                before = stance(votes_map, positions, BEFORE)
                after = stance(votes_map, positions, AFTER)
                if before is None or after is None or (before != "Tie" and after == "Tie"):
                    continue
                if transcript is None:
                    transcript = debate_transcript(d)
                if not transcript:
                    break
                if before == "Tie" and (v.get("time") or "").strip() == OLD_FORM_VOTE_TIME:
                    old_form_ties += 1
                    continue
                row = {
                    "original": f"Resolution: {title}\nVoter's side before the debate: {before}",
                    "reply": transcript,
                    "debate_id": debate_id, "voter": voter, "before": before, "after": after, "year": year,
                    "filled_other_criteria": any(marks.get(c) is True for name, marks in votes_map.items()
                                                 if name != "Tied" for c in OTHER_CRITERIA),
                    "split": split_of(debate_id),
                }
                if before == "Tie":
                    undecided.append({**row, "label": {"Tie": 0, "Pro": 1, "Con": 2}[after]})
                else:
                    switch.append({**row, "label": int(after != before)})
    print(f"[ddo_undecided] left out {old_form_ties} tied-before votes cast under the old voting form")
    return {"ddo_switch": to_splits(switch, ["stayed", "switched"]),
            "ddo_undecided": to_splits(undecided, ["tie", "pro", "con"])}

def cmv_comments(comments, parent=None):
    """Every comment of a CMV thread with its parent comment (None at the top level)."""
    for c in comments or []:
        yield c, parent
        yield from cmv_comments(c.get("children"), c)

def cmv_clean(text):
    """CMV text without "Edit:" notes (written after the discussion started) and without the
    paragraphs that mention a delta, either of which can give the outcome away.
    """
    paragraphs = (p.strip() for p in re.split(r"\n\s*\n", EDIT_NOTE.sub("", text)))
    return "\n\n".join(p for p in paragraphs if p and not DELTA_MENTION.search(p))

def cmv_matched_turns(threads):
    """{post_id: turns to keep} for the no-delta threads of cmv_thread_matched, from
    (post_id, label, n_comments) of every cmv_thread row.

    Each delta thread's turn count is handed to one no-delta thread that has at least that many
    turns, longest counts first, picking at random (seeded) among the threads long enough. Kept
    no-delta threads then have the turn counts of real delta threads, so the two classes match in
    length; a count with no thread long enough is skipped, and no-delta threads left over are dropped.
    """
    threads = list(threads)
    targets = sorted((n for _, label, n in threads if label == 1), reverse=True)
    nodelta = sorted(((n, post_id) for post_id, label, n in threads if label == 0), reverse=True)
    rng, pool, added, keep = random.Random(SEED), [], 0, {}
    for target in targets:
        while added < len(nodelta) and nodelta[added][0] >= target:
            pool.append(nodelta[added][1])
            added += 1
        if pool:
            i = rng.randrange(len(pool))
            pool[i], pool[-1] = pool[-1], pool[i]
            keep[pool.pop()] = target
    return keep

THREAD_TOP_K = 10  # comments kept per thread in the cmv_thread_own_history_top10 configs

def cmv_named(turns, op):
    """Turns (author, text, ...) as "OP: ..." / "User 3: ..." lines, users numbered in order of appearance."""
    users = {}
    return "\n\n".join(("OP" if author == op else "Deleted user" if author in MISSING
                         else f"User {users.setdefault(author, len(users) + 1)}") + f": {text}" for author, text, *_ in turns)

def cmv_thread_rows(path, keep_turns=None, count_op=True):
    """The cmv_thread rows of threads.jsonl (see build_cmv_thread), one post at a time.

    With keep_turns (from cmv_matched_turns), a no-delta thread is cut to its assigned turn count,
    or left out if it has none; kept rows get a `truncated` flag.
    With count_op=False only the other users' comments count: n_comments and keep_turns are in
    those, a thread needs at least one, and rows get `reply_others`, the thread without the OP's turns,
    `reply_top`, its THREAD_TOP_K highest-scored comments (in time order, users numbered afresh), and
    `winner_in_top`, whether a comment that earned a confirmed delta is among them.
    """
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            op = s.get("author")
            if op in MISSING or s.get("selftext") == "[removed]" or (s.get("link_flair_text") or "").lower().startswith("removed"):
                continue
            comments = list(cmv_comments(s.get("comments")))
            answered = [(c, parent) for c, parent in comments
                        if c.get("author") == "DeltaBot" and parent is not None and parent.get("author") == op]
            delta = any((c.get("body") or "").startswith("Confirmed") for c, _ in answered)
            # the discussion stops at the OP's first award attempt: a comment of theirs with a delta
            # symbol or an answer from DeltaBot (confirmed or rejected)
            attempts = [parent for _, parent in answered] + [c for c, _ in comments
                                                             if c.get("author") == op and DELTA_SYMBOL.search(c.get("body") or "")]
            cutoff = min((float(c["created_utc"]) for c in attempts), default=float("inf"))
            winners = {award["parent_id"].split("_", 1)[1] for bot, award in answered
                       if (bot.get("body") or "").startswith("Confirmed")}
            turns = []
            for c, _ in sorted(comments, key=lambda pair: float(pair[0]["created_utc"])):
                author = c.get("author")
                if author in BOTS or c.get("body") in MISSING or float(c["created_utc"]) >= cutoff:
                    continue
                text = cmv_clean(c["body"])
                if text:
                    turns.append((author, text, float(c.get("score") or 0), c["id"] in winners))
            counted = [i for i, turn in enumerate(turns) if count_op or turn[0] != op]
            if not counted:
                continue  # nothing was said before the outcome
            truncated = False
            # a delta thread stops before the award, a no-delta thread usually runs to its end; cutting
            # the latter to a delta thread's turn count stops length from giving the label away
            if keep_turns is not None and not delta:
                if s["id"] not in keep_turns:
                    continue
                truncated = keep_turns[s["id"]] < len(counted)
                if truncated:
                    turns, counted = turns[:counted[keep_turns[s["id"]]]], counted[:keep_turns[s["id"]]]
            body = "" if s.get("selftext") in MISSING else MOD_FOOTNOTE.sub("", s["selftext"])
            row = {"original": ((s.get("title") or "") + "\n\n" + cmv_clean(body)).strip(), "reply": cmv_named(turns, op),
                   "label": int(delta), "post_id": s["id"], "author": op,
                   "created_utc": int(float(s["created_utc"])), "n_comments": len(counted), "split": split_of(op)}
            if not count_op:
                others = [turn for turn in turns if turn[0] != op]
                row["reply_others"] = cmv_named(others, op)
                top = sorted(sorted(range(len(others)), key=lambda i: -others[i][2])[:THREAD_TOP_K])  # ties keep time order
                row["reply_top"] = cmv_named([others[i] for i in top], op)
                row["winner_in_top"] = any(others[i][3] for i in top)
            if keep_turns is not None:
                row["truncated"] = truncated
            yield row

def build_cmv_thread(path, matched=False):
    """CMV thread outcome. Webis-CMV-20 threads.jsonl -> cmv_thread, one row per post that was not
    removed, has a known author and at least one comment:
    {original, reply, label, post_id, author, created_utc, n_comments}.

    original  title + selftext, without the moderator footnote
    reply     the discussion in time order, one "OP: ..." / "User 3: ..." turn per comment
    label     delta if DeltaBot confirmed a delta the OP awarded (the `delta` field is empty before 2015)

    The discussion stops right before the OP's first award attempt: their first comment that has a
    delta symbol or that DeltaBot answered (confirmed or rejected). A delta thread therefore holds
    the comment that earned the delta, but not the award or anything after it. A no-delta thread
    usually has no attempt and keeps every comment, so the two classes differ in length and in how
    they end: compare a model against n_comments alone. Bot comments, "Edit:" notes and paragraphs
    that mention a delta are removed. Split by post like cmv, so a post is in the same split in
    both configs.
    Rows are streamed to the datasets cache, since the threads do not fit in memory.

    matched=True builds cmv_thread_matched instead: every delta thread's turn count is handed to
    one no-delta thread with at least that many turns (see cmv_matched_turns), which is cut to it;
    no-delta threads left without a count are dropped. Both classes then have the same turn-count
    distribution, and rows have truncated=True if anything was cut. This takes a second pass over
    the file to collect every thread's turn count first.
    """
    gen_kwargs, name = {"path": path}, "cmv_thread"
    if matched:
        keep_turns = cmv_matched_turns((r["post_id"], r["label"], r["n_comments"]) for r in cmv_thread_rows(path))
        print(f"[cmv_thread_matched] {len(keep_turns)} no-delta threads matched to a delta thread's turn count")
        gen_kwargs, name = {"path": path, "keep_turns": keep_turns}, "cmv_thread_matched"
    ds = Dataset.from_generator(cmv_thread_rows, gen_kwargs=gen_kwargs)
    ds = ds.cast_column("label", ClassLabel(names=["nodelta", "delta"]))
    splits = list(ds["split"])
    return {name: DatasetDict({
        name: ds.select([i for i, s in enumerate(splits) if s == name]).remove_columns("split")
        for name in ("train", "validation", "test")
    })}

HISTORY_CHARS = 40_000  # history kept per post: a little more than ModernBERT's 8,192 tokens can hold
HISTORY_TAGS = {"post": "[post]", "own_thread_comment": "[reply in own thread]", "comment": "[comment]"}

def cmv_clean_post(s, clean=cmv_clean):
    """Title and cleaned body of a CMV post, as in cmv_thread: no moderator footnote, "Edit:" notes
    or paragraphs that mention a delta; a deleted or removed body is left out.
    """
    body = "" if s.get("selftext") in MISSING else MOD_FOOTNOTE.sub("", s["selftext"])
    return ((s.get("title") or "") + "\n\n" + clean(body)).strip()

def cmv_written(path, ops, kinds=tuple(HISTORY_TAGS), exchanges=False):
    """What the given OPs wrote in r/changemyview, per OP and oldest first, as
    (created, edit time or None, tagged cleaned text). `kinds` limits it to some of post,
    own_thread_comment and comment. One pass over threads.jsonl.

    With exchanges=True a reply in the OP's own thread is written with the comment it answers in
    front, as "User: ..." then "OP: ..." (the speaker names of the thread), and the texts keep their
    "Edit:" notes and delta paragraphs: in the history those show when the OP conceded before.
    """
    clean = str.strip if exchanges else cmv_clean
    written = defaultdict(list)
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            texts = [("post", s, cmv_clean_post(s, clean))] if s.get("author") in ops else []
            for c, parent in cmv_comments(s.get("comments")):
                if c.get("author") in ops and c.get("body") not in MISSING:
                    own, text = c["author"] == s.get("author"), clean(c["body"])
                    if exchanges and own and text:
                        answers_user = (parent is not None and parent.get("body") not in MISSING
                                        and parent.get("author") not in BOTS + (c["author"],))
                        text = (f"User: {clean(parent['body'])}\n\n" if answers_user else "") + f"OP: {text}"
                    texts.append(("own_thread_comment" if own else "comment", c, text))
            for kind, item, text in texts:
                edited = item.get("edited")  # False, the edit time, or True when the time is unknown
                if text and edited is not True and kind in kinds:
                    written[item["author"]].append((float(item["created_utc"]), float(edited) if edited else None,
                                                    f"{HISTORY_TAGS[kind]} {text}"))
    for items in written.values():
        items.sort(key=lambda item: item[0])
    return written

def cmv_history_before(items, created_utc):
    """(text, number of texts) of an OP's history for a post created at created_utc: their texts
    written before it and not edited at or after it (the stored text is the edited version), oldest
    first, keeping the newest up to HISTORY_CHARS; "[no history]" if there is nothing.
    """
    kept, size = [], 0
    for created, edited, text in reversed(items):  # newest first
        if created >= created_utc or (edited is not None and edited >= created_utc):
            continue
        if kept and size + len(text) > HISTORY_CHARS:
            break
        kept.append(text)
        size += len(text)
    return "\n\n".join(reversed(kept)) or "[no history]", len(kept)

def cmv_thread_history_rows(path):
    """The cmv_thread_history rows (see build_cmv_thread_history), one post at a time. Reads
    threads.jsonl three times: the delta threads' turn counts and the OPs, the OPs' texts, the rows.
    """
    first = [(r["author"], r["post_id"], r["label"], r["n_comments"]) for r in cmv_thread_rows(path)]
    keep_turns = cmv_matched_turns(row[1:] for row in first)
    written = cmv_written(path, {row[0] for row in first})
    for row in cmv_thread_rows(path, keep_turns):
        history, row["n_history"] = cmv_history_before(written[row["author"]], row["created_utc"])
        row["original"] = f"{history} [SEP] {row['original']}"
        yield row

def build_cmv_thread_history(path):
    """Thread + listener. Webis-CMV-20 threads.jsonl -> cmv_thread_history: the rows of
    cmv_thread_matched with the OP's earlier history written in front of the post:
    {original, reply, label, post_id, author, created_utc, n_comments, truncated, n_history}.

    original  what the OP wrote in r/changemyview before this post (oldest first, each text tagged
              [post], [reply in own thread] or [comment]; "[no history]" if nothing), then
              " [SEP] ", then the post. [SEP] is ModernBERT's separator, so the model reads
              history [SEP] post [SEP] thread.
    reply     the discussion up to the OP's first award attempt, length-matched as in cmv_thread_matched
    label     delta if DeltaBot confirmed a delta the OP awarded

    Only texts written before the post and not edited at or after it are used, so nothing from
    this post's discussion is in the history, and n_history counts them. Train with
    --truncation-side left: an over-long input then loses its oldest history and its oldest
    comments first, and the post, at the end of original, is kept. Split by OP.
    """
    ds = Dataset.from_generator(cmv_thread_history_rows, gen_kwargs={"path": path})
    ds = ds.cast_column("label", ClassLabel(names=["nodelta", "delta"]))
    splits = list(ds["split"])
    return {"cmv_thread_history": DatasetDict({
        name: ds.select([i for i, s in enumerate(splits) if s == name]).remove_columns("split")
        for name in ("train", "validation", "test")
    })}

EXCHANGE_CHARS = 1_200  # each side of a curated exchange is cut to this many characters
CURATED_TITLES = 20  # newest earlier post titles kept per curated history
TOKENIZER = "answerdotai/ModernBERT-base"  # the model scripts/train_delta.py trains
MAX_TOKENS = 8_192  # the most ModernBERT reads: a curated history fills what the post and thread leave of it
CURATED_MIN_TOKENS = 2_000  # history kept even when the post and thread alone fill MAX_TOKENS

def cmv_listener(path, ops):
    """What a curated history is made of, per OP, from one pass over threads.jsonl:

    posts      (created, title) of every post; titles cannot be edited on Reddit
    awards     (time DeltaBot confirmed it, in their own post?) of every delta they awarded
    exchanges  (created, edit time or None, challenge score, was an award, text) of every reply of
               theirs in their own thread to another user's comment, as "User: ..." then "OP: ...",
               each side cut to EXCHANGE_CHARS and keeping "Edit:" notes and delta awards
    """
    clip = lambda text: text.strip() if len(text.strip()) <= EXCHANGE_CHARS else text.strip()[:EXCHANGE_CHARS] + " …"
    listener = defaultdict(lambda: {"posts": [], "awards": [], "exchanges": []})
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            op = s.get("author")
            if op in ops and (s.get("title") or "").strip():
                listener[op]["posts"].append((float(s["created_utc"]), s["title"].strip()))
            for c, parent in cmv_comments(s.get("comments")):
                author = c.get("author")
                if author not in ops or c.get("body") in MISSING:
                    continue
                confirmed = [float(d["created_utc"]) for d in c.get("children") or []
                             if d.get("author") == "DeltaBot" and (d.get("body") or "").startswith("Confirmed")]
                if confirmed:
                    listener[author]["awards"].append((min(confirmed), author == op))
                edited = c.get("edited")  # False, the edit time, or True when the time is unknown
                if (author == op and edited is not True and parent is not None and parent.get("body") not in MISSING
                        and parent.get("author") not in BOTS + (op,)):
                    listener[author]["exchanges"].append((float(c["created_utc"]), float(edited) if edited else None,
                                                          float(parent.get("score") or 0), bool(confirmed),
                                                          f"User: {clip(parent['body'])}\n\nOP: {clip(c['body'])}"))
    return listener

def cmv_curated_history(info, created_utc, budget, n_tokens):
    """(text, number of exchanges and titles) of a curated history for a post created at created_utc,
    from cmv_listener, using only what was written (and not edited) before it, in at most `budget`
    tokens as counted by n_tokens(text):

    [exchange] ...           past exchanges, as many as fit: delta awards first, then the replies
                             to the highest-scored challenges, weakest first in the text
    [earlier post titles] ...  the newest CURATED_TITLES titles of their earlier posts
    [summary] Earlier posts: 5. Deltas they awarded before: 3 (2 in their own posts).

    The strongest evidence is last, next to the post, so cutting from the left drops the weakest first.
    """
    titles = [title for created, title in info["posts"] if created < created_utc][-CURATED_TITLES:]
    n_posts = sum(created < created_utc for created, _ in info["posts"])
    awards = [own for confirmed, own in info["awards"] if confirmed < created_utc]
    exchanges = sorted((award, score, created, text) for created, edited, score, award, text in info["exchanges"]
                       if created < created_utc and (edited is None or edited < created_utc))
    tail = ([f"[earlier post titles] {' | '.join(titles)}"] if titles else []) + [
        f"[summary] Earlier posts: {n_posts}. Deltas they awarded before: {len(awards)} ({sum(awards)} in their own posts)."]
    kept, left = [], budget - n_tokens("\n\n".join(tail))
    for exchange in reversed(exchanges):  # strongest first; one too long is skipped for weaker ones that fit
        size = n_tokens(f"[exchange] {exchange[3]}\n\n")
        if size <= left:
            kept.append(exchange)
            left -= size
    return "\n\n".join([f"[exchange] {text}" for *_, text in reversed(kept)] + tail), len(kept) + len(titles)

def cmv_thread_own_history_rows(path, curated=False):
    """The cmv_thread_own_history rows (see build_cmv_thread_own_history), one post at a time.
    Reads threads.jsonl three times: every thread's comment count, the OPs' texts, the rows.
    With curated=True the history is the curated one (cmv_curated_history; one more pass).
    """
    first = [(r["author"], r["post_id"], r["label"], r["n_comments"], r["created_utc"])
             for r in cmv_thread_rows(path, count_op=False)]
    written = cmv_written(path, {row[0] for row in first}, kinds=("post", "own_thread_comment"), exchanges=True)
    with_history = {post_id for author, post_id, _, _, created in first if cmv_history_before(written[author], created)[1]}
    keep_turns = cmv_matched_turns(row[1:4] for row in first if row[1] in with_history)  # matched among the kept posts only
    if curated:
        listener = cmv_listener(path, {row[0] for row in first})
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        tok.model_max_length = 10**9  # only counting here; no warning for long threads
        n_tokens = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])
    for row in cmv_thread_rows(path, keep_turns, count_op=False):
        if row["post_id"] in with_history:
            if curated:
                # the reply of the curated config is the other users' comments; 8 tokens for the separators
                budget = max(CURATED_MIN_TOKENS, MAX_TOKENS - n_tokens(row["original"]) - n_tokens(row["reply_others"]) - 8)
                history, row["n_history"] = cmv_curated_history(listener[row["author"]], row["created_utc"], budget, n_tokens)
            else:
                history, row["n_history"] = cmv_history_before(written[row["author"]], row["created_utc"])
            row["original"] = f"{history} [SEP] {row['original']}"
            yield row

def build_cmv_thread_own_history(path, top=False):
    """Listener vs. arguments, on posts whose OP has a history. Webis-CMV-20 threads.jsonl -> three
    configs with the same rows, columns as cmv_thread_history:

    cmv_thread_own_history          original = history [SEP] post, reply = the other users' comments
    cmv_thread_own_history_base     original = post,               reply = the other users' comments
    cmv_thread_own_history_replies  original = post,               reply = the thread with the OP's replies

    The history is the listener: the OP's earlier posts and their replies in their own threads,
    each reply after the comment it answers ("User: ..." then "OP: ..."), with "Edit:" notes and
    delta awards kept, since those show when the OP conceded before. The thread is the arguments:
    without the OP's turns, the model has to tell from the history how this OP reacts. Posts whose
    OP has no history are left out, and the number of other users' comments (n_comments) is
    matched between the classes as in cmv_thread_matched.

    base vs. the first config shows what the history adds; replies vs. base shows what the OP's
    replies in the current thread are worth; replies vs. the first shows whether the history
    makes up for them.

    top=True builds two configs on the same posts with only the THREAD_TOP_K highest-scored other
    users' comments of each thread (in time order) instead:

    cmv_thread_own_history_top10       original = history [SEP] post, reply = the top comments
    cmv_thread_own_history_top10_base  original = post,               reply = the top comments

    In train only, delta threads whose delta-earning comment is not among the top comments are
    dropped, together with one no-delta training thread with the same number of kept comments each,
    so the comment counts stay matched; validation and test keep every post. The scores are the
    final ones, counted after the award, so the selection uses some of the outcome: report these as
    an optimistic estimate. `winner_in_top` is kept as a column for analysis.
    """
    ds = Dataset.from_generator(cmv_thread_own_history_rows, gen_kwargs={"path": path})
    ds = ds.cast_column("label", ClassLabel(names=["nodelta", "delta"]))
    without_history = lambda row: {"original": row["original"].rsplit(" [SEP] ", 1)[1]}
    splits, drop = list(ds["split"]), set()
    if top:
        ds = ds.map(lambda row: {"reply": row["reply_top"], "n_comments": min(row["n_comments"], THREAD_TOP_K)})
        labels, counts, in_top = ds["label"], ds["n_comments"], ds["winner_in_top"]
        nodelta = defaultdict(list)
        for i, (split, label) in enumerate(zip(splits, labels)):
            if split == "train" and label == 0:
                nodelta[counts[i]].append(i)
        rng = random.Random(SEED)
        for i, (split, label) in enumerate(zip(splits, labels)):
            if split == "train" and label == 1 and not in_top[i]:
                drop.add(i)
                if nodelta[counts[i]]:  # one no-delta thread with the same comment count
                    drop.add(nodelta[counts[i]].pop(rng.randrange(len(nodelta[counts[i]]))))
        print(f"[cmv_thread_own_history_top{THREAD_TOP_K}] dropped {len(drop)} training rows "
              f"({sum(labels[i] for i in drop)} delta threads without the delta comment in the top {THREAD_TOP_K})")
        configs = ((f"cmv_thread_own_history_top{THREAD_TOP_K}", ds),
                   (f"cmv_thread_own_history_top{THREAD_TOP_K}_base", ds.map(without_history)))
    else:
        others = ds.map(lambda row: {"reply": row["reply_others"]})
        configs = (("cmv_thread_own_history", others),
                   ("cmv_thread_own_history_base", others.map(without_history)),
                   ("cmv_thread_own_history_replies", ds.map(without_history)))
    unused = ["split", "reply_others", "reply_top"] + ([] if top else ["winner_in_top"])
    return {name: DatasetDict({
        split: d.select([i for i, s in enumerate(splits) if s == split and i not in drop]).remove_columns(unused)
        for split in ("train", "validation", "test")
    }) for name, d in configs}

def build_cmv_thread_own_history_curated(path):
    """cmv_thread_own_history with a curated history: the same rows, labels and reply (the other users'
    comments), and original = curated history [SEP] post (see cmv_curated_history). The history fills
    what the post and thread leave of MAX_TOKENS, and gets CURATED_MIN_TOKENS when they leave less;
    then --truncation-side left cuts the oldest comments of the thread. Compare it with
    cmv_thread_own_history (the full history) and cmv_thread_own_history_base (no history).
    """
    ds = Dataset.from_generator(cmv_thread_own_history_rows, gen_kwargs={"path": path, "curated": True})
    ds = ds.cast_column("label", ClassLabel(names=["nodelta", "delta"])).map(lambda row: {"reply": row["reply_others"]})
    splits = list(ds["split"])
    return {"cmv_thread_own_history_curated": DatasetDict({
        split: ds.select([i for i, s in enumerate(splits) if s == split]).remove_columns(
            ["split", "reply_others", "reply_top", "winner_in_top"])
        for split in ("train", "validation", "test")
    })}

VOTE_PAIRS_PER_POST = 2  # pairs kept per post, no reply in two of them, so big threads do not dominate

def cmv_vote_pairs_rows(path):
    """The cmv_vote_pairs rows (see build_cmv_vote_pairs), two per pair, one post at a time."""
    rng, pair_id = random.Random(SEED), 0
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            op = s.get("author")
            if op in MISSING or s.get("selftext") == "[removed]" or (s.get("link_flair_text") or "").lower().startswith("removed"):
                continue
            replies = [(float(c["score"]), float(c["created_utc"]), cmv_clean(c["body"])) for c in s.get("comments") or []
                       if c.get("author") not in (op, *BOTS, *MISSING) and c.get("body") not in MISSING and c.get("score") is not None]
            replies = [reply for reply in replies if reply[2]]
            # a reply is preferred if it has at least twice the other's score although it was written later
            candidates = [(a, b) for a, (score_a, time_a, _) in enumerate(replies)
                          for b, (score_b, time_b, _) in enumerate(replies) if time_a > time_b and score_a >= 2 * max(score_b, 1)]
            rng.shuffle(candidates)
            used, post = set(), cmv_clean_post(s)
            for a, b in candidates:
                if len(used) == 2 * VOTE_PAIRS_PER_POST:
                    break
                if a in used or b in used:
                    continue
                used |= {a, b}
                for i, label in ((a, 1), (b, 0)):
                    yield {"original": post, "reply": replies[i][2], "label": label, "pair_id": pair_id,
                           "post_id": s["id"], "score": int(replies[i][0]), "split": split_of(op)}
                pair_id += 1

def build_cmv_vote_pairs(path):
    """Votes as auxiliary training for T1. Webis-CMV-20 threads.jsonl -> cmv_vote_pairs, in the format
    of cmv: {original, reply, label, pair_id, post_id, score}, two rows per pair.

    original  the post (title + selftext, cleaned as in cmv_thread)
    reply     one top-level reply by another user than the OP, cleaned the same way
    label     higher / lower: of two replies to the same post, the one with at least twice the
              other's score although it was written later (so its votes are not just from being
              seen first), as in Stanford's SHP dataset

    Up to VOTE_PAIRS_PER_POST pairs per post, picked at random (seeded) with no reply in two pairs.
    Split by OP with split_of, as cmv, so a model trained on the train split has seen no post of a
    cmv validation or test OP. Train on it with scripts/train_delta.py, then fine-tune that model on
    cmv. The scores are final, so a reply that earned a delta has the votes that came with it.
    """
    ds = Dataset.from_generator(cmv_vote_pairs_rows, gen_kwargs={"path": path})
    ds = ds.cast_column("label", ClassLabel(names=["lower", "higher"]))
    splits = list(ds["split"])
    return {"cmv_vote_pairs": DatasetDict({
        split: ds.select([i for i, s in enumerate(splits) if s == split]).remove_columns("split")
        for split in ("train", "validation", "test")
    })}

VOTE_PAIRS_ALL_MIN_SCORE = 5  # points the higher reply of a vote pair needs, so 2 votes vs 1 is no pair
DELTA_PAIRS_TOP = 5  # a comment that earned a delta is paired with this many of its highest-scored siblings
PARENT_CHARS = EXCHANGE_CHARS  # each comment above a pair below the top level is cut to this many characters
CONTEXT_COMMENTS = 3  # comments above a pair (the parent and up to 2 more) shown after the post
VOTE_PAIRS_PER_REPLY = 20  # training pairs a reply can be in, so a few giant threads do not dominate
VOTE_PAIRS_MIN_WORDS = 11  # shorter replies ("Source?", a one-line joke) are in no pair: few make an argument
WORD = re.compile(r"[A-Za-z0-9']+")
VOTE_PAIRS_LENGTH_RATIO = 1.25  # cmv_vote_pairs_length_matched: the longer reply has at most this many times the other's words

def cmv_vote_pairs_all_rows(path, length_ratio=None):
    """The cmv_vote_pairs_all rows (see build_cmv_vote_pairs_all), one post at a time. With
    length_ratio, only pairs whose longer reply has at most length_ratio times the other's words."""
    def close_in_length(a, b):
        return length_ratio is None or max(a["words"], b["words"]) <= length_ratio * min(a["words"], b["words"])

    rng, pair_id = random.Random(SEED), 0
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            op = s.get("author")
            if op in MISSING or s.get("selftext") == "[removed]" or (s.get("link_flair_text") or "").lower().startswith("removed"):
                continue
            comments = list(cmv_comments(s.get("comments")))
            winners = {award["parent_id"].split("_", 1)[1] for bot, award in comments
                       if bot.get("author") == "DeltaBot" and award is not None and award.get("author") == op
                       and (bot.get("body") or "").startswith("Confirmed")}
            post, split = cmv_clean_post(s), split_of(op)
            # siblings: replies by other users than the OP to the same parent, the post (None) or a comment
            siblings = defaultdict(list)
            for c, parent in comments:
                if c.get("author") in (op, *BOTS, *MISSING) or c.get("body") in MISSING or c.get("score") is None:
                    continue
                text = cmv_clean(c["body"])
                words = len(WORD.findall(text))
                if words >= VOTE_PAIRS_MIN_WORDS:
                    siblings[None if parent is None else parent["id"]].append(
                        {"id": c["id"], "author": c["author"], "score": float(c["score"]),
                         "time": float(c["created_utc"]), "text": text, "words": words})
            parents = {c["id"]: (c, parent) for c, parent in comments}
            votes, deltas = [], []
            for parent_id, group in siblings.items():
                if parent_id is None:
                    context = post
                else:  # the replies answer this comment, so show it and up to 2 above it, nearest last
                    above, node = [], parents[parent_id][0]
                    while node is not None and len(above) < CONTEXT_COMMENTS:
                        body = node.get("body")
                        text = "" if body in MISSING else cmv_clean(body)
                        if text:
                            tag = "[comment by OP]" if node.get("author") == op else "[comment]"
                            above.append(f"{tag} {text[:PARENT_CHARS]}")
                        elif node["id"] == parent_id:
                            break  # the comment they answer is gone: no context
                        node = parents[node["id"]][1]  # a deleted comment further up is just skipped
                    if not above:
                        continue
                    context = "\n\n".join([post] + above[::-1])
                # a reply is preferred if it has at least twice the other's score although it was written later
                votes += [("votes", parent_id, context, a, b) for a in group for b in group if a["time"] > b["time"]
                          and a["score"] >= max(2 * max(b["score"], 1), VOTE_PAIRS_ALL_MIN_SCORE) and close_in_length(a, b)]
                for winner in (c for c in group if c["id"] in winners):
                    rivals = sorted((c for c in group if c["id"] not in winners and c["author"] != winner["author"]
                                     and close_in_length(winner, c)), key=lambda c: -c["score"])[:DELTA_PAIRS_TOP]
                    deltas += [("delta", parent_id, context, winner, rival) for rival in rivals]
            rng.shuffle(votes)
            used, kept = Counter(), []
            for pair in deltas + votes:  # delta pairs first, then the vote pairs in random order
                a, b = pair[3]["id"], pair[4]["id"]
                if split == "train":  # every pair, but no reply in more than VOTE_PAIRS_PER_REPLY of them
                    if used[a] < VOTE_PAIRS_PER_REPLY and used[b] < VOTE_PAIRS_PER_REPLY:
                        used[a] += 1
                        used[b] += 1
                        kept.append(pair)
                elif pair[0] == "delta":  # validation and test: every delta pair
                    kept.append(pair)
                elif sum(k[0] == "votes" for k in kept) < VOTE_PAIRS_PER_POST and not (used[a] or used[b]):
                    used[a] += 1  # and up to VOTE_PAIRS_PER_POST vote pairs a post, no reply in two
                    used[b] += 1
                    kept.append(pair)
            for kind, parent_id, context, higher, lower in kept:
                for c, label in ((higher, 1), (lower, 0)):
                    yield {"original": context, "reply": c["text"], "label": label, "pair_id": pair_id,
                           "post_id": s["id"], "score": int(c["score"]), "kind": kind,
                           "top_level": parent_id is None, "split": split}
                pair_id += 1

def build_cmv_vote_pairs_all(path, length_ratio=None):
    """More vote pairs for auxiliary T1 training, plus delta pairs. Webis-CMV-20 threads.jsonl ->
    cmv_vote_pairs_all: {original, reply, label, pair_id, post_id, score, kind, top_level}.
    With length_ratio (VOTE_PAIRS_LENGTH_RATIO) -> cmv_vote_pairs_length_matched instead: the same
    rules, but a pair's longer reply has at most length_ratio times the other's words (a delta reply's
    rivals are its highest-scored siblings among those), so reply length cannot pick the winner; in
    cmv_vote_pairs_all the longer reply wins about 69% of vote pairs.

    A pair is two replies by other users than the OP to the same parent: the post, or a comment at any
    depth of the thread, each at least VOTE_PAIRS_MIN_WORDS words long, since shorter ones are mostly
    questions, thanks or jokes, and the short ones that win their pair win as jokes. original is the
    post, followed for a comment parent by the CONTEXT_COMMENTS comments above the replies, nearest
    (the parent) last, each cut to PARENT_CHARS and tagged "[comment by OP]" or "[comment]", since a
    deep reply often answers a point made a level or two up. Only comments written before the replies
    are shown. Pairing only siblings compares replies to the same text, seen by the same readers; a
    deeper comment gets fewer votes for being deeper.
    kind votes  higher has at least twice the other's score and VOTE_PAIRS_ALL_MIN_SCORE points
                although it was written later (cmv_vote_pairs' rule, stricter)
    kind delta  higher earned a confirmed delta; lower is one of its DELTA_PAIRS_TOP highest-scored
                siblings by other authors that earned none, so votes alone do not pick the delta reply

    Two rows per pair, as cmv; train it with scripts/train_delta.py --pairwise, which compares the two
    replies of each pair, so a reply in several pairs gives several lessons (it beats one sibling and
    loses to another). The training split keeps every pair, with no reply in more than
    VOTE_PAIRS_PER_REPLY of them (delta pairs first); validation and test keep up to
    VOTE_PAIRS_PER_POST vote pairs per post with no reply in two, and every delta pair. Without
    --pairwise a reply in several pairs would be repeated rows. Split by OP with split_of, as cmv.
    The scores are final, so a reply that earned a delta has the votes that came with it.
    """
    ds = Dataset.from_generator(cmv_vote_pairs_all_rows, gen_kwargs={"path": path, "length_ratio": length_ratio})
    ds = ds.cast_column("label", ClassLabel(names=["lower", "higher"]))
    splits = list(ds["split"])
    name = "cmv_vote_pairs_length_matched" if length_ratio else "cmv_vote_pairs_all"
    configs = {name: DatasetDict({
        split: ds.select([i for i, s in enumerate(splits) if s == split]).remove_columns("split")
        for split in ("train", "validation", "test")
    })}
    if length_ratio:  # its delta pairs alone, the baseline for what the vote pairs add to delta prediction
        configs[f"{name}_delta"] = DatasetDict({split: d.filter(lambda kind: kind == "delta", input_columns="kind")
                                                for split, d in configs[name].items()})
    return configs

CASE_LABELS = ("top", "max", "relative")  # how a case's votes become one number, one config each
CASE_MIN_SIBLINGS = 2  # relative: a comment counts only with at least this many siblings to be ranked against
CASE_PRIOR = 2  # relative: pseudo-comments at the median (0.5) added to each case, so few comments stay near 0.5
CASE_MIN_GAP = 0.25  # relative: a vote pair needs this gap in the cases' relative scores

def cmv_case_pairs_rows(path, with_op=False, labels=CASE_LABELS):
    """The cmv_case_pairs_<label> rows (see build_cmv_case_pairs) of the given labels, one post at a time,
    each with a `config` field. With with_op, cmv_discussion_pairs_<label> rows instead: each case also
    holds the OP's replies to it, tagged as in cmv_discussion (see build_cmv_discussion_pairs)."""
    prefix = "cmv_discussion_pairs" if with_op else "cmv_case_pairs"
    rng, pair_id = random.Random(SEED), 0
    with open(path) as fh:
        for line in fh:
            s = json.loads(line)
            op = s.get("author")
            if op in MISSING or s.get("selftext") == "[removed]" or (s.get("link_flair_text") or "").lower().startswith("removed"):
                continue
            comments = list(cmv_comments(s.get("comments")))
            winners = {award["parent_id"].split("_", 1)[1] for bot, award in comments
                       if bot.get("author") == "DeltaBot" and award is not None and award.get("author") == op
                       and (bot.get("body") or "").startswith("Confirmed")}
            # percentile of each scored comment among its siblings (same parent, other non-bot authors)
            children = defaultdict(list)
            for c, parent in comments:
                if c.get("author") not in BOTS and c.get("score") is not None:
                    children[None if parent is None else parent["id"]].append(c)
            percentile = {}
            for group in children.values():
                if len(group) > CASE_MIN_SIBLINGS:
                    ranked = sorted(float(c["score"]) for c in group)
                    for c in group:
                        below = sum(x < float(c["score"]) for x in ranked)
                        ties = sum(x == float(c["score"]) for x in ranked) - 1
                        percentile[c["id"]] = (below + ties / 2) / (len(group) - 1)
            # a case: a top-level reply by another user than the OP and that author's later comments under
            # it, in time order, as T1's branches (no OP or third-party comments), cut after a delta comment
            cases = []
            for root in s.get("comments") or []:
                author = root.get("author")
                if author in (op, *BOTS, *MISSING) or root.get("body") in MISSING or root.get("score") is None:
                    continue
                own = sorted((c for c, _ in cmv_comments([root]) if c.get("author") == author
                              and c.get("body") not in MISSING and c.get("score") is not None),
                             key=lambda c: float(c["created_utc"]))
                won = next((i for i, c in enumerate(own) if c["id"] in winners), None)
                if won is not None:
                    own = own[:won + 1]
                text = "\n\n".join(c["body"] for c in own).strip()
                n_op = 0
                if with_op:  # as cmv_discussion: the OP's answers to these comments, before the last of them
                    ids, end = {c["id"] for c in own}, float(own[-1]["created_utc"])
                    op_turns = [c for c, parent in cmv_comments([root]) if c.get("author") == op and parent is not None
                                and parent["id"] in ids and c.get("body") not in MISSING
                                and float(c["created_utc"]) < end and not DELTA_SYMBOL.search(c.get("body") or "")]
                    n_op = len(op_turns)
                    turns = sorted([("Challenger", c) for c in own] + [("OP", c) for c in op_turns],
                                   key=lambda t: float(t[1]["created_utc"]))
                    text = "\n\n".join(f"{who}: {c.get('body', '').strip()}" for who, c in turns)
                words = len(WORD.findall(text))
                if words < VOTE_PAIRS_MIN_WORDS:
                    continue
                ranks = [percentile[c["id"]] for c in own if c["id"] in percentile]
                cases.append({"id": root["id"], "author": author, "time": float(root["created_utc"]), "text": text,
                              "words": words, "n": len(own), "n_op": n_op, "delta": won is not None,
                              "top": float(root["score"]), "max": max(float(c["score"]) for c in own),
                              "relative": (sum(ranks) + 0.5 * CASE_PRIOR) / (len(ranks) + CASE_PRIOR)})
            original = (s.get("title", "") + "\n\n" + s.get("selftext", "")).strip()
            split = split_of(op)
            close = lambda a, b: (max(a["words"], b["words"]) <= VOTE_PAIRS_LENGTH_RATIO * min(a["words"], b["words"])
                                  and abs(a["n"] - b["n"]) <= 1)
            # delta pairs, the same in all three configs: a case that earned a delta against the
            # DELTA_PAIRS_TOP highest-scored (by its top-level reply) close-in-size cases without one
            deltas = []
            for winner in (c for c in cases if c["delta"]):
                rivals = sorted((c for c in cases if not c["delta"] and c["author"] != winner["author"] and close(winner, c)),
                                key=lambda c: -c["top"])[:DELTA_PAIRS_TOP]
                deltas += [("delta", winner, rival) for rival in rivals]
            for label in labels:
                def better(a, b):
                    if label == "relative":
                        return a["relative"] >= b["relative"] + CASE_MIN_GAP
                    return a[label] >= max(2 * max(b[label], 1), VOTE_PAIRS_ALL_MIN_SCORE)
                # a case is preferred if its votes are clearly better although its top-level reply came later
                votes = [("votes", a, b) for a in cases for b in cases if not a["delta"] and not b["delta"]
                         and a["time"] > b["time"] and close(a, b) and better(a, b)]
                rng.shuffle(votes)
                used, kept = Counter(), []
                for pair in deltas + votes:  # as cmv_vote_pairs_all: caps in training, few vote pairs a post elsewhere
                    a, b = pair[1]["id"], pair[2]["id"]
                    if split == "train":
                        if used[a] < VOTE_PAIRS_PER_REPLY and used[b] < VOTE_PAIRS_PER_REPLY:
                            used[a] += 1
                            used[b] += 1
                            kept.append(pair)
                    elif pair[0] == "delta":
                        kept.append(pair)
                    elif sum(k[0] == "votes" for k in kept) < VOTE_PAIRS_PER_POST and not (used[a] or used[b]):
                        used[a] += 1
                        used[b] += 1
                        kept.append(pair)
                for kind, higher, lower in kept:
                    for c, value in ((higher, 1), (lower, 0)):
                        yield {"config": f"{prefix}_{label}", "original": original, "reply": c["text"],
                               "label": value, "pair_id": pair_id, "post_id": s["id"], "score": c[label],
                               "kind": kind, "n_comments": c["n"], "n_op_turns": c["n_op"], "split": split}
                    pair_id += 1

def build_cmv_case_pairs(path):
    """Stage-2 data in T1's format, to train between the reply-level vote pairs and T1. Webis-CMV-20
    threads.jsonl -> cmv_case_pairs_top, cmv_case_pairs_max, cmv_case_pairs_relative:
    {original, reply, label, pair_id, post_id, score, kind, n_comments}, two rows per pair.

    T1's branches (pairs.jsonl) hold only the challenger's comments: the top-level reply and the same
    author's later comments under it, without the OP's or anyone else's, ending at the comment that
    earned the delta; 69% are the top-level reply alone. A *case* is built the same way, and original
    and reply are formatted as in cmv (raw title + selftext; raw comment bodies joined by blank lines).
    Two cases are compared only when they are close in size: at most VOTE_PAIRS_LENGTH_RATIO times the
    other's words and at most one comment more, so size cannot pick the winner.
    kind votes  neither case earned a delta; the later case has clearly better votes, by label:
                top       its top-level reply's score (twice the other's and VOTE_PAIRS_ALL_MIN_SCORE)
                max       its best-scored comment (the same rule)
                relative  the mean percentile of its comments among their siblings (comments with more
                          than CASE_MIN_SIBLINGS siblings), with CASE_PRIOR pseudo-comments at 0.5 so a
                          case with few ranked comments stays near 0.5; at least CASE_MIN_GAP higher
    kind delta  a case that earned a confirmed delta against the DELTA_PAIRS_TOP close-in-size cases without
                one whose top-level replies scored highest; the same pairs in all three configs
    Split by OP with split_of, as cmv, so no T1 validation or test post is in a training split. Caps as in
    cmv_vote_pairs_all. score is the case's value under the config's label.
    """
    return case_pair_configs(path, with_op=False, labels=CASE_LABELS)

def case_pair_configs(path, with_op, labels):
    """cmv_case_pairs_rows -> one DatasetDict per label, by its `config` and `split` fields."""
    ds = Dataset.from_generator(cmv_case_pairs_rows, gen_kwargs={"path": path, "with_op": with_op, "labels": labels})
    ds = ds.cast_column("label", ClassLabel(names=["lower", "higher"]))
    configs, splits = list(ds["config"]), list(ds["split"])
    prefix = "cmv_discussion_pairs" if with_op else "cmv_case_pairs"
    return {name: DatasetDict({
        split: ds.select([i for i, (c, s) in enumerate(zip(configs, splits)) if c == name and s == split])
                 .remove_columns(["config", "split"])
        for split in ("train", "validation", "test")
    }) for name in (f"{prefix}_{label}" for label in labels)}

def build_cmv_discussion_pairs(path):
    """Stage-2 data in cmv_discussion's format. Webis-CMV-20 threads.jsonl -> cmv_discussion_pairs_top:
    the cases, rules and splits of cmv_case_pairs_top (top-level reply's score for vote pairs), but each
    case also holds the OP's replies to the challenger's comments, written before the case's last comment
    and without a delta symbol, as "Challenger: ..." / "OP: ..." turns in time order, as cmv_discussion
    builds T1's branches. The size match counts the OP's words too. Rows get n_op_turns.
    """
    return case_pair_configs(path, with_op=True, labels=("top",))

SOURCES = {
    "cmv": ("cmv/pairs.jsonl", build_cmv),
    "ddo": ("ddo/debates.json", build_ddo_votes),
    "cmv_thread": ("cmv/threads.jsonl", build_cmv_thread),
    "cmv_thread_matched": ("cmv/threads.jsonl", partial(build_cmv_thread, matched=True)),
    "cmv_thread_history": ("cmv/threads.jsonl", build_cmv_thread_history),
    "cmv_thread_own_history": ("cmv/threads.jsonl", build_cmv_thread_own_history),
    "cmv_thread_own_history_top10": ("cmv/threads.jsonl", partial(build_cmv_thread_own_history, top=True)),
    "cmv_thread_own_history_curated": ("cmv/threads.jsonl", build_cmv_thread_own_history_curated),
    "cmv_vote_pairs": ("cmv/threads.jsonl", build_cmv_vote_pairs),
    "cmv_vote_pairs_all": ("cmv/threads.jsonl", build_cmv_vote_pairs_all),
    "cmv_vote_pairs_length_matched": ("cmv/threads.jsonl",
                                      partial(build_cmv_vote_pairs_all, length_ratio=VOTE_PAIRS_LENGTH_RATIO)),
    "cmv_case_pairs": ("cmv/threads.jsonl", build_cmv_case_pairs),
    "cmv_discussion_pairs": ("cmv/threads.jsonl", build_cmv_discussion_pairs),
    "cmv_discussion": ("cmv/pairs.jsonl", build_cmv_discussion),
}

def parse_args():
    ap = argparse.ArgumentParser(description="Build the persuasion datasets and push them to the Hub.")
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES),
                    help="which raw sources to build (cmv -> cmv; ddo -> ddo_switch, ddo_undecided; "
                         "cmv_thread -> cmv_thread; cmv_thread_matched -> cmv_thread_matched; "
                         "cmv_thread_history -> cmv_thread_history; "
                         "cmv_thread_own_history -> cmv_thread_own_history, cmv_thread_own_history_base, "
                         "cmv_thread_own_history_replies; cmv_thread_own_history_top10 -> "
                         "cmv_thread_own_history_top10, cmv_thread_own_history_top10_base; "
                         "cmv_thread_own_history_curated -> cmv_thread_own_history_curated; cmv_vote_pairs -> cmv_vote_pairs; "
                         "cmv_vote_pairs_all -> cmv_vote_pairs_all; "
                         "cmv_vote_pairs_length_matched -> cmv_vote_pairs_length_matched, cmv_vote_pairs_length_matched_delta; "
                         "cmv_case_pairs -> cmv_case_pairs_top, cmv_case_pairs_max, cmv_case_pairs_relative; "
                         "cmv_discussion -> cmv_discussion, cmv_discussion_op_only; "
                         "cmv_discussion_pairs -> cmv_discussion_pairs_top)")
    ap.add_argument("--dry-run", action="store_true", help="build and print stats without pushing")
    ap.add_argument("--save-dir", default=None,
                    help="save each config to <save-dir>/<config> instead of pushing it, for "
                         "train_delta.py --dataset-dir and predict.py --dataset-dir; needs no Hub access")
    ap.add_argument("--hub-branch", default="main",
                    help="branch of the dataset repo to push to; new or rebuilt configs go to a branch such as "
                         "t1-t2, not main (default: %(default)s)")
    return ap.parse_args()

def main():
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    push = not args.dry_run and not args.save_dir
    if push:
        login(token=token)
    for source in args.sources:
        path, builder = SOURCES[source]
        for name, dsd in builder(path).items():
            names = dsd["train"].features["label"].names if "label" in dsd["train"].features else []
            for split, ds in dsd.items():
                counts = Counter(ds["label"]) if names else {}
                print(f"[{name}] {split:10s} {len(ds):7d} rows  "
                      + ", ".join(f"{n}={counts[i]}" for i, n in enumerate(names)))
            if args.save_dir and not args.dry_run:
                dsd.save_to_disk(os.path.join(args.save_dir, name))
                print(f"[{name}] saved -> {os.path.join(args.save_dir, name)}")
            elif push:
                dsd.push_to_hub(REPO, config_name=name, private=True, token=token, revision=args.hub_branch)
                print(f"[{name}] pushed -> https://huggingface.co/datasets/{REPO} (config: {name}, "
                      f"branch: {args.hub_branch}, private)")

if __name__ == "__main__":
    main()