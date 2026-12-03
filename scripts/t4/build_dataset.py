"""T4. DDO vote prediction after Durmus and Cardie (2018), "Exploring the Role of Prior Beliefs for
Argument Persuasion": for one voter, which debater do they side with? Builds two tasks, one row per vote:

    ddo_persuaded_religion  Task 1. The two debaters have different religious ideologies, the voter has
                            one of them and changed their stance; label = the side the voter ended on
                            (the debater who convinced them, "Criterion 2").
    ddo_winner_politics     Task 2. One debater is Conservative, the other Liberal, the voter is one of
                            the two; label = the side the voter gave more total points ("Criterion 1").
                            Voters who gave both sides the same points are left out.

Each also exists with the three ideologies written into `original` (`<config>_ideology`: "Voter: X.
Pro debater: Y. Con debater: Z."), the prior-belief input of the paper; the text-only config has the
resolution alone. Both share rows and splits.

Labels are `pro` / `con`. Columns: `original` (resolution), `reply` (transcript), `pro_text` / `con_text`
(the debaters' turns, for the linguistic features), `label`, ids and
`category`, `year`, `before` / `after` (voter's stance), the ideologies of voter / Pro / Con, the masked
similarity of the voter's big-issues answers to each debater's (`sim_pro`, `sim_con`) and the number of
issues both answered (`shared_pro`, `shared_con`), and the points each side got from this voter. Split by debate with
the shared `split_of`, so a debate lands in the same split as in the T2 configs.

Assumptions (not fixed by the paper; each shows in a column, so a subset can be taken later):
  - Task 1: "different religious ideology" is any two different religions after merging "Christian - X"
    into "Christian" (Atheist vs Christian is the paper's example). "Changed their stance" = before and
    after differ and the voter ends on a side (a tie -> side vote counts, a side -> tie vote does not).
  - Big-issues similarity is computed over the issues both users answered (not "N/S"). With one-hot answers
    this masked cosine equals the share of those issues with the same answer. It is None when fewer than
    `--min-shared` issues are shared (default 5). The paper drops users with any "N/S", which leaves 3,732
    users; masking keeps the rest.
  - The profile fields are those at crawl time, not at the time of the debate.
  - The profile of a voter equals the ideology they report; "Not Saying", "Other", "Undecided" count as unknown.

Usage (from the repository root; raw files are gitignored):
    python scripts/t4/build_dataset.py --debates ddo/debates.json --users ddo/users.json --dry-run
    python scripts/t4/build_dataset.py --debates ddo/debates.json --users ddo/users.json --revision t4
"""
import argparse
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

import ijson
from huggingface_hub import login

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from create_dataset import AFTER, BEFORE, REPO, debate_transcript, split_of, stance, to_splits  # noqa: E402

UNKNOWN_IDEOLOGY = ("Not Saying", "Other", "Undecided", "", None)
BIG_ISSUE_VALUES = ("Pro", "Con", "N/O", "Und")  # as users.json spells them; N/S is not encoded: such users have no vector
POINTS = "Total points awarded"
MIN_SHARED = 5  # fewest shared big issues for a similarity
SIDES = ("pro", "con")


def clean_religion(value: Optional[str]) -> Optional[str]:
    """'Christian - Catholic' -> 'Christian'; unknown ideologies -> None."""
    if value in UNKNOWN_IDEOLOGY:
        return None
    return value.split(" - ")[0].strip()


def clean_politics(value: Optional[str]) -> Optional[str]:
    return None if value in UNKNOWN_IDEOLOGY else value


def answered_issues(issues: Dict[str, str]) -> Dict[str, str]:
    """The issues a user took a position on (anything but N/S), as name -> answer."""
    return {name: answer for name, answer in issues.items() if answer in BIG_ISSUE_VALUES}


def masked_similarity(a: Dict[str, str], b: Dict[str, str], min_shared: int):
    """(similarity, shared): the cosine of two users' one-hot answers over the issues both answered, which is
    the share of those issues with the same answer, and the number of such issues. None if fewer than
    `min_shared` are shared."""
    shared = [name for name in a if name in b]
    if len(shared) < max(min_shared, 1):
        return None, len(shared)
    return sum(a[name] == b[name] for name in shared) / len(shared), len(shared)


def load_users(path: str) -> Dict[str, dict]:
    """Streams users.json and keeps what T4 uses: both ideologies and the big-issues vector."""
    users = {}
    with open(path, "rb") as fh:
        for name, profile in ijson.kvitems(fh, ""):
            users[name] = {"religion": clean_religion(profile.get("religious_ideology")),
                           "politics": clean_politics(profile.get("political_ideology")),
                           "issues": answered_issues(profile.get("big_issues_dict") or {})}
    return users


def side_points(votes_map: dict, name: str) -> Optional[int]:
    """Total points a voter gave a debater, None if the voter's record has none."""
    value = (votes_map.get(name) or {}).get(POINTS)
    return int(value) if value not in (None, "") else None


def side_texts(d: dict) -> Dict[str, str]:
    """All turns of each side joined, with the same cleaning as `debate_transcript`."""
    texts: Dict[str, List[str]] = {"pro": [], "con": []}
    for rnd in d.get("rounds", []):
        for turn in rnd:
            text = (turn.get("text") or "").strip()
            if text.lower() not in ("", "forfeit") and turn.get("side", "").lower() in texts:
                texts[turn["side"].lower()].append(text)
    return {side: "\n\n".join(parts) for side, parts in texts.items()}


def vote_rows(debate_id: str, d: dict, users: Dict[str, dict], min_shared: int) -> Dict[str, List[dict]]:
    """The rows of both tasks that one debate gives, one per audience vote."""
    names = {"pro": d.get("participant_1_name") if d.get("participant_1_position") == "Pro" else d.get("participant_2_name"),
             "con": d.get("participant_1_name") if d.get("participant_1_position") == "Con" else d.get("participant_2_name")}
    positions = {d.get("participant_1_name"): d.get("participant_1_position"),
                 d.get("participant_2_name"): d.get("participant_2_position")}
    if not names["pro"] or not names["con"] or names["pro"] == names["con"]:
        return {"religion": [], "politics": []}
    debater = {side: users.get(names[side], {}) for side in SIDES}
    title = (d.get("title", "") or "").strip()
    year = int(d["start_date"].split("/")[-1]) if d.get("start_date") else None
    out: Dict[str, List[dict]] = {"religion": [], "politics": []}
    seen, transcript, per_side = set(), None, side_texts(d)
    for vote in d.get("votes", []):
        voter = vote.get("user_name")
        if voter in positions or voter in seen or voter not in users:
            continue
        seen.add(voter)
        votes_map = vote.get("votes_map") or {}
        before, after = stance(votes_map, positions, BEFORE), stance(votes_map, positions, AFTER)
        points = {side: side_points(votes_map, names[side]) for side in SIDES}
        for task, field in (("religion", "religion"), ("politics", "politics")):
            ideologies = {side: debater[side].get(field) for side in SIDES}
            mine = users[voter][field]
            if mine is None or None in ideologies.values() or ideologies["pro"] == ideologies["con"]:
                continue
            if task == "religion":
                if mine not in ideologies.values() or after not in ("Pro", "Con") or before == after or before is None:
                    continue
                label = after.lower()
            else:
                if {*ideologies.values()} != {"Conservative", "Liberal"} or mine not in ideologies.values():
                    continue
                if None in points.values() or points["pro"] == points["con"]:
                    continue
                label = "pro" if points["pro"] > points["con"] else "con"
            if transcript is None:
                transcript = debate_transcript(d)
            if not transcript:
                return out
            sim_pro, shared_pro = masked_similarity(users[voter]["issues"], debater["pro"].get("issues", {}), min_shared)
            sim_con, shared_con = masked_similarity(users[voter]["issues"], debater["con"].get("issues", {}), min_shared)
            out[task].append({
                "original": f"Resolution: {title}", "reply": transcript, "pro_text": per_side["pro"], "con_text": per_side["con"],
                "label": SIDES.index(label),
                "debate_id": debate_id, "voter": voter, "category": d.get("category"), "year": year,
                "before": before, "after": after, "voter_ideology": mine,
                "pro_ideology": ideologies["pro"], "con_ideology": ideologies["con"],
                "sim_pro": sim_pro, "sim_con": sim_con, "shared_pro": shared_pro, "shared_con": shared_con,
                "pro_points": points["pro"], "con_points": points["con"],
                "split": split_of(debate_id),
            })
    return out


def build(debates_path: str, users_path: str, min_shared: int = MIN_SHARED):
    users = load_users(users_path)
    print(f"{len(users)} users, {sum(len(u['issues']) == 48 for u in users.values())} with all 48 big issues answered, "
          f"{sum(len(u['issues']) > 0 for u in users.values())} with at least one")
    rows: Dict[str, List[dict]] = {"religion": [], "politics": []}
    with open(debates_path, "rb") as fh:
        for debate_id, d in ijson.kvitems(fh, ""):
            for task, task_rows in vote_rows(debate_id, d, users, min_shared).items():
                rows[task] += task_rows
    configs = {}
    for task, name in (("religion", "ddo_persuaded_religion"), ("politics", "ddo_winner_politics")):
        with_ideology = [{**r, "original": f"{r['original']}\nVoter: {r['voter_ideology']}. Pro debater: "
                                           f"{r['pro_ideology']}. Con debater: {r['con_ideology']}."} for r in rows[task]]
        configs[name] = to_splits([dict(r) for r in rows[task]], list(SIDES))  # to_splits consumes `split`
        configs[name + "_ideology"] = to_splits(with_ideology, list(SIDES))
    return configs


def parse_args():
    ap = argparse.ArgumentParser(description="Build the T4 configs (Durmus and Cardie 2018 vote prediction).")
    ap.add_argument("--debates", required=True, help="path of debates.json")
    ap.add_argument("--users", required=True, help="path of users.json")
    ap.add_argument("--min-shared", type=int, default=MIN_SHARED,
                    help="fewest big issues two users must both have answered for a similarity (default: %(default)s)")
    ap.add_argument("--revision", default="t4", help="Hub branch to push to (default: %(default)s; never main)")
    ap.add_argument("--dry-run", action="store_true", help="build and print counts without pushing")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.revision == "main":
        raise SystemExit("push new configs to a Hub branch, not main (see AGENTS.md)")
    token = os.environ.get("HF_TOKEN")
    if not args.dry_run:
        login(token=token)
    for name, dsd in build(args.debates, args.users, args.min_shared).items():
        for split, ds in dsd.items():
            counts = Counter(ds["label"])
            print(f"[{name}] {split:10s} {len(ds):6d} rows, {len(set(ds['debate_id'])):5d} debates  "
                  + ", ".join(f"{n}={counts[i]}" for i, n in enumerate(SIDES)))
        if not args.dry_run:
            dsd.push_to_hub(REPO, config_name=name, revision=args.revision, private=True, token=token)
            print(f"[{name}] pushed -> {REPO}@{args.revision}")


if __name__ == "__main__":
    main()
