"""Build leakage-free features for every issue at its decision time.

Decision time t = created_at + 24 h. The rule for every feature: it may only
use what a maintainer could see at t.

Three feature groups (used for the ablation "does the graph add value?"):

TEXT    the issue itself and its first 24 h: title/body length, code blocks,
        links, traceback, comments and labels present at t.
AUTHOR  the author's history in the repo before the issue: past issues, past
        fast-resolution rate, past comments.
GRAPH   the typed developer-issue-label-repo graph built from events before t:
        author degree (people they interacted with), author is a triager
        (has labelled other people's issues), past fast rate of the issue's labels, degree of
        the first commenters, a triager answered, repo load.

Two leakage traps handled here:
- Labels: we use the labels present at t, rebuilt from the label events, not
  the labels the issue has today (often added later).
- Outcomes: a past issue's outcome (resolved within 7 days) is only known 7
  days after it was created. Author and label rates use only issues whose
  outcome was known at t, not every earlier issue.

Known limit: GitHub gives the current title and body; an author may have
edited them after t.

Usage:
    python -m src.features.build_features --repo pydantic/pydantic
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import DEFAULT_REPO, PROCESSED_DIR, TARGET_DAYS, repo_slug

TEXT_FEATURES = [
    "title_len", "body_len", "n_code_blocks", "n_links", "has_traceback", "has_version", "title_question",
    "n_comments_24h", "n_commenters_24h", "author_replied_24h", "hours_to_first_response",
    "n_labels_24h", "label_bug", "label_feature", "label_docs", "label_question", "label_pending",
]
AUTHOR_FEATURES = [
    "author_prior_issues", "author_prior_known", "author_prior_fast_rate", "author_prior_comments",
    "author_is_bot",
]
GRAPH_FEATURES = [
    "author_degree", "author_is_triager", "label_past_fast_rate", "commenters_mean_degree",
    "triager_commented_24h", "repo_open_issues",
]
FEATURE_GROUPS = {"text": TEXT_FEATURES, "author": AUTHOR_FEATURES, "graph": GRAPH_FEATURES}

LABEL_KEYWORDS = {
    "label_bug": "bug",
    "label_feature": "feature",
    "label_docs": "doc",
    "label_question": "question",
    "label_pending": "pending|unconfirmed|triage|needs",
}
SMOOTHING = 2.0  # prior weight for rates computed from few past issues


def text_features(issues: pd.DataFrame) -> pd.DataFrame:
    body = issues["body"].fillna("")
    title = issues["title"].fillna("")
    return pd.DataFrame({
        "title_len": title.str.len(),
        "body_len": body.str.len(),
        "n_code_blocks": body.str.count("```") // 2,
        "n_links": body.str.count(r"https?://"),
        "has_traceback": body.str.contains("Traceback", regex=False).astype(int),
        "has_version": body.str.contains(r"\bv?\d+\.\d+(?:\.\d+)?\b", regex=True).astype(int),
        "title_question": title.str.contains("?", regex=False).astype(int),
    }, index=issues.index)


def labels_at_decision(issues: pd.DataFrame, events: pd.DataFrame) -> dict[int, set[str]]:
    """Replay label added/removed events up to each issue's decision time."""
    deadline = issues.set_index("issue")["decision_time"]
    lab = events[events["type"].isin(["labeled", "unlabeled"])]
    lab = lab[lab["ts"] <= lab["issue"].map(deadline)]
    current: dict[int, set[str]] = defaultdict(set)
    for issue, kind, label in lab[["issue", "type", "label"]].itertuples(index=False):
        if label is None:  # label deleted from the repo since
            continue
        if kind == "labeled":
            current[issue].add(label)
        else:
            current[issue].discard(label)
    return current


def early_activity(issues: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Comments in the first 24 h (bots left out)."""
    info = issues.set_index("issue")[["created_at", "decision_time", "author"]]
    com = events[(events["type"] == "comment") & ~events["actor_is_bot"]].join(info, on="issue")
    com = com[com["ts"] <= com["decision_time"]]
    others = com[com["actor"] != com["author"]]

    out = pd.DataFrame(index=issues["issue"])
    out["n_comments_24h"] = com.groupby("issue").size()
    out["n_commenters_24h"] = others.groupby("issue")["actor"].nunique()
    out["author_replied_24h"] = (com[com["actor"] == com["author"]].groupby("issue").size() > 0).astype(int)
    first = others.groupby("issue")["ts"].min()
    out["hours_to_first_response"] = (first - info["created_at"].reindex(first.index)).dt.total_seconds() / 3600
    out = out.fillna({"n_comments_24h": 0, "n_commenters_24h": 0, "author_replied_24h": 0})
    # No answer in the first 24 h: use 48 h, a value past the window.
    out["hours_to_first_response"] = out["hours_to_first_response"].fillna(48.0)
    return out.set_axis(issues.index)


def history_and_graph(issues: pd.DataFrame, events: pd.DataFrame, labels24: dict[int, set[str]]) -> pd.DataFrame:
    """One pass over time. Each issue is scored with the state of the repo at its decision time."""
    author_of = issues.set_index("issue")["author"].to_dict()
    target = issues.set_index("issue")["resolved_within_7d"].to_dict()
    censored = issues.set_index("issue")["censored"].to_dict()
    early = events[(events["type"] == "comment") & ~events["actor_is_bot"]]
    early = early.join(issues.set_index("issue")["decision_time"], on="issue")
    early_commenters = early[early["ts"] <= early["decision_time"]].groupby("issue")["actor"].apply(set).to_dict()

    # (time, order, kind, issue, actor). At equal time, data events go before scoring.
    timeline = []
    for row in issues[["issue", "created_at", "decision_time"]].itertuples(index=False):
        timeline.append((row.created_at, 0, "create", row.issue, None))
        timeline.append((row.created_at + pd.Timedelta(days=TARGET_DAYS), 1, "outcome", row.issue, None))
        timeline.append((row.decision_time, 2, "score", row.issue, None))
    for row in events[["ts", "type", "issue", "actor", "actor_is_bot"]].itertuples(index=False):
        if row.type in ("comment", "labeled", "closed", "reopened"):
            timeline.append((row.ts, 0, row.type, row.issue, None if row.actor_is_bot else row.actor))
    timeline.sort(key=lambda x: (x[0], x[1]))

    n_issues = defaultdict(int)          # author -> issues opened
    n_comments = defaultdict(int)        # developer -> comments on others' issues
    known = defaultdict(lambda: [0, 0])  # author -> [outcomes known, fast]
    label_known = defaultdict(lambda: [0, 0])
    global_known = [0, 0]
    neighbors = defaultdict(set)         # developer -> developers met on the same issue
    participants = defaultdict(set)      # issue -> developers
    triagers = set()                     # developers who applied labels
    is_open = {}                         # issue -> open or not
    rows = {}

    def rate(stats):
        prior = global_known[1] / global_known[0] if global_known[0] else 0.5
        return (stats[1] + SMOOTHING * prior) / (stats[0] + SMOOTHING)

    for ts, _, kind, issue, actor in timeline:
        if kind == "create":
            author = author_of[issue]
            n_issues[author] += 1
            participants[issue].add(author)
            is_open[issue] = True
        elif kind == "comment" and actor:
            for p in participants[issue]:
                if p != actor:
                    neighbors[actor].add(p)
                    neighbors[p].add(actor)
            participants[issue].add(actor)
            if actor != author_of[issue]:
                n_comments[actor] += 1
        elif kind == "labeled" and actor and actor != author_of[issue]:
            # Issue templates label the issue in the author's name: only
            # labelling someone else's issue makes a developer a triager.
            triagers.add(actor)
        elif kind == "closed":
            is_open[issue] = False
        elif kind == "reopened":
            is_open[issue] = True
        elif kind == "outcome" and not censored[issue]:
            fast = target[issue]
            for stats in [known[author_of[issue]], global_known, *[label_known[lab] for lab in labels24.get(issue, ())]]:
                stats[0] += 1
                stats[1] += fast
        elif kind == "score":
            author = author_of[issue]
            labels = labels24.get(issue, set())
            commenters = early_commenters.get(issue, set()) - {author}
            rows[issue] = {
                "author_prior_issues": n_issues[author] - 1,
                "author_prior_known": known[author][0],
                "author_prior_fast_rate": rate(known[author]),
                "author_prior_comments": n_comments[author],
                "author_degree": len(neighbors[author]),
                "author_is_triager": int(author in triagers),
                "label_past_fast_rate": np.mean([rate(label_known[lab]) for lab in labels]) if labels else rate([0, 0]),
                "commenters_mean_degree": np.mean([len(neighbors[c]) for c in commenters]) if commenters else 0.0,
                "triager_commented_24h": int(bool(commenters & triagers)),
                "repo_open_issues": sum(is_open.values()),
            }
    return pd.DataFrame.from_dict(rows, orient="index").reindex(issues["issue"]).set_axis(issues.index)


def build(repo: str) -> pd.DataFrame:
    folder = PROCESSED_DIR / repo_slug(repo)
    issues = pd.read_parquet(folder / "issues.parquet")
    events = pd.read_parquet(folder / "events.parquet")

    labels24 = labels_at_decision(issues, events)
    label_flags = pd.DataFrame(index=issues.index)
    label_sets = issues["issue"].map(lambda i: labels24.get(i, set()))
    label_flags["n_labels_24h"] = label_sets.map(len)
    for col, pattern in LABEL_KEYWORDS.items():
        rx = re.compile(pattern, re.IGNORECASE)
        label_flags[col] = label_sets.map(lambda s: int(any(rx.search(lab) for lab in s)))

    feats = pd.concat([
        issues[["issue", "created_at", "decision_time", "resolved_within_7d", "in_model", "censored"]],
        text_features(issues),
        early_activity(issues, events),
        label_flags,
        issues[["author_is_bot"]].astype(int),
        history_and_graph(issues, events, labels24),
    ], axis=1)
    feats["labels_24h"] = label_sets.map(lambda s: ", ".join(sorted(s)))
    feats["title"] = issues["title"]

    feats.to_parquet(folder / "features.parquet", index=False)
    model_rows = feats[feats["in_model"]]
    print(f"{repo}: features for {len(feats)} issues ({len(model_rows)} model rows), "
          f"{sum(len(v) for v in FEATURE_GROUPS.values())} features")
    return feats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    build(parser.parse_args().repo)


if __name__ == "__main__":
    main()
