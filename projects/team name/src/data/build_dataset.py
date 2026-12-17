"""Turn the raw GraphQL pages into two tables, one row per issue and one per event.

Outputs (data/processed/<owner>__<repo>/):
- issues.parquet : one row per issue, with the target and the inclusion flags
- events.parquet : comments, label added/removed, closed, reopened, with timestamps

Target `resolved_within_7d` (1/0):
  Replay the close/reopen events up to created_at + 7 days. The issue counts
  as resolved if it is closed at that moment and the close reason is not
  NOT_PLANNED or DUPLICATE. Issues closed before 2022 have no close reason
  (GitHub added it later): they count as resolved. "Closed" is not always
  "resolved": this is a known limitation written in the dataset notes.

Rows the model is evaluated on (`in_model = True`):
- not censored: created_at + 7 days is before the collection date, so the
  outcome is known;
- still open at decision time (created_at + 24 h): an issue already closed
  then does not need triage.
Excluded issues stay in the tables, because they are still past activity
that the author-history and graph features may use.

Usernames are replaced by salted hashes. The salt is random and kept in
data/.salt (not to be shared), so the pseudonyms cannot be reversed by
hashing a list of known usernames. The same salt is used for every
repository, so a developer active in two repositories gets the same pseudonym
in both.

Every row carries a `repo` column (owner/name), used once the repositories
are combined.

Usage:
    python -m src.data.build_dataset --repo pydantic/pydantic
    python -m src.data.build_dataset --all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets

import pandas as pd

from src.config import (DATA_DIR, DECISION_HOURS, DEFAULT_REPO, PROCESSED_DIR, RAW_DIR, REPOS, TARGET_DAYS,
                        check_repo_name, repo_slug)

NOT_RESOLVED_REASONS = {"NOT_PLANNED", "DUPLICATE"}
EVENT_TYPES = {
    "IssueComment": "comment",
    "LabeledEvent": "labeled",
    "UnlabeledEvent": "unlabeled",
    "ClosedEvent": "closed",
    "ReopenedEvent": "reopened",
}


def load_salt() -> str:
    salt_file = DATA_DIR / ".salt"
    if not salt_file.exists():
        salt_file.parent.mkdir(parents=True, exist_ok=True)
        salt_file.write_text(secrets.token_hex(16))
    return salt_file.read_text().strip()


def make_pseudonymizer(salt: str):
    def pseudo(login: str | None) -> str:
        if not login:
            return "ghost"  # deleted account
        return "u_" + hashlib.sha256((salt + login).encode()).hexdigest()[:10]
    return pseudo


def state_at(created: pd.Timestamp, cutoff: pd.Timestamp, events: list[dict]) -> tuple[bool, str | None]:
    """Is the issue closed at `cutoff`? Returns (closed, reason of the last close)."""
    closed, reason = False, None
    for ev in events:  # events are sorted by time
        if ev["ts"] > cutoff:
            break
        if ev["type"] == "closed":
            closed, reason = True, ev["state_reason"]
        elif ev["type"] == "reopened":
            closed, reason = False, None
    return closed, reason


def build(repo: str) -> None:
    raw_dir = RAW_DIR / repo_slug(check_repo_name(repo))
    state_file = raw_dir / "_state.json"
    if not state_file.exists():
        raise SystemExit(f"No data collected for {repo} yet: run "
                         f"`python -m src.collect.github_issues --repo {repo}` first.")
    state = json.loads(state_file.read_text())
    if not state.get("done"):
        raise SystemExit(f"Collection of {repo} is not finished ({state['page']} pages so far): run "
                         f"`python -m src.collect.github_issues --repo {repo}` again, it resumes where it stopped.")
    collected_at = pd.Timestamp(state["collected_at"])
    pseudo = make_pseudonymizer(load_salt())

    issue_rows, event_rows = [], []
    for page in sorted(raw_dir.glob("page_*.json")):
        for node in json.loads(page.read_text()):
            number = node["number"]
            created = pd.Timestamp(node["createdAt"])
            author_login = (node["author"] or {}).get("login")
            events = []
            for item in node["timelineItems"]["nodes"]:
                kind = EVENT_TYPES.get(item.get("__typename"))
                if kind is None:
                    continue
                who = item.get("author") if kind == "comment" else item.get("actor")
                login = (who or {}).get("login")
                body = item.get("body") or ""
                events.append({
                    "repo": repo,
                    "issue": number,
                    "type": kind,
                    "ts": pd.Timestamp(item["createdAt"]),
                    "actor": pseudo(login),
                    "actor_is_bot": bool(login and login.endswith("[bot]")),
                    "label": (item.get("label") or {}).get("name"),
                    "state_reason": item.get("stateReason"),
                    "body_len": len(body) if kind == "comment" else None,
                })
            events.sort(key=lambda e: e["ts"])

            # The timeline holds the first 100 items. If it was cut and has no
            # close event, fall back to the issue's own close date and reason.
            truncated = node["timelineItems"]["totalCount"] > len(node["timelineItems"]["nodes"])
            if truncated and node["closedAt"] and not any(e["type"] == "closed" for e in events):
                events.append({"repo": repo, "issue": number, "type": "closed", "ts": pd.Timestamp(node["closedAt"]),
                               "actor": "unknown", "actor_is_bot": False, "label": None,
                               "state_reason": node["stateReason"], "body_len": None})

            decision_time = created + pd.Timedelta(hours=DECISION_HOURS)
            target_time = created + pd.Timedelta(days=TARGET_DAYS)
            closed_at_decision, _ = state_at(created, decision_time, events)
            closed_at_target, reason = state_at(created, target_time, events)
            first_close = next((e["ts"] for e in events if e["type"] == "closed"), None)

            issue_rows.append({
                "repo": repo,
                "issue": number,
                "title": node["title"],
                "body": node["body"] or "",
                "created_at": created,
                "decision_time": decision_time,
                "closed_at": pd.Timestamp(node["closedAt"]) if node["closedAt"] else pd.NaT,
                "first_close_at": first_close if first_close is not None else pd.NaT,
                "state": node["state"],
                "state_reason": node["stateReason"],
                "author": pseudo(author_login),
                "author_is_bot": bool(author_login and author_login.endswith("[bot]")),
                "labels_now": [lab["name"] for lab in node["labels"]["nodes"]],
                "timeline_truncated": truncated,
                "resolved_within_7d": int(closed_at_target and reason not in NOT_RESOLVED_REASONS),
                "closed_before_decision": closed_at_decision,
                "censored": target_time > collected_at,
            })
            event_rows.extend(events)

    issues = pd.DataFrame(issue_rows).sort_values("created_at").reset_index(drop=True)
    issues["in_model"] = ~issues["censored"] & ~issues["closed_before_decision"]
    events = pd.DataFrame(event_rows).sort_values(["ts", "issue"]).reset_index(drop=True)

    out_dir = PROCESSED_DIR / repo_slug(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    issues.to_parquet(out_dir / "issues.parquet", index=False)
    events.to_parquet(out_dir / "events.parquet", index=False)
    (out_dir / "meta.json").write_text(json.dumps({"repo": repo, "collected_at": str(collected_at)}))

    model_rows = issues[issues["in_model"]]
    print(f"{repo}: {len(issues)} issues, {len(events)} events")
    print(f"  censored (outcome not known yet): {issues['censored'].sum()}")
    print(f"  closed before the 24 h decision time: {issues['closed_before_decision'].sum()}")
    print(f"  rows for the model: {len(model_rows)}, resolved within 7 days: {model_rows['resolved_within_7d'].mean():.1%}")
    print(f"  saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="one repository, owner/name")
    group.add_argument("--repos", nargs="+", help="several repositories")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS")
    args = parser.parse_args()
    for repo in REPOS if args.all else args.repos or [args.repo or DEFAULT_REPO]:
        build(repo)


if __name__ == "__main__":
    main()
