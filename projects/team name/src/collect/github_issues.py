"""Collect the issues of one GitHub repository with the GraphQL API.

For every issue we keep: title, body, creation and close dates, author, the
labels it has today, and its timeline (comments, label added/removed, closed,
reopened) with timestamps. The timestamps are what lets us rebuild the state
of an issue at decision time without leakage.

GraphQL `repository.issues` returns issues only (no pull requests).

Each repository is read by two streams at the same time, one from the oldest
issue (page_XXXX.json) and one from the newest (page_dXXXX.json), until they
meet in the middle; issues seen twice are kept once. Several repositories are
collected in parallel. Every page is cached to data/raw/<owner>__<repo>/ and the
cursors are saved, so the script can be stopped and restarted.

Usage:
    python -m src.collect.github_issues --repo pydantic/pydantic
    python -m src.collect.github_issues --all          # every repository of config.REPOS
Token: GITHUB_TOKEN environment variable, otherwise `gh auth token`.

Large repositories (pandas, scikit-learn) need several hundred pages. The
GraphQL API allows 5,000 points per hour: when the budget runs low the script
sleeps until it is reset, then goes on.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from src.config import DEFAULT_REPO, RAW_DIR, REPOS, check_repo_name, repo_slug

GRAPHQL_URL = "https://api.github.com/graphql"
PAGE_SIZE = 50

QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!, $direction: OrderDirection!) {
  rateLimit { remaining resetAt cost }
  repository(owner: $owner, name: $name) {
    issues(first: $pageSize, after: $cursor, orderBy: {field: CREATED_AT, direction: $direction}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        createdAt
        closedAt
        state
        stateReason
        author { login }
        labels(first: 30) { nodes { name } }
        timelineItems(first: 100, itemTypes: [ISSUE_COMMENT, LABELED_EVENT, UNLABELED_EVENT, CLOSED_EVENT, REOPENED_EVENT]) {
          totalCount
          nodes {
            __typename
            ... on IssueComment { createdAt author { login } body }
            ... on LabeledEvent { createdAt actor { login } label { name } }
            ... on UnlabeledEvent { createdAt actor { login } label { name } }
            ... on ClosedEvent { createdAt actor { login } stateReason }
            ... on ReopenedEvent { createdAt actor { login } }
          }
        }
      }
    }
  }
}
"""


class RepoNotFound(Exception):
    """The repository does not exist or the token cannot see it."""


def get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    try:
        token = subprocess.run(
            ["gh", "auth", "token"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        token = ""
    if not token:
        raise SystemExit(
            "No GitHub token found. Collection needs one:\n"
            "  export GITHUB_TOKEN=<your token>   (github.com > Settings > Developer settings > Tokens)\n"
            "  or log in once with `gh auth login`."
        )
    return token


def run_query(session: requests.Session, variables: dict, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            resp = session.post(GRAPHQL_URL, json={"query": QUERY, "variables": variables}, timeout=120)
        except requests.RequestException as exc:
            print(f"  network error: {exc}")
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 401:
            raise SystemExit("GitHub refused the token (HTTP 401): it is wrong or expired. Make a new one.")
        if resp.status_code == 200:
            payload = resp.json()
            errors = payload.get("errors") or []
            if any(err.get("type") == "NOT_FOUND" for err in errors):
                raise RepoNotFound(f"{variables['owner']}/{variables['name']}")
            if not errors:
                return payload["data"]
            print(f"  GraphQL errors: {errors}")
        elif resp.status_code in (403, 429):
            # Secondary rate limit: GitHub asks to slow down for a while.
            wait = int(resp.headers.get("Retry-After", 60))
            print(f"  GitHub asks to slow down (HTTP {resp.status_code}), sleeping {wait}s")
            time.sleep(wait)
            continue
        else:
            print(f"  HTTP {resp.status_code}: {resp.text[:200]}")
        # Large pages sometimes time out (502): retry with a smaller page.
        variables = {**variables, "pageSize": max(10, variables["pageSize"] // 2)}
        time.sleep(2 ** attempt)
    raise RuntimeError("GitHub API request failed after retries")


def wait_for_rate_limit(rate: dict) -> None:
    if rate["remaining"] > 50:
        return
    reset = datetime.fromisoformat(rate["resetAt"].replace("Z", "+00:00"))
    wait = max(0, (reset - datetime.now(timezone.utc)).total_seconds()) + 5
    print(f"  Rate limit low, sleeping {wait:.0f}s")
    time.sleep(wait)


def collect(repo: str) -> None:
    owner, name = check_repo_name(repo).split("/")
    out_dir = RAW_DIR / repo_slug(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "_state.json"

    state = json.loads(state_file.read_text()) if state_file.exists() else {"page": 0, "done": False}
    if state["done"]:
        print(f"{repo}: already collected ({state['page']} pages). Delete {out_dir} to collect again.")
        return
    state.setdefault("collected_at", datetime.now(timezone.utc).isoformat())
    if "streams" not in state:  # new collection, or one started by the old one-stream version
        state["streams"] = {"ASC": {"cursor": state.get("cursor"), "page": state["page"], "done": False},
                            "DESC": {"cursor": None, "page": 0, "done": False}}
    seen = {node["number"] for page in out_dir.glob("page_*.json") for node in json.loads(page.read_text())}
    lock = threading.Lock()
    token = get_token()

    def stream(direction: str) -> None:
        mine = state["streams"][direction]
        prefix = "d" if direction == "DESC" else ""
        session = requests.Session()
        session.headers["Authorization"] = f"bearer {token}"
        while not mine["done"]:
            try:
                data = run_query(session, {"owner": owner, "name": name, "cursor": mine["cursor"],
                                           "pageSize": PAGE_SIZE, "direction": direction})
            except RepoNotFound:
                raise SystemExit(f"Repository {repo} not found on GitHub (or the token cannot see it). "
                                 "Check the owner/name spelling.") from None
            if data["repository"] is None:
                raise SystemExit(f"Repository {repo} not found on GitHub. Check the owner/name spelling.")
            issues = data["repository"]["issues"]
            with lock:
                if mine["done"]:  # the other stream finished meanwhile: this page is already covered
                    return
                new = [node for node in issues["nodes"] if node["number"] not in seen]
                seen.update(node["number"] for node in new)
                mine["page"] += 1
                (out_dir / f"page_{prefix}{mine['page']:04d}.json").write_text(json.dumps(new))
                mine["cursor"] = issues["pageInfo"]["endCursor"]
                # Streams met (an issue already seen) or end reached: every issue is collected.
                if len(new) < len(issues["nodes"]) or not issues["pageInfo"]["hasNextPage"]:
                    for s in state["streams"].values():
                        s["done"] = True
                state["page"] = sum(s["page"] for s in state["streams"].values())
                state["done"] = all(s["done"] for s in state["streams"].values())
                state_file.write_text(json.dumps(state))
            print(f"  {repo} {direction.lower()} page {mine['page']}: {len(new)} new issues "
                  f"({len(seen)}/{issues['totalCount']}, rate left {data['rateLimit']['remaining']})")
            wait_for_rate_limit(data["rateLimit"])

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(stream, state["streams"]))
    print(f"{repo}: done, {len(seen)} issues in {state['page']} pages in {out_dir}")


def collect_many(repos: list[str]) -> None:
    """Collect several repositories at the same time (each one is resumable)."""
    with ThreadPoolExecutor(len(repos)) as pool:
        list(pool.map(collect, repos))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="one repository, owner/name")
    group.add_argument("--repos", nargs="+", help="several repositories")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS")
    args = parser.parse_args()
    collect_many(REPOS if args.all else args.repos or [args.repo or DEFAULT_REPO])


if __name__ == "__main__":
    main()
