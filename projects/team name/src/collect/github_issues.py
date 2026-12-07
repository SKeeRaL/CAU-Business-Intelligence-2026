"""Collect the issues of one GitHub repository with the GraphQL API.

For every issue we keep: title, body, creation and close dates, author, the
labels it has today, and its timeline (comments, label added/removed, closed,
reopened) with timestamps. The timestamps are what lets us rebuild the state
of an issue at decision time without leakage.

GraphQL `repository.issues` returns issues only (no pull requests).

Each page of results is cached to data/raw/<owner>__<repo>/page_XXXX.json and
the cursor is saved, so the script can be stopped and restarted.

Usage:
    python -m src.collect.github_issues --repo pydantic/pydantic
Token: GITHUB_TOKEN environment variable, otherwise `gh auth token`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import requests

from src.config import DEFAULT_REPO, RAW_DIR, repo_slug

GRAPHQL_URL = "https://api.github.com/graphql"
PAGE_SIZE = 50

QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  rateLimit { remaining resetAt cost }
  repository(owner: $owner, name: $name) {
    issues(first: $pageSize, after: $cursor, orderBy: {field: CREATED_AT, direction: ASC}) {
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


def get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    try:
        return subprocess.run(
            ["gh", "auth", "token"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            "No GitHub token: set GITHUB_TOKEN or log in with `gh auth login`."
        ) from exc


def run_query(session: requests.Session, variables: dict, retries: int = 5) -> dict:
    for attempt in range(retries):
        resp = session.post(GRAPHQL_URL, json={"query": QUERY, "variables": variables}, timeout=120)
        if resp.status_code == 200:
            payload = resp.json()
            if "errors" not in payload:
                return payload["data"]
            print(f"  GraphQL errors: {payload['errors']}")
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
    owner, name = repo.split("/")
    out_dir = RAW_DIR / repo_slug(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "_state.json"

    state = json.loads(state_file.read_text()) if state_file.exists() else {"cursor": None, "page": 0, "done": False}
    if state["done"]:
        print(f"{repo}: already collected ({state['page']} pages). Delete {out_dir} to collect again.")
        return
    if state["page"] == 0:
        state["collected_at"] = datetime.now(timezone.utc).isoformat()

    session = requests.Session()
    session.headers["Authorization"] = f"bearer {get_token()}"

    while True:
        data = run_query(session, {"owner": owner, "name": name, "cursor": state["cursor"], "pageSize": PAGE_SIZE})
        issues = data["repository"]["issues"]
        state["page"] += 1
        (out_dir / f"page_{state['page']:04d}.json").write_text(json.dumps(issues["nodes"]))

        state["cursor"] = issues["pageInfo"]["endCursor"]
        state["done"] = not issues["pageInfo"]["hasNextPage"]
        state_file.write_text(json.dumps(state))
        print(f"  page {state['page']}: {len(issues['nodes'])} issues "
              f"(total in repo {issues['totalCount']}, rate left {data['rateLimit']['remaining']})")
        if state["done"]:
            break
        wait_for_rate_limit(data["rateLimit"])

    print(f"{repo}: done, {state['page']} pages in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="owner/name")
    collect(parser.parse_args().repo)


if __name__ == "__main__":
    main()
