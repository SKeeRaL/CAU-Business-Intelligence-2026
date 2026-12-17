"""Offline check of the two-stream collection: every issue once, nothing lost.

Run from projects/team name:  python -m tests.test_collect
"""
import json
import tempfile
from pathlib import Path

from src.collect import github_issues as gi


def fake_api(n_issues: int):
    """Serve issues 1..n like GitHub: pages ordered ASC or DESC, cursor = offset."""
    def run_query(session, v):
        order = list(range(1, n_issues + 1))
        if v["direction"] == "DESC":
            order.reverse()
        start = int(v["cursor"] or 0)
        page = order[start:start + v["pageSize"]]
        return {"rateLimit": {"remaining": 5000, "resetAt": "", "cost": 1},
                "repository": {"issues": {
                    "totalCount": n_issues,
                    "pageInfo": {"hasNextPage": start + len(page) < n_issues, "endCursor": str(start + len(page))},
                    "nodes": [{"number": i} for i in page]}}}
    return run_query


def collected(raw: Path) -> list[int]:
    return sorted(node["number"] for page in raw.glob("*/page_*.json") for node in json.loads(page.read_text()))


def main() -> None:
    gi.PAGE_SIZE = 10
    gi.get_token = lambda: "fake"
    for n in (0, 1, 9, 10, 11, 20, 237):
        with tempfile.TemporaryDirectory() as tmp:
            gi.RAW_DIR = Path(tmp)
            gi.run_query = fake_api(n)
            gi.collect("owner/repo")
            assert collected(Path(tmp)) == list(range(1, n + 1)), n
            state = json.loads((Path(tmp) / "owner__repo" / "_state.json").read_text())
            assert state["done"], n

    # Stopped in the middle (network down), then started again: it resumes.
    with tempfile.TemporaryDirectory() as tmp:
        gi.RAW_DIR = Path(tmp)
        api, calls = fake_api(237), []

        def flaky(session, v):
            calls.append(1)
            if len(calls) > 6:
                raise RuntimeError("network down")
            return api(session, v)
        gi.run_query = flaky
        try:
            gi.collect("owner/repo")
        except RuntimeError:
            pass
        assert len(collected(Path(tmp))) < 237
        gi.run_query = api
        gi.collect("owner/repo")
        assert collected(Path(tmp)) == list(range(1, 238))
    print("ok: two-stream collection keeps every issue exactly once")


if __name__ == "__main__":
    main()
