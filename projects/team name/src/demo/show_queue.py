"""Print the triage queue in the terminal, for the live demo.

Run the pipeline first (python -m src.run_pipeline), then:
    python -m src.demo.show_queue --repo pydantic/pydantic --top 10
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.config import DEFAULT_REPO, REPORTS_DIR, repo_slug


def show(repo: str, top: int) -> None:
    folder = REPORTS_DIR / repo_slug(repo)
    queue_file = folder / "triage_queue_last_week.csv"
    if not queue_file.exists():
        raise SystemExit(f"No queue for {repo}: run `python -m src.run_pipeline --repo {repo}` first.")
    queue = pd.read_csv(queue_file)
    print(f"Triage queue for {repo}")
    print((folder / "best_model.txt").read_text())
    for row in queue.head(top).itertuples(index=False):
        outcome = "resolved within 7 days" if row.actually_resolved_within_7d else "not resolved in 7 days"
        labels = row.labels_24h if isinstance(row.labels_24h, str) and row.labels_24h else "no label"
        print(f"{row.rank:>3}. #{row.issue:<6} score {row.score:.2f}  [{labels}]  {row.title[:70]}")
        print(f"       actual outcome: {outcome}")
    hit = queue.head(top)["actually_resolved_within_7d"].mean()
    print(f"\nTop {min(top, len(queue))}: {hit:.0%} resolved within 7 days "
          f"(whole week: {queue['actually_resolved_within_7d'].mean():.0%}).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    show(args.repo, args.top)


if __name__ == "__main__":
    main()
