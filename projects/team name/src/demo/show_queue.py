"""Print the triage queue of one repository in the terminal, for the live demo.

Run the pipeline first (python -m src.run_pipeline --all), then:
    python -m src.demo.show_queue --repo pydantic/pydantic --top 10
    python -m src.demo.show_queue --list          # repositories that have a queue

The queue comes from the multi-repo model (reports/_all/queues/) when it
exists, otherwise from the single-repo run (reports/<owner>__<repo>/).
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.config import ALL_SLUG, DEFAULT_REPO, REPORTS_DIR, check_repo_name, repo_slug


def queue_file(repo: str):
    """(queue csv, best_model.txt) for `repo`, multi-repo model first."""
    multi = REPORTS_DIR / ALL_SLUG / "queues" / f"{repo_slug(repo)}.csv"
    if multi.exists():
        return multi, REPORTS_DIR / ALL_SLUG / "best_model.txt"
    single = REPORTS_DIR / repo_slug(repo)
    return single / "triage_queue_last_week.csv", single / "best_model.txt"


def available() -> list[str]:
    repos = {p.stem.replace("__", "/") for p in (REPORTS_DIR / ALL_SLUG / "queues").glob("*.csv")}
    repos |= {p.parent.name.replace("__", "/") for p in REPORTS_DIR.glob("*/triage_queue_last_week.csv")}
    return sorted(repos)


def show(repo: str, top: int) -> None:
    path, model_file = queue_file(check_repo_name(repo))
    if not path.exists():
        have = ", ".join(available()) or "none yet"
        raise SystemExit(f"No queue for {repo} (queues available: {have}). "
                         "Run `python -m src.run_pipeline --all` first.")
    queue = pd.read_csv(path)
    print(f"Triage queue for {repo}")
    print(model_file.read_text().splitlines()[0] if model_file.exists() else "")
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
    parser.add_argument("--list", action="store_true", help="list the repositories that have a queue")
    args = parser.parse_args()
    if args.list:
        print("\n".join(available()) or "No queue yet: run `python -m src.run_pipeline --all` first.")
    else:
        show(args.repo, args.top)


if __name__ == "__main__":
    main()
