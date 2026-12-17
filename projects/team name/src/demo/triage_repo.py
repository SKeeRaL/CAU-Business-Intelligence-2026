"""Live demo: the triage queue of ANY public repository, today.

Uses the model trained on all the study repositories
(data/models/final_model.joblib, saved by `python -m src.run_pipeline --all`).
The repository does not need to be one of them: this is the "new project"
case measured by the cross-repo test (src.eval.cross_repo).

Steps: collect the repository (its whole history: the author and graph
features need it), build its tables and features, then rank its new issues
still open today, i.e. created in the last --days days and at least 24 h ago
(the model scores an issue 24 h after it was created).

Usage:
    python -m src.demo.triage_repo --repo fastapi/fastapi --top 10
    python -m src.demo.triage_repo --repo psf/black --days 30 --refresh
Needs a GitHub token for the collection (GITHUB_TOKEN or `gh auth login`).
Pick a repository of a few thousand issues for a live demo: pandas-size
repositories take about 8 minutes to collect. Already collected repositories are
reused; --refresh collects the new issues again.
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from src.collect import github_issues
from src.config import DECISION_HOURS, PROCESSED_DIR, RAW_DIR, check_repo_name, repo_slug
from src.data import build_dataset
from src.features import build_features
from src.models.train_eval import FINAL_MODEL


def load_model() -> dict:
    if not FINAL_MODEL.exists():
        raise SystemExit("No trained model yet: run `python -m src.run_pipeline --all` first "
                         f"(it saves {FINAL_MODEL.relative_to(FINAL_MODEL.parents[2])}).")
    return joblib.load(FINAL_MODEL)


def refresh(repo: str) -> None:
    """Start the collection again from scratch on the next run (keeps the old pages as a backup)."""
    raw_dir = RAW_DIR / repo_slug(repo)
    state_file = raw_dir / "_state.json"
    if state_file.exists():
        state_file.replace(raw_dir / "_state.previous.json")
        for page in raw_dir.glob("page_*.json"):
            page.replace(page.with_suffix(".previous"))


def run(repo: str, top: int, days: int, do_refresh: bool) -> pd.DataFrame:
    saved = load_model()
    if do_refresh:
        refresh(repo)
    print(f"== collect {repo}")
    github_issues.collect(repo)
    print(f"== build {repo}")
    build_dataset.build(repo)
    build_features.build(repo)

    folder = PROCESSED_DIR / repo_slug(repo)
    issues = pd.read_parquet(folder / "issues.parquet").set_index("issue")
    feats = pd.read_parquet(folder / "features.parquet").set_index("issue")
    collected_at = pd.Timestamp(json.loads((folder / "meta.json").read_text())["collected_at"])

    age = collected_at - issues["created_at"]
    waiting = issues[(issues["state"] == "OPEN") & (age >= pd.Timedelta(hours=DECISION_HOURS))
                     & (age <= pd.Timedelta(days=days))]
    if waiting.empty:
        raise SystemExit(f"{repo}: no issue opened in the last {days} days is still open. Try a larger --days.")

    rows = feats.loc[waiting.index]
    queue = pd.DataFrame({
        "score": saved["model"].predict_proba(rows[saved["columns"]])[:, 1],
        "age_days": (age[waiting.index].dt.total_seconds() / 86400).round(1),
        "labels_24h": rows["labels_24h"],
        "title": waiting["title"],
    }).sort_values("score", ascending=False)
    queue.insert(0, "rank", range(1, len(queue) + 1))

    seen = "seen in training" if repo in saved["repos"] else "never seen in training"
    print(f"\nTriage queue for {repo} ({seen}), data of {collected_at:%Y-%m-%d %H:%M} UTC")
    print(f"Model: {saved['name']}, trained on {saved['trained_on_rows']} issues of {len(saved['repos'])} repositories")
    print(f"{len(queue)} new issues still open (opened 1 to {days} days ago). Handle the top first:\n")
    for issue, row in queue.head(top).iterrows():
        labels = row["labels_24h"] or "no label"
        print(f"{row['rank']:>3}. score {row['score']:.2f}  {row['age_days']:>4} d  [{labels}]  {row['title'][:70]}")
        print(f"       https://github.com/{repo}/issues/{issue}")
    print("\nScore = chance of being resolved within 7 days if handled now, according to the model.")
    return queue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="any public repository, owner/name")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--days", type=int, default=14, help="queue = issues opened in the last N days")
    parser.add_argument("--refresh", action="store_true", help="collect the repository again (newest issues)")
    args = parser.parse_args()
    run(check_repo_name(args.repo), args.top, args.days, args.refresh)


if __name__ == "__main__":
    main()
