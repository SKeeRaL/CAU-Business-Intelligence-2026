"""Sanity checks to run before every merge.

1. Pseudonyms: no raw GitHub login in the processed tables; every user column
   holds a salted hash (u_ + 10 hex characters), "ghost" or "unknown".
2. Split: train, validation and test follow each other in time, with the
   7-day embargo, and the cut dates are the same for every repository.
3. No leakage: for a few issues, rebuild the features from the data as it was
   at the issue's decision time (every event after it is deleted, every issue
   created after it too) and check they equal the stored features. If a
   feature used anything from the future, the two would differ.

Check 3 replays the history once per sampled issue, so by default it runs on
the two smallest repositories only (`--full` for all of them).

Usage:
    python -m src.eval.sanity_checks --all
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import DEFAULT_REPO, PROCESSED_DIR, RANDOM_STATE, REPOS, repo_slug
from src.eval.metrics import check_split, chronological_split
from src.features.build_features import FEATURE_GROUPS, compute

PSEUDONYM = r"^(u_[0-9a-f]{10}|ghost|unknown)$"
ALL_FEATURES = [col for cols in FEATURE_GROUPS.values() for col in cols]


def tables(repo: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = PROCESSED_DIR / repo_slug(repo)
    if not (folder / "features.parquet").exists():
        raise SystemExit(f"No processed data for {repo}: run `python -m src.run_pipeline --repo {repo}` first.")
    return (pd.read_parquet(folder / "issues.parquet"), pd.read_parquet(folder / "events.parquet"),
            pd.read_parquet(folder / "features.parquet"))


def check_pseudonyms(repo: str, issues: pd.DataFrame, events: pd.DataFrame) -> None:
    for name, column in [("issues.author", issues["author"]), ("events.actor", events["actor"])]:
        bad = column[~column.astype(str).str.match(PSEUDONYM)]
        assert bad.empty, f"{repo}: {name} has {len(bad)} values that are not pseudonyms, e.g. {bad.iloc[0]!r}"
    print(f"  ok  pseudonyms ({repo})")


def check_no_leakage(repo: str, issues: pd.DataFrame, events: pd.DataFrame, feats: pd.DataFrame,
                     samples: int) -> None:
    rows = feats[feats["in_model"]]
    picked = rows.sample(min(samples, len(rows)), random_state=RANDOM_STATE)
    stored = feats.set_index("issue")
    for issue, t in picked[["issue", "decision_time"]].itertuples(index=False):
        past_issues = issues[issues["created_at"] <= t]
        past_events = events[events["ts"] <= t]
        rebuilt = compute(past_issues.reset_index(drop=True), past_events.reset_index(drop=True)).set_index("issue")
        a = stored.loc[issue, ALL_FEATURES].to_numpy(dtype=float)
        b = rebuilt.loc[issue, ALL_FEATURES].to_numpy(dtype=float)
        diff = [col for col, x, y in zip(ALL_FEATURES, a, b) if not np.isclose(x, y, equal_nan=True)]
        assert not diff, f"{repo} issue #{issue}: features use data from after the decision time: {diff}"
    print(f"  ok  no leakage ({repo}, {len(picked)} issues rebuilt at their decision time)")


def run(repos: list[str], samples: int = 5, full: bool = False) -> None:
    data = {repo: tables(repo) for repo in repos}
    print("1. pseudonyms")
    for repo, (issues, events, _) in data.items():
        check_pseudonyms(repo, issues, events)

    print("2. chronological split")
    rows = pd.concat([feats[feats["in_model"]] for _, _, feats in data.values()], ignore_index=True)
    train, valid, test = chronological_split(rows)
    check_split(train, valid, test)
    print(f"  ok  split: train to {train['created_at'].max().date()}, valid {valid['created_at'].min().date()}"
          f" to {valid['created_at'].max().date()}, test from {test['created_at'].min().date()}"
          " (same dates for every repository)")

    print("3. no leakage")
    checked = repos if full else sorted(repos, key=lambda r: len(data[r][0]))[:2]
    for repo in checked:
        check_no_leakage(repo, *data[repo], samples=samples)
    print("All sanity checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="one repository, owner/name")
    group.add_argument("--repos", nargs="+", help="several repositories")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS")
    parser.add_argument("--samples", type=int, default=5, help="issues rebuilt per repository (leakage check)")
    parser.add_argument("--full", action="store_true", help="leakage check on every repository (slow)")
    args = parser.parse_args()
    try:
        run(REPOS if args.all else args.repos or [args.repo or DEFAULT_REPO], args.samples, args.full)
    except AssertionError as exc:
        raise SystemExit(f"SANITY CHECK FAILED: {exc}") from None


if __name__ == "__main__":
    main()
