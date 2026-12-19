"""Run the whole pipeline: collect, build, features, EDA, train and evaluate.

Usage:
    python -m src.run_pipeline --repo pydantic/pydantic     # one repository (single-repo mode)
    python -m src.run_pipeline --all                        # every repository of config.REPOS
    python -m src.run_pipeline --repos psf/requests pallets/flask python-poetry/poetry

Several repositories: they are collected in parallel, steps 2 to 4 run repo by repo, then the feature tables
are combined, ONE model is trained on all of them, and the leave-one-repo-out
test checks whether it transfers to a repository it has never seen.

--skip-collect   use the data already in data/raw (no network, no token needed)
--checks         also run the sanity checks (pseudonyms, split, leakage) at the end
"""
import argparse
import time

from src.collect import github_issues
from src.config import DEFAULT_REPO, REPOS, check_repo_name
from src.data import build_dataset
from src.eval import cross_repo, eda, sanity_checks
from src.features import build_features
from src.models import train_eval


def step(title: str, func, *args):
    start = time.time()
    print(f"\n== {title}")
    result = func(*args)
    print(f"   ({time.time() - start:.0f}s)")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="one repository, owner/name")
    group.add_argument("--repos", nargs="+", help="several repositories, one model on all of them")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS")
    parser.add_argument("--skip-collect", action="store_true", help="use the data already collected")
    parser.add_argument("--checks", action="store_true", help="run the sanity checks at the end")
    args = parser.parse_args()
    repos = [check_repo_name(r) for r in (REPOS if args.all else args.repos or [args.repo or DEFAULT_REPO])]

    start = time.time()
    if not args.skip_collect:
        step(f"1. collect {', '.join(repos)} (in parallel)", github_issues.collect_many, repos)
    for i, repo in enumerate(repos, 1):
        tag = f"[{i}/{len(repos)}] {repo}" if len(repos) > 1 else repo
        step(f"2. build dataset {tag}", build_dataset.build, repo)
        step(f"3. features {tag}", build_features.build, repo)
        step(f"4. exploratory {tag}", eda.run, repo)

    if len(repos) > 1:
        step("4b. combine the repositories", build_features.combine, repos)
        step("4c. repositories overview", eda.overview, repos)
    step("5. train + evaluate", train_eval.run, repos)
    if len(repos) >= 3:
        step("6. cross-repo test (leave one repository out)", cross_repo.run, repos)
    if args.checks:
        step("7. sanity checks", sanity_checks.run, repos)
    print(f"\nTotal: {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
