"""Shared settings for the GitHub issue triage pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Repositories of the multi-repo study. One model is trained on all of them.
REPOS = [
    "pydantic/pydantic",
    "pandas-dev/pandas",
    "scikit-learn/scikit-learn",
    "python-poetry/poetry",
    "psf/requests",
    "pallets/flask",
]
# Default repository for the single-repo mode (`--repo`).
DEFAULT_REPO = "pydantic/pydantic"
# Folder name used for the combined, multi-repo data and reports.
ALL_SLUG = "_all"

# Decision time: the model scores an issue 24 hours after it was created.
DECISION_HOURS = 24
# Target: the issue is resolved (closed as completed) within 7 days of creation.
TARGET_DAYS = 7
TARGET = "resolved_within_7d"

# Chronological split, by issue creation time. In multi-repo mode the cut
# dates are global: the same dates for every repository.
TRAIN_FRAC = 0.70
VALID_FRAC = 0.15  # the rest is the test set

# Share of the ranked queue that counts as "top of the queue".
TOP_SHARE = 0.10

# Multi-repo training: give every repository the same total weight, so the
# largest repository (pandas) does not decide the model alone.
BALANCE_REPOS = True

RANDOM_STATE = 42


def repo_slug(repo: str) -> str:
    """'owner/name' -> 'owner__name', used for folder and file names."""
    return repo.replace("/", "__")


def check_repo_name(repo: str) -> str:
    """Stop with a clear message if `repo` is not written as owner/name."""
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts):
        raise SystemExit(f"'{repo}' is not a repository name: write it as owner/name, e.g. pydantic/pydantic.")
    return repo
