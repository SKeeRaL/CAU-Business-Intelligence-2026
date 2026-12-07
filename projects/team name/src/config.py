"""Shared settings for the GitHub issue triage pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Default repository for the single-repo version (fallback plan of the proposal).
DEFAULT_REPO = "pydantic/pydantic"

# Decision time: the model scores an issue 24 hours after it was created.
DECISION_HOURS = 24
# Target: the issue is resolved (closed as completed) within 7 days of creation.
TARGET_DAYS = 7
TARGET = "resolved_within_7d"

# Chronological split, by issue creation time.
TRAIN_FRAC = 0.70
VALID_FRAC = 0.15  # the rest is the test set

# Share of the ranked queue that counts as "top of the queue".
TOP_SHARE = 0.10

RANDOM_STATE = 42


def repo_slug(repo: str) -> str:
    """'owner/name' -> 'owner__name', used for folder and file names."""
    return repo.replace("/", "__")
