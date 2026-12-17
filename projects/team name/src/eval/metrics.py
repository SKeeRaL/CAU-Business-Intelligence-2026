"""Evaluation protocol: chronological split, baseline rule and metrics.

Split: chronological by creation time, 70 % train / 15 % validation / 15 % test.
Embargo: an issue's label (resolved within 7 days) is only known 7 days after
it was created. Train issues whose label would be known after the validation
period starts are dropped (same between validation and test), so no label
from the future is used for training.

Baseline rule: "has a bug label at 24 h = fast".

Multi-repo: the split is done on all repositories together, so the cut dates
are the same for every repository (no repo is tested on a period another one
was trained on). A maintainer only sees the queue of their own repository, so
the queue metrics (top-10 % share, weekly top-5) are computed inside each
repository and then averaged; AUC and F1 are computed on all test issues.

Metrics on the test set:
- AUC
- F1 at the threshold that gives the best F1 on the validation set
- top-10 % share: share of fast-resolved issues in the top 10 % of the ranked test set
- weekly top-5 precision: each week, rank that week's issues and count how many
  of the top 5 were resolved fast (the "Monday morning queue" scenario; the repo
  gets about 7 issues a week still open at 24 h, so the top 10 would be most of it)
`evaluate_by_repo` gives the same metrics for each repository on its own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

from src.config import RANDOM_STATE, TARGET, TARGET_DAYS, TOP_SHARE, TRAIN_FRAC, VALID_FRAC

BASELINE_NAME = "baseline: bug label"


def chronological_split(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = rows.sort_values("created_at").reset_index(drop=True)
    n = len(rows)
    train = rows.iloc[: int(n * TRAIN_FRAC)]
    valid = rows.iloc[int(n * TRAIN_FRAC): int(n * (TRAIN_FRAC + VALID_FRAC))]
    test = rows.iloc[int(n * (TRAIN_FRAC + VALID_FRAC)):]
    horizon = pd.Timedelta(days=TARGET_DAYS)
    train = train[train["created_at"] + horizon <= valid["created_at"].min()]
    valid = valid[valid["created_at"] + horizon <= test["created_at"].min()]
    return train, valid, test


def split_summary(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> dict:
    summary = {}
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        summary[name] = {"rows": len(part), "from": str(part["created_at"].min().date()),
                         "to": str(part["created_at"].max().date()),
                         "fast_rate": round(float(part[TARGET].mean()), 3)}
        if "repo" in part and part["repo"].nunique() > 1:
            summary[name]["rows_by_repo"] = part["repo"].value_counts().sort_index().to_dict()
    return summary


def check_split(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    """The three parts must follow each other in time, with the 7-day embargo."""
    horizon = pd.Timedelta(days=TARGET_DAYS)
    assert train["created_at"].max() + horizon <= valid["created_at"].min(), "train overlaps validation"
    assert valid["created_at"].max() + horizon <= test["created_at"].min(), "validation overlaps test"


def baseline_scores(frame: pd.DataFrame) -> np.ndarray:
    """Rule baseline: 1 if the issue has a bug label 24 h after creation, else 0."""
    return frame["label_bug"].to_numpy().astype(float)


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def rank(scores: np.ndarray, seed: int = RANDOM_STATE) -> np.ndarray:
    """Order by score, ties broken at random (the baseline has many ties)."""
    noise = np.random.default_rng(seed).random(len(scores))
    return np.lexsort((noise, -scores))


def top_share(y: np.ndarray, scores: np.ndarray, share: float = TOP_SHARE) -> float:
    k = max(1, int(round(len(y) * share)))
    return float(y[rank(scores)[:k]].mean())


def per_repo_mean(frame: pd.DataFrame, scores: np.ndarray, metric) -> float:
    """Average of `metric(part, part_scores)` over the repositories of `frame`."""
    if "repo" not in frame or frame["repo"].nunique() <= 1:
        return metric(frame, np.asarray(scores))
    scores = pd.Series(np.asarray(scores), index=frame.index)
    values = [metric(part, scores[part.index].to_numpy()) for _, part in frame.groupby("repo")]
    return float(np.nanmean(values))


def week_of(frame: pd.DataFrame) -> pd.Series:
    return frame["decision_time"].dt.tz_localize(None).dt.to_period("W-SUN")


def weekly_top_k(frame: pd.DataFrame, scores: np.ndarray, k: int = 5) -> float:
    frame = frame.assign(score=scores, week=week_of(frame))
    values = []
    for _, week in frame.groupby("week"):
        if len(week) >= k:
            top = week.iloc[rank(week["score"].to_numpy())[:k]]
            values.append(top[TARGET].mean())
    return float(np.mean(values)) if values else float("nan")


def safe_auc(y, scores) -> float:
    """AUC, or NaN when only one class is present (tiny test sets)."""
    return roc_auc_score(y, scores) if len(np.unique(y)) == 2 else float("nan")


def evaluate(name: str, features: str, y_valid, s_valid, test: pd.DataFrame, s_test) -> dict:
    y_test = test[TARGET].to_numpy()
    threshold = best_f1_threshold(y_valid, s_valid)
    return {
        "model": name,
        "features": features,
        "auc": safe_auc(y_test, s_test),
        "f1": f1_score(y_test, s_test >= threshold),
        "top10pct_share": per_repo_mean(test, s_test, lambda part, s: top_share(part[TARGET].to_numpy(), s)),
        "weekly_top5_precision": per_repo_mean(test, s_test, weekly_top_k),
        "valid_auc": safe_auc(y_valid, s_valid),
    }


def evaluate_by_repo(name: str, features: str, test: pd.DataFrame, s_test) -> list[dict]:
    """Test metrics of one model, repository by repository."""
    scores = pd.Series(np.asarray(s_test), index=test.index)
    rows = []
    for repo, part in test.groupby("repo"):
        y, s = part[TARGET].to_numpy(), scores[part.index].to_numpy()
        rows.append({"repo": repo, "model": name, "features": features, "test_rows": len(part),
                     "base_rate": float(y.mean()), "auc": safe_auc(y, s),
                     "top10pct_share": top_share(y, s), "weekly_top5_precision": weekly_top_k(part, s)})
    return rows
