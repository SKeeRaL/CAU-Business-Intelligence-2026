"""Evaluation protocol: chronological split, baseline rule and metrics.

Split: chronological by creation time, 70 % train / 15 % validation / 15 % test.
Embargo: an issue's label (resolved within 7 days) is only known 7 days after
it was created. Train issues whose label would be known after the validation
period starts are dropped (same between validation and test), so no label
from the future is used for training.

Baseline rule: "has a bug label at 24 h = fast".

Metrics on the test set:
- AUC
- F1 at the threshold that gives the best F1 on the validation set
- top-10 % share: share of fast-resolved issues in the top 10 % of the ranked test set
- weekly top-5 precision: each week, rank that week's issues and count how many
  of the top 5 were resolved fast (the "Monday morning queue" scenario; the repo
  gets about 7 issues a week still open at 24 h, so the top 10 would be most of it)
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
    return {
        name: {"rows": len(part), "from": str(part["created_at"].min().date()),
               "to": str(part["created_at"].max().date()), "fast_rate": round(float(part[TARGET].mean()), 3)}
        for name, part in [("train", train), ("valid", valid), ("test", test)]
    }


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


def evaluate(name: str, features: str, y_valid, s_valid, test: pd.DataFrame, s_test) -> dict:
    y_test = test[TARGET].to_numpy()
    threshold = best_f1_threshold(y_valid, s_valid)
    return {
        "model": name,
        "features": features,
        "auc": roc_auc_score(y_test, s_test),
        "f1": f1_score(y_test, s_test >= threshold),
        "top10pct_share": top_share(y_test, s_test),
        "weekly_top5_precision": weekly_top_k(test, s_test),
        "valid_auc": roc_auc_score(y_valid, s_valid),
    }
