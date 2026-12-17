"""Demo outputs: ROC figures and the ranked triage queues.

The queue is what a maintainer would see on Monday morning: the issues of the
last full week of the test set, ranked by the best model (chosen on the
validation set, never on the test set).

Multi-repo: one model for all repositories, but one queue per repository
(a maintainer only triages their own project): reports/_all/queues/<repo>.csv,
plus one ROC curve per repository (roc_by_repo.png).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.config import TARGET, repo_slug
from src.eval.metrics import BASELINE_NAME, rank, week_of

ROC_CURVES = [BASELINE_NAME, "logreg | text", "logreg | text+author+graph",
              "random_forest | text", "random_forest | text+author+graph"]


def plot_roc(y, scores: dict, path, repo: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    for name in ROC_CURVES:
        if name in scores:
            fpr, tpr, _ = roc_curve(y, scores[name])
            ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, scores[name]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC on test set: {repo}")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc_by_repo(test: pd.DataFrame, scores: dict, path) -> None:
    """One small ROC panel per repository: baseline vs. the two full models."""
    names = [BASELINE_NAME, "logreg | text+author+graph", "random_forest | text+author+graph"]
    repos = sorted(test["repo"].unique())
    cols = 3
    fig, axes = plt.subplots(int(np.ceil(len(repos) / cols)), cols, figsize=(5 * cols, 4.6 * np.ceil(len(repos) / cols)),
                             squeeze=False)
    positions = {idx: pos for pos, idx in enumerate(test.index)}
    for ax, repo in zip(axes.flat, repos):
        part = test[test["repo"] == repo]
        rows = [positions[i] for i in part.index]
        y = part[TARGET].to_numpy()
        for name in names:
            if name in scores and len(np.unique(y)) == 2:
                s = np.asarray(scores[name])[rows]
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, label=f"{name.split(' |')[0]} ({roc_auc_score(y, s):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(title=f"{repo} (n={len(part)})", xlabel="FPR", ylabel="TPR")
        ax.legend(fontsize=7, loc="lower right")
    for ax in list(axes.flat)[len(repos):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def best_model_key(table: pd.DataFrame) -> tuple[str, float]:
    """Best model by validation AUC (never chosen on the test set)."""
    models = table[table["model"] != BASELINE_NAME]
    best = models.loc[models["valid_auc"].idxmax()]
    return f"{best['model']} | {best['features']}", float(best["valid_auc"])


def queue_of_last_week(test: pd.DataFrame, scores) -> tuple[pd.DataFrame, str]:
    frame = test.assign(score=np.asarray(scores), week=week_of(test))
    weeks = sorted(frame["week"].unique())
    week = frame[frame["week"] == weeks[-1]]
    if len(week) < 5 and len(weeks) > 1:  # the last week may be partial
        week = frame[frame["week"] == weeks[-2]]
    queue = week.iloc[rank(week["score"].to_numpy())]
    queue = queue[["issue", "title", "labels_24h", "score", TARGET]].rename(
        columns={TARGET: "actually_resolved_within_7d"})
    queue.insert(0, "rank", range(1, len(queue) + 1))
    return queue, str(week["week"].iloc[0])


def write_queue(table: pd.DataFrame, test: pd.DataFrame, scores: dict, out_dir) -> pd.DataFrame:
    """Ranked triage queue of the last full week of the test set, best model by validation AUC."""
    key, valid_auc = best_model_key(table)
    queue, week = queue_of_last_week(test, scores[key])
    queue.to_csv(out_dir / "triage_queue_last_week.csv", index=False)
    (out_dir / "best_model.txt").write_text(f"{key} (validation AUC {valid_auc:.3f})\nqueue week: {week}\n")
    return queue


def write_queues_by_repo(table: pd.DataFrame, test: pd.DataFrame, scores: dict, out_dir) -> None:
    """Multi-repo: the same best model, one queue per repository in out_dir/queues/."""
    key, valid_auc = best_model_key(table)
    all_scores = pd.Series(np.asarray(scores[key]), index=test.index)
    queue_dir = out_dir / "queues"
    queue_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{key} (validation AUC {valid_auc:.3f}), trained on all repositories"]
    for repo, part in test.groupby("repo"):
        queue, week = queue_of_last_week(part, all_scores[part.index])
        queue.to_csv(queue_dir / f"{repo_slug(repo)}.csv", index=False)
        lines.append(f"{repo}: queue week {week}, {len(queue)} issues")
    (out_dir / "best_model.txt").write_text("\n".join(lines) + "\n")
