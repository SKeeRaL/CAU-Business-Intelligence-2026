"""Train the models and compare them to the baseline (ablation by feature group).

Models: logistic regression and random forest, each trained with
text only / text + author / text + author + graph features, so we can see
whether the graph features add value over text-only features.

Single repo (`--repo`): trained and tested on that repository, outputs in
reports/<owner>__<repo>/.
Several repos (`--repos` or `--all`): ONE model trained on all of them
(data/processed/_all/features.parquet, built by src.features.build_features),
with a global chronological split. Every repository gets the same total
weight in training (config.BALANCE_REPOS), so pandas does not decide the model
alone. Results, global and repo by repo, in reports/_all/.
The best model (by validation AUC) is then trained again on every issue whose
outcome is known and saved to data/models/final_model.joblib, for
src.demo.triage_repo (the queue of any repository, today).

The split, the baseline and the metrics come from src.eval.metrics;
the ROC figures and the triage queues from src.demo.outputs.

Usage:
    python -m src.models.train_eval --repo pydantic/pydantic
    python -m src.models.train_eval --all
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import (ALL_SLUG, BALANCE_REPOS, DATA_DIR, DEFAULT_REPO, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, REPOS,
                        TARGET, check_repo_name, repo_slug)
from src.demo.outputs import best_model_key, plot_roc, plot_roc_by_repo, write_queue, write_queues_by_repo
from src.eval.metrics import (BASELINE_NAME, baseline_scores, check_split, chronological_split, evaluate,
                              evaluate_by_repo, split_summary)
from src.features.build_features import FEATURE_GROUPS

FEATURE_SETS = {
    "text": FEATURE_GROUPS["text"],
    "text+author": FEATURE_GROUPS["text"] + FEATURE_GROUPS["author"],
    "text+author+graph": FEATURE_GROUPS["text"] + FEATURE_GROUPS["author"] + FEATURE_GROUPS["graph"],
}
MODEL_KINDS = ["logreg", "random_forest"]
FINAL_MODEL = DATA_DIR / "models" / "final_model.joblib"


def signed_log1p(x):
    """log1p that also works for the relative features, which can be negative."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(kind: str):
    if kind == "logreg":
        # Most features are counts with long tails: a log scale tames them.
        return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(),
                             LogisticRegression(max_iter=3000))
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)


def repo_weights(frame: pd.DataFrame) -> np.ndarray | None:
    """Sample weights that give every repository the same total weight (None = no weighting)."""
    if not BALANCE_REPOS or "repo" not in frame or frame["repo"].nunique() <= 1:
        return None
    counts = frame["repo"].map(frame["repo"].value_counts())
    weights = 1.0 / counts.to_numpy()
    return weights * len(frame) / weights.sum()


def fit(kind: str, cols: list[str], train: pd.DataFrame):
    model = make_model(kind)
    weights = repo_weights(train)
    if weights is None:
        return model.fit(train[cols], train[TARGET])
    key = "logisticregression__sample_weight" if kind == "logreg" else "sample_weight"
    return model.fit(train[cols], train[TARGET], **{key: weights})


def load_rows(repos: list[str]) -> tuple[pd.DataFrame, str, str]:
    """Model rows, output folder name and display name for one repo or the combined repos."""
    if len(repos) == 1:
        slug, name = repo_slug(check_repo_name(repos[0])), repos[0]
    else:
        slug, name = ALL_SLUG, f"{len(repos)} repositories"
    path = PROCESSED_DIR / slug / "features.parquet"
    if not path.exists():
        hint = f"--repo {repos[0]}" if len(repos) == 1 else "--all (or the same --repos)"
        raise SystemExit(f"No features for {name}: run `python -m src.features.build_features {hint}` first.")
    feats = pd.read_parquet(path)
    feats = feats[feats["in_model"] & feats["repo"].isin(repos)]
    missing = sorted(set(repos) - set(feats["repo"]))
    if missing:
        raise SystemExit(f"{', '.join(missing)} missing from {path}: rebuild the features with "
                         "`python -m src.features.build_features --all`.")
    return feats, slug, name


def run(repos: list[str] | str) -> pd.DataFrame:
    repos = [repos] if isinstance(repos, str) else list(repos)
    rows, slug, name = load_rows(repos)
    out_dir = REPORTS_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    train, valid, test = chronological_split(rows)
    check_split(train, valid, test)
    y_valid = valid[TARGET].to_numpy()
    split_info = split_summary(train, valid, test)
    print(json.dumps(split_info, indent=2))

    results, by_repo, test_scores = [], [], {}
    s_test = baseline_scores(test)
    results.append(evaluate(BASELINE_NAME, "-", y_valid, baseline_scores(valid), test, s_test))
    by_repo += evaluate_by_repo(BASELINE_NAME, "-", test, s_test)
    test_scores[BASELINE_NAME] = s_test

    importances = []
    for kind in MODEL_KINDS:
        for set_name, cols in FEATURE_SETS.items():
            model = fit(kind, cols, train)
            s_valid = model.predict_proba(valid[cols])[:, 1]
            s_test = model.predict_proba(test[cols])[:, 1]
            results.append(evaluate(kind, set_name, y_valid, s_valid, test, s_test))
            by_repo += evaluate_by_repo(kind, set_name, test, s_test)
            test_scores[f"{kind} | {set_name}"] = s_test
            if set_name == "text+author+graph":
                weights = model[-1].coef_[0] if kind == "logreg" else model.feature_importances_
                importances.append(pd.Series(weights, index=cols, name=kind))

    table = pd.DataFrame(results)
    table["test_base_rate"] = test[TARGET].mean()
    table.to_csv(out_dir / "metrics.csv", index=False)
    repo_table = pd.DataFrame(by_repo)
    repo_table.to_csv(out_dir / "metrics_by_repo.csv", index=False)

    queue_note = ("Queue metrics (top-10 % share, weekly top-5) are computed inside each repository, "
                  "then averaged.\n\n" if len(repos) > 1 else "")
    text = (f"# Results: {name}\n\n"
            + (f"Repositories: {', '.join(repos)}. One model trained on all of them.\n\n" if len(repos) > 1 else "")
            + f"Test base rate (share resolved within 7 days): {test[TARGET].mean():.3f}\n\n" + queue_note
            + table.drop(columns="test_base_rate").to_markdown(index=False, floatfmt=".3f"))
    if len(repos) > 1:
        text += "\n\n## By repository (test set)\n\n" + repo_summary(repo_table).to_markdown(floatfmt=".3f")
    text += "\n\n## Split\n\n```json\n" + json.dumps(split_info, indent=2) + "\n```\n"
    (out_dir / "metrics.md").write_text(text)
    pd.concat(importances, axis=1).sort_values("random_forest", ascending=False).to_csv(
        out_dir / "feature_importance.csv")
    (out_dir / "split.json").write_text(json.dumps(split_info, indent=2))

    plot_roc(test[TARGET].to_numpy(), test_scores, out_dir / "roc_test.png", name)
    if len(repos) > 1:
        plot_roc_by_repo(test, test_scores, out_dir / "roc_by_repo.png")
        write_queues_by_repo(table, test, test_scores, out_dir)
    else:
        write_queue(table, test, test_scores, out_dir)
    print(table.drop(columns="test_base_rate").to_string(index=False, float_format="%.3f"))
    if len(repos) > 1:
        print(repo_summary(repo_table).round(3).to_string())
        save_final_model(table, rows, repos)
    return table


def save_final_model(table: pd.DataFrame, rows: pd.DataFrame, repos: list[str]) -> None:
    """Train the best model again on all known outcomes and save it for the live demo."""
    key, valid_auc = best_model_key(table)
    kind, set_name = key.split(" | ")
    cols = FEATURE_SETS[set_name]
    model = fit(kind, cols, rows)
    FINAL_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "name": key, "valid_auc": valid_auc, "repos": repos,
                 "trained_on_rows": len(rows), "trained_at": datetime.now(timezone.utc).isoformat()}, FINAL_MODEL)
    print(f"final model ({key}) trained on {len(rows)} issues, saved to {FINAL_MODEL}")


def repo_summary(repo_table: pd.DataFrame) -> pd.DataFrame:
    """One line per repository: test size, base rate and AUC of the baseline and of the full models."""
    keep = {BASELINE_NAME: "baseline", "logreg | text+author+graph": "logreg_all",
            "random_forest | text+author+graph": "rf_all"}
    t = repo_table.assign(key=repo_table["model"] + np.where(repo_table["features"] == "-", "",
                                                             " | " + repo_table["features"]))
    t = t[t["key"].isin(keep)].assign(key=lambda d: d["key"].map(keep))
    auc = t.pivot(index="repo", columns="key", values="auc").add_prefix("auc_")
    top = t.pivot(index="repo", columns="key", values="top10pct_share").add_prefix("top10_")
    size = t.groupby("repo")[["test_rows", "base_rate"]].first()
    return pd.concat([size, auc, top], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo", help="one repository, owner/name")
    group.add_argument("--repos", nargs="+", help="several repositories, one model on all of them")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS")
    args = parser.parse_args()
    run(REPOS if args.all else args.repos or [args.repo or DEFAULT_REPO])


if __name__ == "__main__":
    main()
