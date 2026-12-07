"""Train the models and compare them to the baseline (ablation by feature group).

Models: logistic regression and random forest, each trained with
text only / text + author / text + author + graph features, so we can see
whether the graph features add value over text-only features.

The split, the baseline and the metrics come from src.eval.metrics;
the ROC figure and the triage queue from src.demo.outputs.
Outputs in reports/<owner>__<repo>/.

Usage:
    python -m src.models.train_eval --repo pydantic/pydantic
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import DEFAULT_REPO, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TARGET, repo_slug
from src.demo.outputs import plot_roc, write_queue
from src.eval.metrics import BASELINE_NAME, baseline_scores, chronological_split, evaluate, split_summary
from src.features.build_features import FEATURE_GROUPS

FEATURE_SETS = {
    "text": FEATURE_GROUPS["text"],
    "text+author": FEATURE_GROUPS["text"] + FEATURE_GROUPS["author"],
    "text+author+graph": FEATURE_GROUPS["text"] + FEATURE_GROUPS["author"] + FEATURE_GROUPS["graph"],
}
MODEL_KINDS = ["logreg", "random_forest"]


def make_model(kind: str):
    if kind == "logreg":
        # All features are counts or rates >= 0: log1p tames the long tails.
        return make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)


def run(repo: str) -> pd.DataFrame:
    folder = PROCESSED_DIR / repo_slug(repo)
    out_dir = REPORTS_DIR / repo_slug(repo)
    out_dir.mkdir(parents=True, exist_ok=True)

    feats = pd.read_parquet(folder / "features.parquet")
    train, valid, test = chronological_split(feats[feats["in_model"]])
    y_train, y_valid = train[TARGET].to_numpy(), valid[TARGET].to_numpy()
    split_info = split_summary(train, valid, test)
    print(json.dumps(split_info, indent=2))

    results, test_scores = [], {}
    s_test = baseline_scores(test)
    results.append(evaluate(BASELINE_NAME, "-", y_valid, baseline_scores(valid), test, s_test))
    test_scores[BASELINE_NAME] = s_test

    importances = []
    for kind in MODEL_KINDS:
        for set_name, cols in FEATURE_SETS.items():
            model = make_model(kind).fit(train[cols], y_train)
            s_valid = model.predict_proba(valid[cols])[:, 1]
            s_test = model.predict_proba(test[cols])[:, 1]
            results.append(evaluate(kind, set_name, y_valid, s_valid, test, s_test))
            test_scores[f"{kind} | {set_name}"] = s_test
            if set_name == "text+author+graph":
                weights = model[-1].coef_[0] if kind == "logreg" else model.feature_importances_
                importances.append(pd.Series(weights, index=cols, name=kind))

    table = pd.DataFrame(results)
    table["test_base_rate"] = test[TARGET].mean()
    table.to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "metrics.md").write_text(
        f"# Results: {repo}\n\nTest base rate (share resolved within 7 days): {test[TARGET].mean():.3f}\n\n"
        + table.drop(columns="test_base_rate").to_markdown(index=False, floatfmt=".3f")
        + "\n\n## Split\n\n```json\n" + json.dumps(split_info, indent=2) + "\n```\n"
    )
    pd.concat(importances, axis=1).sort_values("random_forest", ascending=False).to_csv(
        out_dir / "feature_importance.csv")
    (out_dir / "split.json").write_text(json.dumps(split_info, indent=2))

    plot_roc(test[TARGET].to_numpy(), test_scores, out_dir / "roc_test.png", repo)
    write_queue(table, test, test_scores, out_dir)
    print(table.drop(columns="test_base_rate").to_string(index=False, float_format="%.3f"))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    run(parser.parse_args().repo)


if __name__ == "__main__":
    main()
