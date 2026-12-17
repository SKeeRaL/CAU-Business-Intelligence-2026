"""Cross-repo test (leave-one-repo-out): does the model transfer to a project it has never seen?

For each repository R:
- "unseen": the model is trained on the training period of the OTHER
  repositories only, then tested on R's test period;
- "seen": the usual multi-repo model, trained on the training period of all
  repositories (R included), tested on the same R test issues;
- the baseline rule "bug label = fast" on the same issues.
Same global split dates as src.models.train_eval, so the test period is the
same in every column and nothing from the future is used.

A drop from "seen" to "unseen" means part of what the model learned is
specific to each project. Whatever the result, it is written in the report.

Outputs: reports/_all/cross_repo.csv and cross_repo.md.

Usage:
    python -m src.eval.cross_repo --all
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.config import ALL_SLUG, REPORTS_DIR, REPOS, TARGET
from src.eval.metrics import baseline_scores, chronological_split, safe_auc, top_share
from src.models.train_eval import FEATURE_SETS, MODEL_KINDS, fit, load_rows

FEATURES = "text+author+graph"


def run(repos: list[str]) -> pd.DataFrame:
    if len(repos) < 3:
        raise SystemExit("The leave-one-repo-out test needs at least 3 repositories.")
    rows, _, _ = load_rows(repos)
    train, _, test = chronological_split(rows)
    cols = FEATURE_SETS[FEATURES]
    seen = {kind: fit(kind, cols, train) for kind in MODEL_KINDS}

    results = []
    for held_out in repos:
        part = test[test["repo"] == held_out]
        y = part[TARGET].to_numpy()
        if len(part) == 0 or len(np.unique(y)) < 2:
            print(f"{held_out}: not enough test issues, skipped")
            continue
        others = train[train["repo"] != held_out]
        s_base = baseline_scores(part)
        for kind in MODEL_KINDS:
            unseen = fit(kind, cols, others)
            s_seen = seen[kind].predict_proba(part[cols])[:, 1]
            s_unseen = unseen.predict_proba(part[cols])[:, 1]
            results.append({
                "held_out_repo": held_out, "model": kind, "test_rows": len(part), "base_rate": float(y.mean()),
                "auc_baseline": safe_auc(y, s_base), "auc_seen": safe_auc(y, s_seen),
                "auc_unseen": safe_auc(y, s_unseen),
                "top10_baseline": top_share(y, s_base), "top10_seen": top_share(y, s_seen),
                "top10_unseen": top_share(y, s_unseen),
            })
        print(f"{held_out}: done ({len(part)} test issues)")

    table = pd.DataFrame(results)
    out_dir = REPORTS_DIR / ALL_SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "cross_repo.csv", index=False)
    mean = table.groupby("model")[["auc_baseline", "auc_seen", "auc_unseen", "top10_seen", "top10_unseen"]].mean()
    (out_dir / "cross_repo.md").write_text(
        f"# Cross-repo test (leave one repository out), features: {FEATURES}\n\n"
        "- seen: model trained on all repositories (the held-out one included), training period only\n"
        "- unseen: model trained without the held-out repository\n"
        "- same test issues in every column: the held-out repository's test period\n\n"
        + table.to_markdown(index=False, floatfmt=".3f")
        + "\n\n## Mean over repositories\n\n" + mean.to_markdown(floatfmt=".3f") + "\n"
    )
    print(table.to_string(index=False, float_format="%.3f"))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repos", nargs="+", help="repositories (at least 3)")
    group.add_argument("--all", action="store_true", help="every repository of config.REPOS (default)")
    args = parser.parse_args()
    run(args.repos or REPOS)


if __name__ == "__main__":
    main()
