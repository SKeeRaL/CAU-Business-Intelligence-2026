"""Exploratory analysis: issue volume and resolution times (proposal, slide 3).

Also shows why labels must be taken at decision time: compares the share of
issues with a bug label at 24 h to the share that has one today.

Usage:
    python -m src.eval.eda --repo pydantic/pydantic
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DEFAULT_REPO, PROCESSED_DIR, REPORTS_DIR, repo_slug


def run(repo: str) -> None:
    folder = PROCESSED_DIR / repo_slug(repo)
    out_dir = REPORTS_DIR / repo_slug(repo)
    out_dir.mkdir(parents=True, exist_ok=True)
    issues = pd.read_parquet(folder / "issues.parquet")
    feats = pd.read_parquet(folder / "features.parquet")

    hours = (issues["first_close_at"] - issues["created_at"]).dt.total_seconds() / 3600
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    monthly = issues.set_index("created_at").resample("ME").size()
    axes[0].plot(monthly.index, monthly.values)
    axes[0].set(title="New issues per month", xlabel="month", ylabel="issues")

    axes[1].hist(np.log10(hours.dropna().clip(lower=0.01)), bins=50)
    for h, name in [(24, "24 h"), (24 * 7, "7 days")]:
        axes[1].axvline(np.log10(h), color="red", ls="--", lw=1)
        axes[1].text(np.log10(h), axes[1].get_ylim()[1] * 0.9, f" {name}", color="red")
    axes[1].set(title="Time to first close (closed issues)", xlabel="log10(hours)", ylabel="issues")

    known = issues[~issues["censored"]]
    yearly = known.groupby(known["created_at"].dt.year)["resolved_within_7d"].mean()
    axes[2].bar(yearly.index.astype(str), yearly.values)
    axes[2].set(title="Share resolved within 7 days, by year", ylabel="share")
    axes[2].tick_params(axis="x", rotation=45)
    fig.suptitle(repo)
    fig.tight_layout()
    fig.savefig(out_dir / "eda.png", dpi=130)
    plt.close(fig)

    bug_now = issues["labels_now"].map(lambda labs: any("bug" in lab.lower() for lab in labs)).mean()
    bug_24h = feats["label_bug"].mean()
    model_rows = issues[issues["in_model"]]
    lines = [
        f"# Exploratory analysis: {repo}",
        "",
        f"- Issues (pull requests excluded): {len(issues)}",
        f"- Period: {issues['created_at'].min().date()} to {issues['created_at'].max().date()}",
        f"- Median new issues per month: {monthly.median():.0f}",
        f"- Closed issues: {issues['closed_at'].notna().mean():.1%}",
        f"- Median time to first close: {hours.median():.1f} h",
        f"- Closed within 24 h (no triage needed, excluded): {issues['closed_before_decision'].mean():.1%}",
        f"- Censored (too recent to know the 7-day outcome, excluded): {issues['censored'].sum()}",
        f"- Rows used by the model: {len(model_rows)}; resolved within 7 days: {model_rows['resolved_within_7d'].mean():.1%}",
        f"- Close reasons: {issues['state_reason'].value_counts(dropna=False).to_dict()}",
        "",
        "## Leakage check: labels",
        "",
        f"- Issues with a bug label today: {bug_now:.1%}",
        f"- Issues with a bug label 24 h after creation: {bug_24h:.1%}",
        "- Labels added after the decision time must not be used: the model only sees the 24 h labels.",
        "",
        "![EDA](eda.png)",
    ]
    (out_dir / "eda_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:-2]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    run(parser.parse_args().repo)


if __name__ == "__main__":
    main()
