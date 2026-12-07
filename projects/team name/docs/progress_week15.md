# Progress report: GitHub Issue Triage

Status of the project for the progress presentation. Numbers come from
`reports/pydantic__pydantic/` and can be regenerated with `python -m src.run_pipeline`.

## What works

A working end-to-end pipeline on one repository (`pydantic/pydantic`), the fallback scope of the proposal:

1. **Data collection**: GitHub GraphQL API, issues only (no pull requests), with the timeline of
   comments, label events and close/reopen events, with timestamps. Resumable and cached.
2. **Dataset**: target `resolved_within_7d`, decision time = created_at + 24 h, usernames pseudonymized.
3. **Leakage-free features** in three groups: text and first-24-h activity, author history, typed
   developer-issue-label-repo graph.
4. **Evaluation**: chronological split with a 7-day embargo, rule baseline "bug label = fast",
   AUC, F1, top-10 % share, weekly top-5 precision.
5. **Prototype**: ranked triage queue for the last week of the test set, shown in the terminal.

## Data (slide 3 evidence: volume and resolution times)

| | |
|---|---|
| Issues (pull requests excluded) | 5,855 (2017-05 to 2026-12) |
| Median new issues per month | 44 |
| Median time to first close | 80 h |
| Closed within 24 h (no triage needed, excluded) | 32.9 % |
| Issues used by the model | 3,926, of which 24.5 % resolved within 7 days |
| Split (train / valid / test) | 2,719 / 577 / 589 issues; test = 2025-01 to 2026-11 |

## First results (test set, 2025-2026)

| Model | Features | AUC | F1 | Top-10 % share |
|---|---|---|---|---|
| Baseline rule | bug label | 0.550 | 0.305 | 0.203 |
| Logistic regression | text | 0.551 | 0.323 | 0.203 |
| Logistic regression | text + author + graph | **0.585** | 0.324 | 0.220 |
| Random forest | text + author | 0.542 | 0.315 | **0.271** |

Test base rate: 18 % of issues resolved within 7 days.

## What we learned

- **The signal is weak but real**: the best models beat the rule baseline by a small margin.
  The test set is small (589 issues), so the differences are not yet conclusive.
- **The strongest single feature is a graph feature**: the past fast-resolution rate of the
  issue's labels (AUC 0.63 on its own).
- **Leakage matters**: labels change after creation (57.5 % of issues have a bug label at 24 h,
  53.7 % today). The model only sees the labels present at 24 h.
- **A data trap we fixed**: issue templates apply labels in the author's name, so "has applied a
  label" first marked 91 % of authors as triagers. Only labelling someone else's issue counts now (12 %).

## Next steps (week 15-16)

1. Add 4-5 repositories (pandas, scikit-learn, poetry, requests, flask) to reach 30k+ issues.
2. Cross-repository test: train on some repositories, test on an unseen one.
3. Richer features: one feature per label, maintainer response, maintainer load.
4. Final report, demo video, source code cleanup.

## Limitations

- "Closed" is not always "resolved" (close reasons only exist since 2022).
- Title and body are the current version; authors may have edited them after 24 h.
- One repository only, so far.
