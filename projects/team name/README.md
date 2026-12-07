# team name

Business Intelligence — Fall 2026 · Chung-Ang University

## Project overview

**GitHub Issue Triage with Social Graph Features.** Popular open-source projects receive more
issues than maintainers can read. 24 hours after an issue is created, we predict whether it will
be resolved within 7 days and rank the open issues into a triage queue, so maintainers handle
the right issues first.

- **BI decision:** which newly created issues a maintainer should triage first this week.
- **Decision time:** created_at + 24 h. **Target:** resolved (closed as completed) within 7 days.
- **Features:** text and first-24-h activity, author history, typed developer-issue-label-repo graph.
- **Models:** logistic regression, random forest, against the rule baseline "bug label = fast".
- **Evaluation:** chronological split, AUC, F1, share of fast issues in the top 10 % of the queue.

Current state: working end-to-end pipeline on one repository (`pydantic/pydantic`).

## Code and reproducibility

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# needs a GitHub token: GITHUB_TOKEN=... or `gh auth login`
.venv/bin/python -m src.run_pipeline --repo pydantic/pydantic
```

Steps (each can be run alone with `python -m <module> --repo owner/name`):

| Step | Module | Output |
|---|---|---|
| 1. Collect issues + timelines (GraphQL, resumable) | `src.collect.github_issues` | `data/raw/<repo>/` |
| 2. Tables, target, exclusions, pseudonyms | `src.data.build_dataset` | `data/processed/<repo>/issues.parquet`, `events.parquet` |
| 3. Leakage-free features at decision time | `src.features.build_features` | `data/processed/<repo>/features.parquet` |
| 4. Exploratory analysis | `src.eval.eda` | `reports/<repo>/eda.png`, `eda_summary.md` |
| 5. Train + evaluate + triage queue | `src.models.train_eval` | `reports/<repo>/metrics.md`, `roc_test.png`, `triage_queue_last_week.csv` |

Live demo (after the pipeline has run): `.venv/bin/python -m src.demo.show_queue --top 10`

### Who owns which part

| Member | Role | Files |
|---|---|---|
| Erwan Itier | Team leader, integration | `README.md`, `requirements.txt`, `.gitignore`, `src/config.py`, `src/run_pipeline.py` |
| Aymeric Jouannet-Mimy | Data lead | `src/collect/` (GitHub API collection), `src/data/` (tables, target, pseudonyms) |
| Marin Lamy | Method lead | `src/features/` (leakage-free features), `src/models/` (training, ablation) |
| Noah Ney | Evaluation lead | `src/eval/metrics.py` (split, baseline, metrics), `src/eval/eda.py` (exploratory analysis) |
| Clément Talneau | Demo lead | `src/demo/` (ROC figure, triage queue, terminal demo), `docs/progress_week15.md`, `reports/` |

### Leakage rules

1. Every feature only uses events with timestamp <= created_at + 24 h.
2. Labels are rebuilt from label events at 24 h, never taken from the issue's current labels.
3. Author and label "past fast rate" only use past issues whose 7-day outcome was already known at decision time.
4. Chronological split with a 7-day embargo between train, validation and test.

### Dataset choices

- Pull requests are excluded (GraphQL `issues` only).
- Resolved = closed at created_at + 7 days with a reason other than NOT_PLANNED or DUPLICATE
  (issues closed before 2022 have no reason and count as resolved).
- Excluded from the model: issues closed before the 24 h decision time (no triage needed)
  and issues too recent to know their 7-day outcome.
- Usernames are replaced by salted hashes; `data/` is not committed.

## Deliverables

- Proposal
- Source code / notebooks
- Presentation
- Final report

## Data and licensing

Only include data and materials that may be shared in this repository. Do not commit credentials or sensitive personal information.
