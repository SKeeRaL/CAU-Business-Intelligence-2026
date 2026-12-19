# team name

Business Intelligence — Fall 2026 · Chung-Ang University

## Project overview

**GitHub Issue Triage with Social Graph Features.** Popular open-source projects receive more
issues than maintainers can read. 24 hours after an issue is created, we predict whether it will
be resolved within 7 days and rank the open issues into a triage queue, so maintainers handle
the right issues first.

- **BI decision:** which newly created issues a maintainer should triage first this week.
- **Decision time:** created_at + 24 h. **Target:** resolved (closed as completed) within 7 days.
- **Data:** 6 Python repositories, 60,521 issues (pull requests excluded), 2010 to December 2026.
- **Features:** text and first-24-h activity, author history, typed developer-issue-label-repo graph.
- **Models:** logistic regression, random forest, against the rule baseline "bug label = fast".
  ONE model is trained on all repositories; every repository gets the same total weight.
- **Evaluation:** chronological split (same dates for every repository), AUC, F1, share of fast
  issues in the top 10 % of each repository's queue, and a leave-one-repo-out test.

## Results

| Repository | Issues | Rows used by the model | Resolved within 7 days |
|---|---:|---:|---:|
| pandas-dev/pandas | 28,802 | 21,540 | 20.4 % |
| scikit-learn/scikit-learn | 12,445 | 9,394 | 21.6 % |
| python-poetry/poetry | 6,416 | 4,463 | 14.8 % |
| pydantic/pydantic | 5,867 | 3,930 | 24.4 % |
| psf/requests | 4,207 | 1,932 | 25.5 % |
| pallets/flask | 2,784 | 1,223 | 19.4 % |
| **Total** | **60,521** | **42,482** | |

Split: train up to 2022-02, validation 2022-02 to 2023-11, test 2023-12 to 2026-12
(6,373 test issues, 21 % resolved within 7 days).

Test set, all repositories (queue metrics computed in each repository, then averaged):

| Model | Features | AUC | F1 | Top-10 % share | Weekly top-5 |
|---|---|---:|---:|---:|---:|
| Baseline | bug label | 0.513 | 0.351 | 0.239 | 0.216 |
| Logistic regression | text | 0.568 | 0.359 | 0.262 | 0.226 |
| Logistic regression | text + author | 0.624 | 0.389 | 0.273 | 0.242 |
| Logistic regression | text + author + graph | **0.631** | 0.376 | **0.294** | **0.247** |
| Random forest | text + author + graph | 0.628 | 0.385 | 0.248 | 0.244 |

- The signal is modest but consistent: each feature group adds to the previous one, and the
  graph group gives the best AUC and the best top of the queue.
- Repository by repository, the full model beats the baseline on the four large repositories
  (AUC 0.60 to 0.68). requests and flask have only 141 and 61 test issues: their scores are noise.
- **Cross-repo (leave one repository out):** trained without a repository, the model keeps most
  of its value on it (mean AUC 0.574 vs. 0.582 for logistic regression; 0.570 vs. 0.606 for the
  random forest). It transfers to a project it has never seen, with a small loss.
- Strongest features: the past fast-resolution rate of the issue's labels, of the repository and
  of the author, and the maintainers' load.

Full tables: `reports/_all/metrics.md`, `cross_repo.md`, `repos_overview.md`;
figures: `reports/_all/roc_test.png`, `roc_by_repo.png`, `reports/<repo>/eda.png`.

## Code and reproducibility

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# needs a GitHub token for the collection: GITHUB_TOKEN=... or `gh auth login`
.venv/bin/python -m src.run_pipeline --all --checks
```

Collecting the 6 repositories takes about 8 min (repositories in parallel, each read from both
ends at once; pandas is the longest), the whole pipeline about 11 min. The collection is
resumable, so the same command can be run again after an interruption. Once collected, add
`--skip-collect` to rerun the rest in a few minutes. `--repo owner/name` runs one repository
alone, `--repos a/b c/d` any list of public repositories. All versions are pinned in
`requirements.txt` and every random step uses `RANDOM_STATE` from `src/config.py`.

| Step | Module | Output |
|---|---|---|
| 1. Collect issues + timelines (GraphQL, resumable) | `src.collect.github_issues` | `data/raw/<repo>/` |
| 2. Tables, target, exclusions, pseudonyms | `src.data.build_dataset` | `data/processed/<repo>/issues.parquet`, `events.parquet` |
| 3. Leakage-free features at decision time, then combined | `src.features.build_features` | `data/processed/<repo>/features.parquet`, `data/processed/_all/` |
| 4. Exploratory analysis | `src.eval.eda` | `reports/<repo>/eda.png`, `reports/_all/repos_overview.md` |
| 5. Train + evaluate + triage queues | `src.models.train_eval` | `reports/_all/metrics.md`, `roc_test.png`, `roc_by_repo.png` |
| 6. Leave-one-repo-out test | `src.eval.cross_repo` | `reports/_all/cross_repo.md` |
| 7. Sanity checks (pseudonyms, split, no leakage) | `src.eval.sanity_checks` | printed; fails loudly |

Each step can be run alone with `python -m <module> --repo owner/name` or `--all`.

### Live demo

```bash
# queue of the last full week of the test set, for one of the 6 repositories
.venv/bin/python -m src.demo.show_queue --repo pandas-dev/pandas --top 10
# queue of ANY public repository, today, with the model trained on the 6 repositories
.venv/bin/python -m src.demo.triage_repo --repo fastapi/fastapi --top 10
```

### Who owns which part

| Member | Role | Files |
|---|---|---|
| Erwan Itier | Team leader, integration | `README.md`, `requirements.txt`, `.gitignore`, `src/config.py`, `src/run_pipeline.py` |
| Aymeric Jouannet-Mimy | Data lead | `src/collect/` (GitHub API collection), `src/data/` (tables, target, pseudonyms) |
| Marin Lamy | Method lead | `src/features/` (leakage-free features), `src/models/` (training, ablation, final model) |
| Noah Ney | Evaluation lead | `src/eval/` (split, baseline, metrics, EDA, cross-repo test, sanity checks) |
| Clément Talneau | Demo lead | `src/demo/` (ROC figures, triage queues, live demos), `docs/`, `reports/` |

### Leakage rules

1. Every feature only uses events with timestamp <= created_at + 24 h.
2. Labels are rebuilt from label events at 24 h, never taken from the issue's current labels.
3. Author, label and repository "past fast rate" only use past issues whose 7-day outcome was
   already known at decision time.
4. Chronological split with a 7-day embargo between train, validation and test, with the same
   cut dates for every repository.
5. Features are computed repository by repository: nothing leaks from one repository to another.
6. `src.eval.sanity_checks` rebuilds the features of sampled issues from the data as it was at
   their decision time and checks they are identical.

### Dataset choices

- Pull requests are excluded (GraphQL `issues` only).
- Resolved = closed at created_at + 7 days with a reason other than NOT_PLANNED or DUPLICATE
  (issues closed before 2022 have no reason and count as resolved).
- Excluded from the model: issues closed before the 24 h decision time (no triage needed)
  and issues too recent to know their 7-day outcome.
- Usernames are replaced by salted hashes (same salt for every repository); `data/` is not committed.

### Limits

- "Closed" does not always mean "resolved": the close reason only exists since 2022.
- Titles and bodies are their current version, possibly edited after the first 24 hours.
- pandas is half of the rows; repositories are weighted equally in training, but the global
  AUC still mostly reflects the large repositories.

## Deliverables

- Proposal
- Source code
- Presentation and live demo
- Final report

## Data and licensing

Only include data and materials that may be shared in this repository. Do not commit credentials or sensitive personal information.
