# Results: 6 repositories

Repositories: pydantic/pydantic, pandas-dev/pandas, scikit-learn/scikit-learn, python-poetry/poetry, psf/requests, pallets/flask. One model trained on all of them.

Test base rate (share resolved within 7 days): 0.213

Queue metrics (top-10 % share, weekly top-5) are computed inside each repository, then averaged.

| model               | features          |   auc |    f1 |   top10pct_share |   weekly_top5_precision |   valid_auc |
|:--------------------|:------------------|------:|------:|-----------------:|------------------------:|------------:|
| baseline: bug label | -                 | 0.513 | 0.351 |            0.239 |                   0.216 |       0.523 |
| logreg              | text              | 0.568 | 0.359 |            0.262 |                   0.226 |       0.614 |
| logreg              | text+author       | 0.624 | 0.389 |            0.273 |                   0.242 |       0.622 |
| logreg              | text+author+graph | 0.631 | 0.376 |            0.294 |                   0.247 |       0.653 |
| random_forest       | text              | 0.579 | 0.358 |            0.217 |                   0.229 |       0.592 |
| random_forest       | text+author       | 0.597 | 0.361 |            0.254 |                   0.235 |       0.610 |
| random_forest       | text+author+graph | 0.628 | 0.385 |            0.248 |                   0.244 |       0.656 |

## By repository (test set)

| repo                      |   test_rows |   base_rate |   auc_baseline |   auc_logreg_all |   auc_rf_all |   top10_baseline |   top10_logreg_all |   top10_rf_all |
|:--------------------------|------------:|------------:|---------------:|-----------------:|-------------:|-----------------:|-------------------:|---------------:|
| pallets/flask             |      61.000 |       0.164 |          0.500 |            0.459 |        0.614 |            0.333 |              0.167 |          0.000 |
| pandas-dev/pandas         |    2550.000 |       0.193 |          0.487 |            0.622 |        0.621 |            0.200 |              0.329 |          0.376 |
| psf/requests              |     141.000 |       0.163 |          0.496 |            0.506 |        0.496 |            0.214 |              0.214 |          0.071 |
| pydantic/pydantic         |    1513.000 |       0.254 |          0.569 |            0.636 |        0.606 |            0.305 |              0.417 |          0.377 |
| python-poetry/poetry      |     620.000 |       0.169 |          0.592 |            0.601 |        0.621 |            0.177 |              0.274 |          0.306 |
| scikit-learn/scikit-learn |    1488.000 |       0.230 |          0.463 |            0.668 |        0.676 |            0.201 |              0.362 |          0.356 |

## Split

```json
{
  "train": {
    "rows": 29662,
    "from": "2010-04-13",
    "to": "2022-02-04",
    "fast_rate": 0.205,
    "rows_by_repo": {
      "pallets/flask": 1068,
      "pandas-dev/pandas": 16044,
      "psf/requests": 1685,
      "pydantic/pydantic": 1205,
      "python-poetry/poetry": 2842,
      "scikit-learn/scikit-learn": 6818
    }
  },
  "valid": {
    "rows": 6309,
    "from": "2022-02-11",
    "to": "2023-11-30",
    "fast_rate": 0.206,
    "rows_by_repo": {
      "pallets/flask": 94,
      "pandas-dev/pandas": 2883,
      "psf/requests": 104,
      "pydantic/pydantic": 1185,
      "python-poetry/poetry": 986,
      "scikit-learn/scikit-learn": 1057
    }
  },
  "test": {
    "rows": 6373,
    "from": "2023-12-07",
    "to": "2026-12-09",
    "fast_rate": 0.213,
    "rows_by_repo": {
      "pallets/flask": 61,
      "pandas-dev/pandas": 2550,
      "psf/requests": 141,
      "pydantic/pydantic": 1513,
      "python-poetry/poetry": 620,
      "scikit-learn/scikit-learn": 1488
    }
  }
}
```
