# Results: pydantic/pydantic

Test base rate (share resolved within 7 days): 0.178

| model               | features          |   auc |    f1 |   top10pct_share |   weekly_top5_precision |   valid_auc |
|:--------------------|:------------------|------:|------:|-----------------:|------------------------:|------------:|
| baseline: bug label | -                 | 0.556 | 0.302 |            0.186 |                   0.190 |       0.544 |
| logreg              | text              | 0.557 | 0.323 |            0.203 |                   0.190 |       0.600 |
| logreg              | text+author       | 0.563 | 0.327 |            0.203 |                   0.190 |       0.605 |
| logreg              | text+author+graph | 0.635 | 0.327 |            0.288 |                   0.206 |       0.595 |
| random_forest       | text              | 0.560 | 0.301 |            0.254 |                   0.187 |       0.571 |
| random_forest       | text+author       | 0.548 | 0.320 |            0.237 |                   0.187 |       0.595 |
| random_forest       | text+author+graph | 0.580 | 0.328 |            0.203 |                   0.200 |       0.565 |

## Split

```json
{
  "train": {
    "rows": 2736,
    "from": "2017-05-10",
    "to": "2024-04-16",
    "fast_rate": 0.247
  },
  "valid": {
    "rows": 577,
    "from": "2024-04-23",
    "to": "2025-01-17",
    "fast_rate": 0.291
  },
  "test": {
    "rows": 590,
    "from": "2025-01-24",
    "to": "2026-12-07",
    "fast_rate": 0.178
  }
}
```
