# Results: pydantic/pydantic

Test base rate (share resolved within 7 days): 0.180

| model               | features          |   auc |    f1 |   top10pct_share |   weekly_top5_precision |   valid_auc |
|:--------------------|:------------------|------:|------:|-----------------:|------------------------:|------------:|
| baseline: bug label | -                 | 0.550 | 0.305 |            0.203 |                   0.187 |       0.545 |
| logreg              | text              | 0.551 | 0.323 |            0.203 |                   0.187 |       0.599 |
| logreg              | text+author       | 0.556 | 0.323 |            0.203 |                   0.184 |       0.603 |
| logreg              | text+author+graph | 0.585 | 0.324 |            0.220 |                   0.203 |       0.594 |
| random_forest       | text              | 0.558 | 0.315 |            0.237 |                   0.187 |       0.567 |
| random_forest       | text+author       | 0.542 | 0.315 |            0.271 |                   0.181 |       0.597 |
| random_forest       | text+author+graph | 0.556 | 0.309 |            0.153 |                   0.197 |       0.577 |

## Split

```json
{
  "train": {
    "rows": 2719,
    "from": "2017-05-10",
    "to": "2024-04-12",
    "fast_rate": 0.246
  },
  "valid": {
    "rows": 577,
    "from": "2024-04-19",
    "to": "2025-01-15",
    "fast_rate": 0.291
  },
  "test": {
    "rows": 589,
    "from": "2025-01-23",
    "to": "2026-11-28",
    "fast_rate": 0.18
  }
}
```
