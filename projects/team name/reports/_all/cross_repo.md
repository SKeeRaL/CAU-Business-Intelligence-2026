# Cross-repo test (leave one repository out), features: text+author+graph

- seen: model trained on all repositories (the held-out one included), training period only
- unseen: model trained without the held-out repository
- same test issues in every column: the held-out repository's test period

| held_out_repo             | model         |   test_rows |   base_rate |   auc_baseline |   auc_seen |   auc_unseen |   top10_baseline |   top10_seen |   top10_unseen |
|:--------------------------|:--------------|------------:|------------:|---------------:|-----------:|-------------:|-----------------:|-------------:|---------------:|
| pydantic/pydantic         | logreg        |        1513 |       0.254 |          0.569 |      0.636 |        0.636 |            0.305 |        0.417 |          0.404 |
| pydantic/pydantic         | random_forest |        1513 |       0.254 |          0.569 |      0.606 |        0.595 |            0.305 |        0.377 |          0.404 |
| pandas-dev/pandas         | logreg        |        2550 |       0.193 |          0.487 |      0.622 |        0.600 |            0.200 |        0.329 |          0.306 |
| pandas-dev/pandas         | random_forest |        2550 |       0.193 |          0.487 |      0.621 |        0.599 |            0.200 |        0.376 |          0.329 |
| scikit-learn/scikit-learn | logreg        |        1488 |       0.230 |          0.463 |      0.668 |        0.688 |            0.201 |        0.362 |          0.423 |
| scikit-learn/scikit-learn | random_forest |        1488 |       0.230 |          0.463 |      0.676 |        0.658 |            0.201 |        0.356 |          0.302 |
| python-poetry/poetry      | logreg        |         620 |       0.169 |          0.592 |      0.601 |        0.585 |            0.177 |        0.274 |          0.258 |
| python-poetry/poetry      | random_forest |         620 |       0.169 |          0.592 |      0.621 |        0.627 |            0.177 |        0.306 |          0.339 |
| psf/requests              | logreg        |         141 |       0.163 |          0.496 |      0.506 |        0.522 |            0.214 |        0.214 |          0.357 |
| psf/requests              | random_forest |         141 |       0.163 |          0.496 |      0.496 |        0.524 |            0.214 |        0.071 |          0.214 |
| pallets/flask             | logreg        |          61 |       0.164 |          0.500 |      0.459 |        0.414 |            0.333 |        0.167 |          0.167 |
| pallets/flask             | random_forest |          61 |       0.164 |          0.500 |      0.614 |        0.414 |            0.333 |        0.000 |          0.000 |

## Mean over repositories

| model         |   auc_baseline |   auc_seen |   auc_unseen |   top10_seen |   top10_unseen |
|:--------------|---------------:|-----------:|-------------:|-------------:|---------------:|
| logreg        |          0.518 |      0.582 |        0.574 |        0.294 |          0.319 |
| random_forest |          0.518 |      0.606 |        0.570 |        0.248 |          0.265 |
