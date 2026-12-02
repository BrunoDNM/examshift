| Condition               | Access    | Conformal      |    MAE |   MAE SD |     R2 |   Worst-group MAE |   PICP90 |   MPIW |
|:------------------------|:----------|:---------------|-------:|---------:|-------:|------------------:|---------:|-------:|
| erm                     | none      | marginal       | 82.574 |    0.637 | 0.3641 |            90.676 |   0.8627 | 295.84 |
| weight_only             | unlabeled | marginal       | 82.916 |    0.096 | 0.3614 |            90.87  |   0.8629 | 295.52 |
| dro_only                | none      | marginal       | 82.888 |    0.433 | 0.3609 |            90.645 |   0.8625 | 295.79 |
| dro_group_conformal     | none      | group          | 82.888 |    0.433 | 0.3609 |            90.645 |   0.8599 | 294.06 |
| full_source_only        | none      | group          | 82.69  |    0.246 | 0.362  |            90.404 |   0.8598 | 294.8  |
| full_transductive       | unlabeled | group          | 83.455 |    0.242 | 0.3531 |            91.988 |   0.861  | 297.82 |
| full_weighted_conformal | unlabeled | group_weighted | 83.455 |    0.242 | 0.3531 |            91.988 |   0.8571 | 295.21 |