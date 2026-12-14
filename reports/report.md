# Predictive maintenance — executed results

## Dataset and audit

Downloaded 10,000 AI4I records; 339 failures (3.39%). Removed 0 exact duplicates. Missing cells: 0. Failure-mode union disagrees with the aggregate label on 27 rows; the original target is preserved. SQLite supplies the model training table and analytical queries.

## Experiment design

Current-row classification uses a seeded stratified 60/20/20 train/validation/test split. Five-fold randomized search maximizes average precision on training data. Imputation, scaling, encoding and class weighting are fitted inside each fold. Thresholds maximize validation F1; model choice uses validation average precision. The held-out test is used for final reporting only. IDs and all five failure-mode targets are excluded. The random split measures synthetic in-distribution classification, not future deployment performance.

## Selected classifier

LightGBM was selected using validation average precision. Its held-out precision is 0.769, recall 0.735, F1 0.752, ROC-AUC 0.961, and average precision 0.814. Test confusion counts: TN=1917, FP=15, FN=18, TP=50. The threshold 0.5445 optimizes validation F1, not a maintenance cost function. Scores from weighted training are not calibrated risk estimates.

| model              |   precision |   recall |     f1 |   roc_auc |   average_precision |   fit_seconds |
|:-------------------|------------:|---------:|-------:|----------:|--------------------:|--------------:|
| LogisticRegression |      0.2993 |   0.6029 | 0.4000 |    0.9032 |              0.3875 |        0.9851 |
| DecisionTree       |      0.7213 |   0.6471 | 0.6822 |    0.8670 |              0.5663 |        0.3207 |
| RandomForest       |      0.7586 |   0.6471 | 0.6984 |    0.9622 |              0.7719 |       10.2630 |
| XGBoost            |      0.8364 |   0.6765 | 0.7480 |    0.9624 |              0.7961 |        1.1232 |
| LightGBM           |      0.7692 |   0.7353 | 0.7519 |    0.9611 |              0.8141 |        0.9732 |
| DummyPrior         |      0.0000 |   0.0000 | 0.0000 |    0.5000 |              0.0340 |        0.0000 |

### Training CV tuning comparison

| model              |   baseline_cv_average_precision |   cv_average_precision |   cv_tuning_delta |
|:-------------------|--------------------------------:|-----------------------:|------------------:|
| LogisticRegression |                          0.4510 |                 0.4512 |            0.0002 |
| DecisionTree       |                          0.3615 |                 0.5618 |            0.2003 |
| RandomForest       |                          0.7049 |                 0.7423 |            0.0374 |
| XGBoost            |                          0.7863 |                 0.7841 |           -0.0022 |
| LightGBM           |                          0.7733 |                 0.7693 |           -0.0040 |

## Sequence experiment and limitations

LSTM consumes the previous 20 rows to predict failure at the next row, excluding that row's measurements. Contiguous 60/20/20 partitions are created before windowing, so partitions share no input rows. Preprocessing uses only the training partition; validation average precision controls early stopping. A random forest consumes the identical flattened histories and target rows. AI4I has synthetic row order but no timestamps or per-machine trajectories; this is an exploratory next-row experiment, not validated asset forecasting or remaining-useful-life prediction. Its results must not be directly ranked against the current-row classifiers, which solve an easier, different task.

| model                |   precision |   recall |     f1 |   roc_auc |   average_precision |   fit_seconds |
|:---------------------|------------:|---------:|-------:|----------:|--------------------:|--------------:|
| LSTM_next_row        |      0.0625 |   0.0256 | 0.0364 |    0.8088 |              0.0910 |        1.1956 |
| RandomForest_history |      0.1391 |   0.4103 | 0.2078 |    0.7834 |              0.1363 |        0.7235 |
| Sequence_prior       |      0.0000 |   0.0000 | 0.0000 |    0.5000 |              0.0197 |        0.0000 |

## Practical trade-offs

Tree models can capture nonlinear relationships among current sensors, while logistic regression supplies an interpretable linear baseline. LSTM adds training and history requirements; temporal modeling only helps when informative histories are available. Evaluate the sequence model against its matched history baseline and the prevalence-level prior. Average precision is especially useful with rare failures; ROC-AUC alone can hide poor precision. These results are from one fixed split and lack confidence intervals. Real deployment requires timestamped asset histories, prospective validation, cost-based thresholds and monitoring.

## Reproducibility

All metrics, predictions, CV candidates, split IDs, fitted preprocessors and models are saved. Re-run with the commands in README.md. Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI 10.24432/C5HS5C, licensed CC BY 4.0. Sensor correlation plots describe the whole dataset; fitted feature importance is post-evaluation analysis and does not feed model selection.

![failure_patterns.png](figures/failure_patterns.png)

![sensor_distributions.png](figures/sensor_distributions.png)

![correlations.png](figures/correlations.png)

![model_curves.png](figures/model_curves.png)

![feature_importance.png](figures/feature_importance.png)

![lstm_training.png](figures/lstm_training.png)

![tabular_LightGBM_confusion.png](figures/tabular_LightGBM_confusion.png)

![sequence_LSTM_next_row_confusion.png](figures/sequence_LSTM_next_row_confusion.png)

[Dataset source](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
