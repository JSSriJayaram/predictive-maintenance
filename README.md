# Predictive Maintenance with Machine Learning and Deep Learning

A complete, runnable Python project using the **AI4I 2020** dataset. It downloads the dataset, cleans and validates it, loads SQLite, trains and tunes five classifiers, runs a PyTorch LSTM sequence experiment, and generates reports, plots, predictions, and reusable model artifacts.

## Open the completed results

- `reports/report.html` — browser report with actual metrics and charts.
- `reports/report.md` — equivalent Markdown report.
- `reports/tabular_metrics.csv` — classifier comparison and confusion counts.
- `reports/sequence_metrics.csv` — LSTM and matched history baseline results.
- `artifacts/run_manifest.json` — versions, parameters, seed configuration, dataset hash, selected model.

## Results from the completed run

The validation-selected LightGBM model achieved **precision 0.769, recall 0.735, F1 0.752, ROC-AUC 0.961, and average precision 0.814** on 2,000 held-out rows (68 failures). It detected 50 failures, missed 18, and raised 15 false alarms.

On the separate next-row experiment, LSTM average precision was **0.091**, below the matched random forest history baseline (**0.136**). This is evidence against claiming a deep-learning advantage on this setup. Full training completed successfully, eight tests passed, and example CSV inference was verified.

## Run locally

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m maintenance.run --iterations 8 --epochs 30 --sequence-length 20
```

`requirements.txt` lists supported version ranges; `requirements-lock.txt` records the executed environment. Some binary package versions depend on your Python version and platform. On macOS, XGBoost and LightGBM require OpenMP (`brew install libomp`). SQLite ships with Python. The runner executes boosted-tree training and PyTorch training in separate processes to avoid conflicting OpenMP runtimes on macOS. The dataset CSV is included; if it is missing, the first run downloads it. Re-running replaces generated artifacts and reports.

## What is implemented

| Area | Implementation |
|---|---|
| Data acquisition | Automatic UCI ZIP download, local CSV, SHA-256 provenance |
| Cleaning | Schema/type checks, exact duplicate removal, label validation, missing-value audit |
| SQL | SQLite database, training SELECT, failure rates by type, failure-mode counts |
| Preprocessing | Training-only median imputation, numeric scaling, categorical one-hot encoding |
| Imbalance | Balanced class weights and per-fold XGBoost positive weights |
| Models | Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, dummy prior |
| Tuning | RandomizedSearchCV, five stratified folds, average precision selection |
| Evaluation | Precision, recall, F1, ROC-AUC, average precision, confusion matrices, ROC/PR curves |
| Interpretation | Correlations, sensor distributions, held-out permutation importance |
| Deep learning | PyTorch LSTM, weighted BCE loss, early stopping, chronological splits |
| Sequence comparison | Random forest on the same history windows, prevalence baseline |
| Reuse | Saved pipelines, checkpoints, split IDs, predictions, inference CLI |

## Methodology and honest interpretation

**Current-row classification:** seeded stratified 60% training, 20% validation, 20% test. CV uses only training data; preprocessing and class weights are fitted inside folds. Validation selects probability thresholds by F1 and the preferred model by average precision. Test results are reported after selection. Best pipelines remain fitted on the training partition so validation thresholds match the evaluated model; no hidden refit occurs. IDs, product serial numbers, and `TWF/HDF/PWF/OSF/RNF` are never predictors because the failure flags leak the target. Engineered features that explicitly reconstruct UCI's synthetic failure rules are not added.

**Sequence prediction:** sort by UDI; split contiguously 60/20/20 **before** building windows. The previous 20 records predict the next record's failure; target-row measurements are excluded. Each partition loses its first 20 target rows and shares no input rows with another partition. The LSTM and random forest history baseline use identical histories and targets. Early stopping and thresholds use validation only. Reported fit times include CV for tuned classifiers, early-stopped training for LSTM, and fit only for untuned baselines, so they represent experiment costs rather than equal-budget algorithm benchmarks.

**AI4I is synthetic and has no timestamps or verified per-machine histories.** UCI describes sequentially generated sensor variables, but row order is insufficient to establish real asset trajectories. The LSTM is an exploratory next-row experiment. Do not claim validated real-world time-series forecasting or remaining useful life. Do not directly rank LSTM against the current-row models: tasks and test splits differ. A random split can exploit correlations and overstate temporal generalization. Weighted classifier scores are not calibrated failure probabilities. Thresholds reflect validation F1, not business costs. The report retains observed dataset label inconsistencies instead of silently changing targets.

## Predict from a new CSV

Required columns: `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`. Type is L/M/H; units must match the column names. Optional extra columns are retained but not used by the model.

```bash
python -m maintenance.predict --input examples/readings.csv --output reports/example_predictions.csv
```

Output adds `failure_score` and `predicted_failure`, using the saved validation-selected classifier and threshold. The LSTM checkpoint includes architecture, history length, and threshold; its separately saved preprocessor is fitted only on chronological training records.

## Project files

```text
maintenance/       Data ingestion, ML, LSTM, reporting, inference
sql/               Inspectable SQLite queries
examples/          Example sensor input
tests/            Leakage, window alignment, cleaning, split tests
data/raw/         Downloaded original CSV
data/processed/   SQL-derived training table
data/maintenance.sqlite
artifacts/        Trained models, split IDs, execution manifest
reports/          HTML/Markdown report, CSV results, charts
```

## Dataset attribution

AI4I 2020 Predictive Maintenance Dataset (2020), UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5HS5C. Dataset license: **Creative Commons Attribution 4.0 (CC BY 4.0)**. Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset. The original dataset is preserved under `data/raw/`.
