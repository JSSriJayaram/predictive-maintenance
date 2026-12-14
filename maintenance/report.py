"""EDA and portable HTML/Markdown reporting."""
import html
import json
import platform
from datetime import datetime, timezone
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .data import ROOT, NUMERIC, TARGET, FAILURES


def eda(frame):
    sns.set_theme(style='whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    frame[TARGET].value_counts().sort_index().plot.bar(ax=axes[0], color=['#24868e', '#e07451'])
    axes[0].set(title='Class imbalance', xlabel='Machine failure', ylabel='Records')
    frame.groupby('Type')[TARGET].mean().mul(100).plot.bar(ax=axes[1], color='#24868e')
    axes[1].set(title='Failure rate by product type', ylabel='Failure (%)')
    frame[FAILURES].sum().plot.bar(ax=axes[2], color='#e07451')
    axes[2].set(title='Failure modes (may overlap)', ylabel='Records')
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/failure_patterns.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(frame[[*NUMERIC, TARGET]].corr(), annot=True, fmt='.2f', cmap='vlag', center=0, ax=ax)
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/correlations.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, column in zip(axes.flat, NUMERIC):
        sns.boxplot(data=frame, x=TARGET, y=column, ax=ax, showfliers=False)
    axes.flat[-1].axis('off')
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/sensor_distributions.png', dpi=150); plt.close(fig)
    frame.describe(include='all').to_csv(ROOT / 'reports/descriptive_statistics.csv')


def generate(audit, tabular, selected, searches, sequence, config):
    metrics = ['model', 'precision', 'recall', 'f1', 'roc_auc', 'average_precision', 'fit_seconds']
    tab = pd.DataFrame(tabular)[metrics]
    seq = pd.DataFrame(sequence)[metrics]
    tuning = pd.DataFrame(tabular).dropna(subset=['cv_average_precision'])[['model', 'baseline_cv_average_precision', 'cv_average_precision', 'cv_tuning_delta']]
    chosen = next(r for r in tabular if r['model'] == selected)
    source = 'https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset'
    sections = [
        ('Dataset and audit', f"Downloaded {audit['raw_rows']:,} AI4I records; {audit['failures']} failures ({audit['failure_rate']:.2%}). Removed {audit['duplicate_rows_removed']} exact duplicates. Missing cells: {sum(audit['missing_values'].values())}. Failure-mode union disagrees with the aggregate label on {audit['failure_mode_union_disagreements']} rows; the original target is preserved. SQLite supplies the model training table and analytical queries."),
        ('Experiment design', 'Current-row classification uses a seeded stratified 60/20/20 train/validation/test split. Five-fold randomized search maximizes average precision on training data. Imputation, scaling, encoding and class weighting are fitted inside each fold. Thresholds maximize validation F1; model choice uses validation average precision. The held-out test is used for final reporting only. IDs and all five failure-mode targets are excluded. The random split measures synthetic in-distribution classification, not future deployment performance.'),
        ('Selected classifier', f"{selected} was selected using validation average precision. Its held-out precision is {chosen['precision']:.3f}, recall {chosen['recall']:.3f}, F1 {chosen['f1']:.3f}, ROC-AUC {chosen['roc_auc']:.3f}, and average precision {chosen['average_precision']:.3f}. Test confusion counts: TN={chosen['tn']}, FP={chosen['fp']}, FN={chosen['fn']}, TP={chosen['tp']}. The threshold {chosen['threshold']:.4f} optimizes validation F1, not a maintenance cost function. Scores from weighted training are not calibrated risk estimates."),
        ('Sequence experiment and limitations', f"LSTM consumes the previous {config['sequence_length']} rows to predict failure at the next row, excluding that row's measurements. Contiguous 60/20/20 partitions are created before windowing, so partitions share no input rows. Preprocessing uses only the training partition; validation average precision controls early stopping. A random forest consumes the identical flattened histories and target rows. AI4I has synthetic row order but no timestamps or per-machine trajectories; this is an exploratory next-row experiment, not validated asset forecasting or remaining-useful-life prediction. Its results must not be directly ranked against the current-row classifiers, which solve an easier, different task."),
        ('Practical trade-offs', 'Tree models can capture nonlinear relationships among current sensors, while logistic regression supplies an interpretable linear baseline. LSTM adds training and history requirements; temporal modeling only helps when informative histories are available. Evaluate the sequence model against its matched history baseline and the prevalence-level prior. Average precision is especially useful with rare failures; ROC-AUC alone can hide poor precision. These results are from one fixed split and lack confidence intervals. Real deployment requires timestamped asset histories, prospective validation, cost-based thresholds and monitoring.'),
        ('Reproducibility', 'All metrics, predictions, CV candidates, split IDs, fitted preprocessors and models are saved. Re-run with the commands in README.md. Dataset: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI 10.24432/C5HS5C, licensed CC BY 4.0. Sensor correlation plots describe the whole dataset; fitted feature importance is post-evaluation analysis and does not feed model selection.')]
    md = '# Predictive maintenance — executed results\n\n'
    body = '<h1>Predictive maintenance</h1><p class="subtitle">Executed results · AI4I 2020 · ML + exploratory sequence learning</p>'
    for title, content in sections:
        md += f'## {title}\n\n{content}\n\n'
        body += f'<h2>{html.escape(title)}</h2><p>{html.escape(content)}</p>'
        if title == 'Selected classifier':
            md += tab.to_markdown(index=False, floatfmt='.4f') + '\n\n'
            body += tab.to_html(index=False, float_format=lambda x: f'{x:.4f}')
            md += '### Training CV tuning comparison\n\n' + tuning.to_markdown(index=False, floatfmt='.4f') + '\n\n'
            body += '<h3>Training CV tuning comparison</h3>' + tuning.to_html(index=False, float_format=lambda x: f'{x:.4f}')
            body += '<p>CV deltas compare default and tuned weighted models on the same training folds. Search selection makes the tuned CV score optimistic; held-out metrics remain the final assessment. Tuning is not guaranteed to improve every model.</p>'
        if title == 'Sequence experiment and limitations':
            md += seq.to_markdown(index=False, floatfmt='.4f') + '\n\n'
            body += seq.to_html(index=False, float_format=lambda x: f'{x:.4f}')
    importance = pd.read_csv(ROOT / 'reports/feature_importance.csv').sort_values('importance')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance.feature, importance.importance, xerr=importance['std'], color='#24868e')
    ax.set(xlabel='Decrease in test average precision', title=f'{selected}: permutation importance')
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/feature_importance.png', dpi=150); plt.close(fig)
    for filename in ['failure_patterns.png', 'sensor_distributions.png', 'correlations.png', 'model_curves.png', 'feature_importance.png', 'lstm_training.png', f'tabular_{selected}_confusion.png', 'sequence_LSTM_next_row_confusion.png']:
        md += f'![{filename}](figures/{filename})\n\n'
        body += f'<figure><img src="figures/{filename}" alt="{filename}"></figure>'
    md += f'[Dataset source]({source})\n'
    body += f'<p><a href="{source}">UCI dataset source and attribution</a></p>'
    (ROOT / 'reports/report.md').write_text(md)
    (ROOT / 'reports/report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Predictive Maintenance Report</title><style>body{max-width:1150px;margin:40px auto;padding:0 24px;font:16px/1.65 system-ui;color:#233342;background:#f8fafb}h1{font-size:42px}h2{margin-top:36px}p{max-width:1000px}.subtitle{color:#527080}table{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto}td,th{padding:10px;border-bottom:1px solid #cbd5dc;text-align:right}img{max-width:100%;background:white}figure{margin:30px 0}</style>'+body+'</html>')
    packages = ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'lightgbm', 'torch']
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), config=config, random_seed=42,
                    versions={p: importlib.metadata.version(p) for p in packages}, selected_model=selected,
                    best_parameters=searches, data_sha256=audit['sha256'])
    (ROOT / 'artifacts/run_manifest.json').write_text(json.dumps(manifest, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
