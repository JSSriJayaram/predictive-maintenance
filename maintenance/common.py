"""Shared preprocessing and evaluation; no boosted-tree or PyTorch imports."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, precision_recall_curve, ConfusionMatrixDisplay)
from .data import ROOT, NUMERIC

SEED = 42


def preprocessor():
    return ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUMERIC),
        ('type', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Type'])])


def threshold_for_f1(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(scores)])


def evaluate(name, y, probability, threshold, seconds=0, prefix='tabular'):
    predicted = (probability >= threshold).astype(int)
    result = dict(model=name, precision=precision_score(y, predicted, zero_division=0),
                  recall=recall_score(y, predicted, zero_division=0), f1=f1_score(y, predicted, zero_division=0),
                  roc_auc=roc_auc_score(y, probability), average_precision=average_precision_score(y, probability),
                  threshold=threshold, fit_seconds=seconds, test_rows=len(y), test_failures=int(np.sum(y)))
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(y, predicted, labels=[0, 1], display_labels=['Healthy', 'Failure'], ax=ax, colorbar=False)
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(ROOT / f'reports/figures/{prefix}_{name}_confusion.png', dpi=130)
    plt.close(fig)
    return result


