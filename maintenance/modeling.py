"""Leakage-safe preprocessing, weighted classification, and evaluation."""
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, precision_recall_curve,
                             RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance
from .data import ROOT, FEATURES, NUMERIC, TARGET

SEED = 42


from .common import preprocessor, threshold_for_f1, evaluate


def train_tabular(frame, iterations=8):
    train_val, test = train_test_split(frame, test_size=.2, stratify=frame[TARGET], random_state=SEED)
    train, validation = train_test_split(train_val, test_size=.25, stratify=train_val[TARGET], random_state=SEED)
    pd.concat([part[['UDI']].assign(split=name) for name, part in [('train', train), ('validation', validation), ('test', test)]]).to_csv(ROOT / 'artifacts/tabular_split.csv', index=False)
    x, y = train[FEATURES], train[TARGET]
    # Fold-specific balanced weighting for sklearn/LightGBM; XGBoost receives
    # per-row weights computed inside each fit via its wrapper below.
    specs = {
        'LogisticRegression': (LogisticRegression(class_weight='balanced', max_iter=2000, random_state=SEED), {'C': [.01, .1, 1, 10, 100]}),
        'DecisionTree': (DecisionTreeClassifier(class_weight='balanced', random_state=SEED), {'max_depth': [3, 5, 8, 12, None], 'min_samples_leaf': [2, 5, 10, 20]}),
        'RandomForest': (RandomForestClassifier(class_weight='balanced', random_state=SEED, n_jobs=1), {'n_estimators': [150, 250], 'max_depth': [6, 10, None], 'min_samples_leaf': [1, 3, 6], 'max_features': ['sqrt', .8]}),
        'XGBoost': (BalancedXGB(n_jobs=1, random_state=SEED, eval_metric='logloss', tree_method='hist'), {'n_estimators': [100, 200, 300], 'max_depth': [2, 3, 5], 'learning_rate': [.03, .08, .15], 'subsample': [.8, 1.0]}),
        'LightGBM': (LGBMClassifier(class_weight='balanced', random_state=SEED, n_jobs=1, verbosity=-1), {'n_estimators': [100, 200, 300], 'num_leaves': [7, 15, 31], 'learning_rate': [.03, .08, .15], 'min_child_samples': [10, 20, 40]})}
    results, selection, curves, searches = [], [], {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, (model, params) in specs.items():
        print(f'Tuning {name}: {iterations} candidates, 5 folds', flush=True)
        pipeline = Pipeline([('preprocess', preprocessor()), ('model', model)])
        search = RandomizedSearchCV(pipeline, {f'model__{k}': v for k,v in params.items()},
                                    n_iter=min(iterations, int(np.prod([len(v) for v in params.values()]))),
                                    scoring='average_precision', cv=cv, n_jobs=2, random_state=SEED, error_score='raise')
        start = time.perf_counter()
        baseline_cv = float(cross_val_score(pipeline, x, y, cv=cv, scoring='average_precision', n_jobs=2, error_score='raise').mean())
        search.fit(x, y)
        seconds = time.perf_counter()-start
        best = search.best_estimator_
        val_p = best.predict_proba(validation[FEATURES])[:, 1]
        threshold = threshold_for_f1(validation[TARGET], val_p)
        selection.append({'model': name, 'validation_average_precision': average_precision_score(validation[TARGET], val_p)})
        test_p = best.predict_proba(test[FEATURES])[:, 1]
        row = evaluate(name, test[TARGET], test_p, threshold, seconds)
        row['cv_average_precision'] = search.best_score_
        row['baseline_cv_average_precision'] = baseline_cv
        row['cv_tuning_delta'] = search.best_score_ - baseline_cv
        results.append(row)
        curves[name] = test_p
        searches[name] = search.best_params_
        pd.DataFrame(search.cv_results_).to_csv(ROOT / f'reports/cv_{name}.csv', index=False)
        joblib.dump({'pipeline': best, 'threshold': threshold, 'features': FEATURES}, ROOT / f'artifacts/{name}.joblib')
    selected = max(selection, key=lambda row: row['validation_average_precision'])['model']
    selected_bundle = joblib.load(ROOT / f'artifacts/{selected}.joblib')
    joblib.dump(selected_bundle, ROOT / 'artifacts/best_model.joblib')
    importance = permutation_importance(selected_bundle['pipeline'], test[FEATURES], test[TARGET], scoring='average_precision', n_repeats=5, random_state=SEED, n_jobs=2)
    pd.DataFrame({'feature': FEATURES, 'importance': importance.importances_mean, 'std': importance.importances_std}).sort_values('importance', ascending=False).to_csv(ROOT / 'reports/feature_importance.csv', index=False)
    dummy = DummyClassifier(strategy='prior').fit(x, y)
    results.append(evaluate('DummyPrior', test[TARGET], dummy.predict_proba(test[FEATURES])[:,1], .5))
    pd.DataFrame(results).to_csv(ROOT / 'reports/tabular_metrics.csv', index=False)
    pd.DataFrame(selection).to_csv(ROOT / 'reports/model_selection.csv', index=False)
    predictions = test[['UDI', TARGET]].copy()
    for name, p in curves.items():
        predictions[name] = p
    predictions.to_csv(ROOT / 'reports/tabular_test_predictions.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in curves.items():
        RocCurveDisplay.from_predictions(test[TARGET], p, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(test[TARGET], p, name=name, ax=axes[1])
    axes[1].axhline(test[TARGET].mean(), linestyle='--', color='gray', label='Prevalence')
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/model_curves.png', dpi=150); plt.close(fig)
    return results, selected, searches


class BalancedXGB(XGBClassifier):
    """Compute the positive weight within each CV training fold."""
    def fit(self, X, y, **kwargs):
        labels = np.asarray(y)
        self.set_params(scale_pos_weight=float((labels == 0).sum() / max((labels == 1).sum(), 1)))
        return super().fit(X, y, **kwargs)
