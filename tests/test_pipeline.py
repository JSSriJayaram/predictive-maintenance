import sqlite3
import torch  # Initialize the OpenMP runtime before boosted-tree libraries.
import numpy as np
import pandas as pd
import pytest
from maintenance.data import ROOT, FEATURES, NUMERIC, TARGET, FAILURES, clean
from maintenance.common import preprocessor, threshold_for_f1
from maintenance.sequence import windows


def test_next_row_windows_exclude_target_measurements():
    x = np.arange(12).reshape(6, 2)
    y = np.arange(6)
    sequences, labels = windows(x, y, 3)
    np.testing.assert_array_equal(sequences[0], x[:3])
    np.testing.assert_array_equal(labels, [3, 4, 5])
    assert sequences[-1, -1, 0] == x[4, 0]
    with pytest.raises(ValueError):
        windows(x, y, 6)


def test_no_target_leakage_in_features_or_sql():
    assert not set(FEATURES) & {TARGET, 'UDI', 'Product ID', *FAILURES}
    frame = pd.DataFrame({col: [1] for col in ['UDI', TARGET, *NUMERIC, *FAILURES]})
    frame['Type'] = 'L'
    with sqlite3.connect(':memory:') as connection:
        frame.to_sql('readings', connection, index=False)
        result = pd.read_sql_query((ROOT / 'sql/training.sql').read_text(), connection)
    assert set(result.columns) == set(['UDI', TARGET, *FEATURES])


def test_preprocessing_does_not_fit_on_validation():
    train = pd.DataFrame({col: [1., 3.] for col in NUMERIC})
    train['Type'] = ['L', 'M']
    transform = preprocessor().fit(train)
    validation = pd.DataFrame({col: [1000.] for col in NUMERIC})
    validation['Type'] = 'H'
    output = transform.transform(validation)
    assert output[0, 0] == 998.
    assert transform.named_transformers_['numeric'].named_steps['scale'].mean_[0] == 2.


def test_threshold_is_data_driven():
    assert threshold_for_f1([0, 0, 1, 1], [.01, .02, .1, .2]) == .1


def test_data_validation_detects_invalid_labels():
    frame = pd.DataFrame({col: [1, 2] for col in ['UDI', *NUMERIC]})
    frame['Product ID'] = ['L1', 'L2']
    frame['Type'] = ['L', 'L']
    for col in [TARGET, *FAILURES]:
        frame[col] = [0, 1]
    clean_frame, audit = clean(pd.concat([frame, frame.iloc[:1]], ignore_index=True))
    assert len(clean_frame) == 2 and audit['duplicate_rows_removed'] == 1
    frame.loc[0, TARGET] = 2
    with pytest.raises(ValueError, match='binary'):
        clean(frame)


def test_executed_split_isolation():
    path = ROOT / 'artifacts/tabular_split.csv'
    if not path.exists():
        pytest.skip('Run the pipeline first for artifact integration checks')
    split = pd.read_csv(path)
    assert len(split) == 10000 and split.UDI.nunique() == 10000
    parts = [pd.read_csv(ROOT / f'artifacts/sequence_{name}_split.csv') for name in ['train', 'validation', 'test']]
    assert parts[0].UDI.max() < parts[1].UDI.min() < parts[2].UDI.min()
    assert parts[1].UDI.max() < parts[2].UDI.min()
    assert sum(len(p) for p in parts) == 10000


def test_saved_classifier_reproduces_reported_predictions():
    import subprocess
    import sys
    if not (ROOT / 'artifacts/run_manifest.json').exists():
        pytest.skip('Requires an executed training run')
    # Keep the boosted-tree runtime separate from the PyTorch test process.
    script = """
import json, joblib, numpy as np, pandas as pd
from maintenance.data import ROOT, FEATURES
selected = json.loads((ROOT / 'artifacts/run_manifest.json').read_text())['selected_model']
reported = pd.read_csv(ROOT / 'reports/tabular_test_predictions.csv')
frame = pd.read_csv(ROOT / 'data/processed/training.csv').set_index('UDI').loc[reported.UDI]
bundle = joblib.load(ROOT / 'artifacts/best_model.joblib')
probability = bundle['pipeline'].predict_proba(frame[FEATURES])[:, 1]
np.testing.assert_allclose(probability, reported[selected], rtol=1e-7, atol=1e-9)
"""
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True, capture_output=True)


def test_saved_lstm_reproduces_reported_predictions():
    import joblib
    import torch
    from maintenance.sequence import FailureLSTM
    if not (ROOT / 'artifacts/lstm.pt').exists():
        pytest.skip('Requires an executed sequence run')
    checkpoint = torch.load(ROOT / 'artifacts/lstm.pt', map_location='cpu', weights_only=True)
    model = FailureLSTM(checkpoint['input_size'], checkpoint['hidden_size'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    frame = pd.read_csv(ROOT / 'data/processed/training.csv').iloc[8000:]
    transform = joblib.load(ROOT / 'artifacts/sequence_preprocessor.joblib')
    x, y = windows(transform.transform(frame[FEATURES]), frame[TARGET].to_numpy(), checkpoint['sequence_length'])
    with torch.no_grad():
        actual = torch.sigmoid(model(torch.from_numpy(x))).numpy()
    expected = pd.read_csv(ROOT / 'reports/sequence_test_predictions.csv')
    np.testing.assert_array_equal(y, expected.actual)
    np.testing.assert_allclose(actual, expected.lstm_probability, rtol=1e-5, atol=1e-7)
