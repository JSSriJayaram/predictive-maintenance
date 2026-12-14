"""Download, validate, clean, and query AI4I through SQLite."""
import hashlib
import io
import json
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip'
TARGET = 'Machine failure'
NUMERIC = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
FEATURES = ['Type', *NUMERIC]
FAILURES = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']


def download():
    path = ROOT / 'data/raw/ai4i2020.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(URL, headers={'User-Agent': 'PredictiveMaintenanceResearch/1.0'})
        with urllib.request.urlopen(request, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        path.write_bytes(archive.read('ai4i2020.csv'))
    return path


def clean(frame):
    frame = frame.copy()
    required = ['UDI', 'Product ID', *FEATURES, TARGET, *FAILURES]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    original = len(frame)
    frame = frame.drop_duplicates()
    if frame['UDI'].isna().any() or frame['UDI'].duplicated().any():
        raise ValueError('UDI must be unique and non-null')
    frame['Type'] = frame['Type'].str.strip().str.upper()
    if not frame['Type'].isin(['L', 'M', 'H']).all():
        raise ValueError('Unexpected product Type')
    for column in [*NUMERIC, TARGET, *FAILURES]:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    for column in [TARGET, *FAILURES]:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f'{column} must be a non-null binary label')
    if np.isinf(frame[NUMERIC].to_numpy()).any():
        raise ValueError('Infinite physical measurement')
    if (frame[NUMERIC] < 0).any().any():
        raise ValueError('Negative physical measurement')
    audit = {'raw_rows': original, 'clean_rows': len(frame), 'duplicate_rows_removed': original-len(frame),
             'missing_values': frame.isna().sum().to_dict(), 'failures': int(frame[TARGET].sum()),
             'failure_rate': float(frame[TARGET].mean()),
             'failure_mode_union_disagreements': int((frame[FAILURES].max(axis=1) != frame[TARGET]).sum())}
    return frame.sort_values('UDI').reset_index(drop=True), audit


def prepare():
    path = download()
    frame, audit = clean(pd.read_csv(path))
    audit.update(source=URL, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 license='CC BY 4.0', citation='AI4I 2020 Predictive Maintenance Dataset. UCI. https://doi.org/10.24432/C5HS5C')
    for folder in ['reports/figures', 'artifacts', 'data/processed']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    (ROOT / 'reports/data_audit.json').write_text(json.dumps(audit, indent=2))
    with sqlite3.connect(ROOT / 'data/maintenance.sqlite') as connection:
        frame.to_sql('readings', connection, if_exists='replace', index=False)
        query = (ROOT / 'sql/training.sql').read_text()
        training = pd.read_sql_query(query, connection)
        for name in ['failure_by_type', 'failure_modes']:
            result = pd.read_sql_query((ROOT / f'sql/{name}.sql').read_text(), connection)
            result.to_csv(ROOT / f'reports/{name}.csv', index=False)
    training.to_csv(ROOT / 'data/processed/training.csv', index=False)
    return frame, training, audit
