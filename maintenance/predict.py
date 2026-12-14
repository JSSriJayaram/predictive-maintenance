"""Batch current-row inference using the saved validation-selected classifier."""
import argparse
import joblib
import numpy as np
import pandas as pd
from .data import ROOT, FEATURES, NUMERIC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='CSV with the six sensor/product feature columns')
    parser.add_argument('--output', default='reports/predictions.csv')
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        parser.error(f'Missing columns: {sorted(missing)}')
    frame['Type'] = frame['Type'].str.strip().str.upper()
    if not frame['Type'].isin(['L', 'M', 'H']).all():
        parser.error('Type must be L, M, or H')
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    if np.isinf(frame[NUMERIC].to_numpy()).any() or (frame[NUMERIC] < 0).any().any():
        parser.error('Sensor values must be finite, non-negative, or missing for imputation')
    bundle = joblib.load(ROOT / 'artifacts/best_model.joblib')
    frame['failure_score'] = bundle['pipeline'].predict_proba(frame[FEATURES])[:,1]
    frame['predicted_failure'] = (frame.failure_score >= bundle['threshold']).astype(int)
    frame.to_csv(args.output, index=False)
    print(f'Saved {len(frame)} predictions to {args.output}')


if __name__ == '__main__':
    main()
