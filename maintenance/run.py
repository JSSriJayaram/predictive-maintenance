"""Run ML and PyTorch in isolated processes to avoid native OpenMP conflicts."""
import argparse
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from .data import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description='Download data, query SQLite, train all models, and generate reports.')
    parser.add_argument('--iterations', type=int, default=8, help='Randomized search candidates per ML model')
    parser.add_argument('--epochs', type=int, default=30, help='Maximum LSTM epochs (early stopping enabled)')
    parser.add_argument('--sequence-length', type=int, default=20)
    parser.add_argument('--stage', choices=['all', 'tabular', 'sequence'], default='all', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.iterations, args.epochs, args.sequence_length) < 1 or args.sequence_length >= 2000:
        parser.error('Use positive counts and a sequence length below 2000')
    if args.stage == 'tabular':
        from .modeling import train_tabular
        _, training, _ = prepare()
        _, selected, searches = train_tabular(training, args.iterations)
        (ROOT / 'artifacts/tabular_selection.json').write_text(json.dumps({'selected': selected, 'searches': searches}, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
        return
    if args.stage == 'sequence':
        from .sequence import train_sequence
        _, training, _ = prepare()
        train_sequence(training, args.epochs, args.sequence_length)
        return
    from .report import eda, generate
    raw, _, audit = prepare()
    print(f"Loaded {len(raw)} rows through SQLite; failure rate={audit['failure_rate']:.2%}", flush=True)
    eda(raw)
    for stage in ['tabular', 'sequence']:
        subprocess.run([sys.executable, '-m', 'maintenance.run', '--stage', stage,
                        '--iterations', str(args.iterations), '--epochs', str(args.epochs),
                        '--sequence-length', str(args.sequence_length)], cwd=ROOT, check=True)
    selection = json.loads((ROOT / 'artifacts/tabular_selection.json').read_text())
    tabular = pd.read_csv(ROOT / 'reports/tabular_metrics.csv').to_dict('records')
    sequence = pd.read_csv(ROOT / 'reports/sequence_metrics.csv').to_dict('records')
    generate(audit, tabular, selection['selected'], selection['searches'], sequence, vars(args))
    print(f"Done. Selected classifier: {selection['selected']}. Open reports/report.html", flush=True)


if __name__ == '__main__':
    main()
