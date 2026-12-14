"""Exploratory next-row prediction; row order is not a verified asset timeline."""
import copy
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
from .data import ROOT, FEATURES, TARGET
from .common import preprocessor, threshold_for_f1, evaluate, SEED


class FailureLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1]).squeeze(-1)


def windows(x, y, length):
    """Use rows [i-length, i) to predict y[i], excluding target-row sensors."""
    if len(x) <= length:
        raise ValueError('Partition must contain more rows than the sequence length')
    return (np.stack([x[i-length:i] for i in range(length, len(x))]).astype(np.float32),
            np.asarray(y[length:], dtype=np.float32))


def train_sequence(frame, epochs=30, length=20):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    frame = frame.sort_values('UDI').reset_index(drop=True)
    end_train, end_val = int(len(frame)*.6), int(len(frame)*.8)
    parts = [frame.iloc[:end_train], frame.iloc[end_train:end_val], frame.iloc[end_val:]]
    transform = preprocessor().fit(parts[0][FEATURES])
    arrays = [windows(transform.transform(part[FEATURES]), part[TARGET].to_numpy(), length) for part in parts]
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = arrays
    for name, part in zip(['train', 'validation', 'test'], parts):
        part[['UDI']].assign(split=name, used_as_target=np.arange(len(part)) >= length).to_csv(ROOT / f'artifacts/sequence_{name}_split.csv', index=False)
    model = FailureLSTM(x_train.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y_train == 0).sum() / max(y_train.sum(), 1))))
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    best_ap, stale, history, best_state = -1., 0, [], None
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total = 0.
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val_p = torch.sigmoid(model(torch.from_numpy(x_val))).numpy()
        ap = average_precision_score(y_val, val_p)
        history.append({'epoch': epoch+1, 'training_loss': total/len(y_train), 'validation_average_precision': ap})
        print(f'LSTM epoch {epoch+1}: loss={total/len(y_train):.4f}, validation AP={ap:.4f}', flush=True)
        if ap > best_ap + 1e-5:
            best_ap, stale, best_state = ap, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= 7:
            break
    seconds = time.perf_counter()-start
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_p = torch.sigmoid(model(torch.from_numpy(x_val))).numpy()
        test_p = torch.sigmoid(model(torch.from_numpy(x_test))).numpy()
    threshold = threshold_for_f1(y_val, val_p)
    results = [evaluate('LSTM_next_row', y_test, test_p, threshold, seconds, 'sequence')]
    torch.save({'state_dict': best_state, 'input_size': x_train.shape[-1], 'hidden_size': 32, 'sequence_length': length, 'threshold': threshold, 'task': 'exploratory_next_row'}, ROOT / 'artifacts/lstm.pt')
    joblib.dump(transform, ROOT / 'artifacts/sequence_preprocessor.joblib')
    # Same flattened history, target rows, and chronological split as LSTM.
    baseline = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced', random_state=SEED, n_jobs=2)
    start = time.perf_counter()
    baseline.fit(x_train.reshape(len(x_train), -1), y_train)
    baseline_seconds = time.perf_counter()-start
    baseline_val = baseline.predict_proba(x_val.reshape(len(x_val), -1))[:, 1]
    baseline_test = baseline.predict_proba(x_test.reshape(len(x_test), -1))[:, 1]
    baseline_threshold = threshold_for_f1(y_val, baseline_val)
    results.append(evaluate('RandomForest_history', y_test, baseline_test, baseline_threshold, baseline_seconds, 'sequence'))
    prior = np.full(len(y_test), y_train.mean())
    results.append(evaluate('Sequence_prior', y_test, prior, .5, prefix='sequence'))
    joblib.dump({'model': baseline, 'threshold': baseline_threshold, 'sequence_length': length}, ROOT / 'artifacts/sequence_baseline.joblib')
    pd.DataFrame(results).to_csv(ROOT / 'reports/sequence_metrics.csv', index=False)
    pd.DataFrame(history).to_csv(ROOT / 'reports/lstm_history.csv', index=False)
    pd.DataFrame({'UDI': parts[2]['UDI'].iloc[length:].to_numpy(), 'actual': y_test, 'lstm_probability': test_p, 'rf_probability': baseline_test}).to_csv(ROOT / 'reports/sequence_test_predictions.csv', index=False)
    fig, ax = plt.subplots(figsize=(7,4))
    ax.plot([r['epoch'] for r in history], [r['validation_average_precision'] for r in history], marker='o')
    ax.set(xlabel='Epoch', ylabel='Validation average precision', title='LSTM early stopping (chronological validation)')
    fig.tight_layout(); fig.savefig(ROOT / 'reports/figures/lstm_training.png', dpi=150); plt.close(fig)
    return results
