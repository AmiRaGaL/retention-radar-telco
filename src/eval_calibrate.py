import numpy as np
from sklearn.metrics import precision_recall_curve, average_precision_score

def fbeta_threshold(y_true, y_score, beta=2.0):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    p, r, t = precision_recall_curve(y_true, y_score)
    f = (1 + beta**2) * (p * r) / (beta**2 * p + r + 1e-9)
    idx = np.nanargmax(f)
    # thresholds t has length len(p)-1; clip idx just in case
    idx = min(idx, len(t) - 1)
    return float(t[idx]), float(p[idx]), float(r[idx]), float(f[idx]), float(average_precision_score(y_true, y_score))

def recall_at_top_k(y_true, y_score, k=0.10):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = y_true.shape[0]
    if n == 0:
        return 0.0, float("nan")
    k_n = max(1, int(np.floor(k * n)))
    order = np.argsort(-y_score)  # descending by score
    top_idx = order[:k_n]
    pos_total = y_true.sum()
    recall = float(y_true[top_idx].sum() / pos_total) if pos_total > 0 else 0.0
    cutoff = float(y_score[order][k_n - 1])
    return recall, cutoff
