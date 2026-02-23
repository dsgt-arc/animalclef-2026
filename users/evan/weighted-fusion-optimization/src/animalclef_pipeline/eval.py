from __future__ import annotations

import numpy as np


def pairwise_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    n = len(y_true)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_true = y_true[i] == y_true[j]
            same_pred = y_pred[i] == y_pred[j]
            if same_true and same_pred:
                tp += 1
            elif (not same_true) and same_pred:
                fp += 1
            elif same_true and (not same_pred):
                fn += 1
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return float(precision), float(recall), float(f1)


def bcubed_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    n = len(y_true)
    p_vals = []
    r_vals = []
    for i in range(n):
        same_pred = y_pred == y_pred[i]
        same_true = y_true == y_true[i]
        intersection = np.sum(same_pred & same_true)
        p_vals.append(intersection / max(1, np.sum(same_pred)))
        r_vals.append(intersection / max(1, np.sum(same_true)))
    p = float(np.mean(p_vals))
    r = float(np.mean(r_vals))
    f1 = 2 * p * r / max(1e-12, p + r)
    return p, r, f1
