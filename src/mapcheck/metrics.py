"""评估指标：AUC、Brier、校准、提升度。"""
from __future__ import annotations

import numpy as np


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    ranks[order] = np.arange(1, len(a) + 1)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    return ranks


def auc(y, score) -> float:
    """Rank-based AUC，正确处理并列值。"""
    y = np.asarray(y).astype(bool)
    s = np.asarray(score, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def brier(y, proba) -> float:
    y = np.asarray(y, float)
    p = np.asarray(proba, float)
    return float(np.mean((p - y) ** 2))


def calibration(y, proba, n_bins: int = 10) -> list[dict]:
    """分箱校准表；空箱不出现。"""
    y = np.asarray(y, float)
    p = np.asarray(proba, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        out.append({"bin": b, "n": int(m.sum()),
                    "mean_proba": float(p[m].mean()),
                    "observed": float(y[m].mean())})
    return out


def expected_calibration_error(y, proba, n_bins: int = 10) -> float:
    rows = calibration(y, proba, n_bins)
    n = len(np.asarray(y))
    return float(sum(r["n"] / n * abs(r["observed"] - r["mean_proba"]) for r in rows))


def lift(y, proba, fractions=(0.05, 0.1, 0.2)) -> dict[float, dict]:
    """按预测分数排序，前若干比例的捕获率与提升度。"""
    y = np.asarray(y, float)
    p = np.asarray(proba, float)
    base = y.mean()
    order = np.argsort(-p)
    out = {}
    for f in fractions:
        k = max(1, int(round(f * len(y))))
        top = y[order[:k]]
        out[f] = {
            "n": k,
            "capture": float(top.sum() / y.sum()) if y.sum() else float("nan"),
            "lift": float(top.mean() / base) if base else float("nan"),
            "precision": float(top.mean()),
        }
    return out
