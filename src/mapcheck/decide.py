"""阈值选择。"""
from __future__ import annotations

import numpy as np

CRITERIA = ("f1", "youden")


def choose_threshold(y, proba, criterion: str = "f1") -> tuple[float, float]:
    """在观测到的分数上穷举阈值，返回 (threshold, score)。"""
    if criterion not in CRITERIA:
        raise ValueError(f"未知准则：{criterion}（可选：{', '.join(CRITERIA)}）")
    y = np.asarray(y)
    p = np.asarray(proba, float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("y 与 proba 必须等长且非空")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("y 必须为 0/1 二值标签")
    if not np.all(np.isfinite(p)):
        raise ValueError("proba 含 NaN 或无穷值")
    y = y.astype(int)
    best_t, best_s = float("nan"), -np.inf
    for t in np.unique(p):
        pred = p >= t
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        tn = int(((~pred) & (y == 0)).sum())
        if criterion == "f1":
            s = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        else:  # youden
            tpr = tp / (tp + fn) if (tp + fn) else 0.0
            fpr = fp / (fp + tn) if (fp + tn) else 0.0
            s = tpr - fpr
        if s > best_s:
            best_t, best_s = float(t), float(s)
    return best_t, best_s
