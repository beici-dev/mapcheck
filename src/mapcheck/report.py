"""一次审计：随机 CV 与空间 CV 的差距，连同解释它的数字。"""
from __future__ import annotations

import numpy as np

from .cv import oof_predict, random_folds, spatial_folds
from .metrics import auc


def audit(make_model, X, y, lat, lon, block_km: float,
          n_splits: int = 5, seed: int = 0) -> dict:
    """返回随机/空间 AUC、膨胀与计分分母。

    失败或无法训练的折留 NaN，不删除，`n_scored` 与 `n_total` 一起报告。
    """
    y = np.asarray(y)
    oof_r = oof_predict(make_model, X, y, random_folds(y, n_splits, seed))
    oof_s = oof_predict(make_model, X, y, spatial_folds(lat, lon, block_km, n_splits, seed))

    def _auc(o):
        m = ~np.isnan(o)
        return auc(y[m], o[m]) if m.any() else float("nan")

    a_r, a_s = _auc(oof_r), _auc(oof_s)
    return {
        "random_auc": a_r,
        "blocked_auc": a_s,
        "inflation": a_r - a_s,
        "block_km": float(block_km),
        "n_scored": int((~np.isnan(oof_s)).sum()),
        "n_scored_random": int((~np.isnan(oof_r)).sum()),
        "n_total": int(len(y)),
        "positives": int(y.sum()),
    }
