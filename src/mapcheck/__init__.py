"""mapcheck：空间预测的诚实评估。

- 空间分块交叉验证（可选缓冲带）
- AUC / Brier / 校准曲线 / ECE
- 提升度（lift）与 top-k 捕获率
- 阈值选择（F1 / Youden）
- 一次审计：随机 CV vs 空间 CV 的膨胀
"""
from .cv import block_ids, buffer_train, group_folds, oof_predict, random_folds, spatial_folds, to_km
from .decide import choose_threshold
from .metrics import auc, brier, calibration, expected_calibration_error, lift
from .models import KNN, LogisticRegression
from .report import audit

__all__ = [
    "to_km", "block_ids", "group_folds", "spatial_folds", "random_folds",
    "buffer_train", "oof_predict",
    "auc", "brier", "calibration", "expected_calibration_error", "lift",
    "choose_threshold",
    "LogisticRegression", "KNN",
    "audit",
]
__version__ = "0.1.0"
