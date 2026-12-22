# mapcheck

[![CI](https://github.com/beici-dev/mapcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/beici-dev/mapcheck/actions/workflows/ci.yml)

> 空间预测的诚实评估：先拿走地面，再看分数。

给远景图、化探异常图这类**空间自相关、正例稀少**的预测做评估与决策层：

| 功能 | 说明 |
| --- | --- |
| 空间分块 CV | `spatial_folds(lat, lon, block_km)`，同一区块只出现在一折 |
| 缓冲带 | `buffer_train(...)`：训练集去掉离测试点过近的样本 |
| 对照 | `random_folds(...)`：普通随机折 |
| AUC / Brier | 并列值正确处理 |
| 校准 | 分箱校准表与 ECE |
| 提升度 | top-k 捕获率、lift、precision |
| 阈值选择 | F1 / Youden 穷举 |
| 一次审计 | `audit(...)`：随机 vs 空间 AUC、膨胀、计分分母 |

## 用法

```python
from mapcheck import LogisticRegression, audit, lift, calibration

report = audit(lambda: LogisticRegression(), X, y, lat, lon, block_km=110)
print(report)
# {'random_auc': ..., 'blocked_auc': ..., 'inflation': ...,
#  'block_km': 110.0, 'n_scored': ..., 'n_scored_random': ...,
#  'n_total': ..., 'positives': ...}

print(lift(y, oof_proba, fractions=(0.1,)))
print(calibration(y, oof_proba, n_bins=10))
```

任何有 `fit(X, y)` 与 `predict_proba(X)`（两列）的对象都可以替换内置模型。

## 设计原则

1. 分母诚实：无法训练的折留空，`n_scored` 与 `n_total` 一起报告，不删除。
2. 并列值不假装有顺序：AUC 用平均秩。
3. 区块大小是参数，不是常数：`block_km` 必须显式给出。
4. 除 numpy 外零依赖。

## 示例：泄漏有多大

```bash
PYTHONPATH=src python3 examples/inflation_demo.py
```

合成数据、固定随机种子；标签空间聚集、特征只含坐标，打印随机 CV 与分块 CV 的 AUC、膨胀、计分分母与正例数。

## 与相邻项目的关系

- `blockCV`（R）提供空间折；本库补上校准、提升度、阈值选择与一次性的审计报告。
- `lodestone`（AGPL）做远景图的审计产品；本库是它下面的通用评估层。
- 不建模、不画图、不做地质解释。

## 测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 非目标

- 不是 GIS 工具；
- 不是模型库；
- 不替代领域判断：区块大小、缓冲距离需要地质理由。

## 许可

代码 MIT。数据与文字 CC-BY-4.0。
