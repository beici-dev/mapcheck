"""演示：空间自相关 + 位置特征时，随机 CV 会把 AUC 抬高多少。

运行：
    PYTHONPATH=src python3 examples/inflation_demo.py

标签在空间上聚集成小斑块，特征故意只含坐标——这是最常见的泄漏来源。
随机折能在训练集里找到测试点的邻居；分块折不能。
"""
from __future__ import annotations

import numpy as np

from mapcheck import KNN, audit

rng = np.random.default_rng(1)
n = 500
lat = rng.uniform(30.0, 34.0, n)
lon = rng.uniform(100.0, 104.0, n)

# 25 个小斑块（σ ≈ 8 km），标签由斑块强度加少量噪声决定。
centers = rng.uniform([30, 100], [34, 104], size=(25, 2))
d2 = (lat[:, None] - centers[None, :, 0]) ** 2 + (lon[:, None] - centers[None, :, 1]) ** 2
intensity = np.exp(-d2 / (2 * 0.08**2)).max(axis=1)
y = (intensity + 0.02 * rng.normal(size=n) > 0.12).astype(int)

# 特征只有位置：模型学到的是“哪里”，不是“为什么”。
X = np.column_stack([lat, lon])

print("位置特征 + 空间聚集标签：随机 CV vs 分块 CV")
print(f"  {'block_km':>8}  {'random':>6}  {'blocked':>7}  {'inflation':>9}")
for block_km in (25, 50, 100):
    r = audit(lambda: KNN(), X, y, lat, lon, block_km=block_km)
    print(f"  {block_km:>8}  {r['random_auc']:6.3f}  {r['blocked_auc']:7.3f}  {r['inflation']:+9.3f}")
print(f"  样本 {n}，正例 {int(y.sum())}")
