"""空间交叉验证与分组切分。"""
from __future__ import annotations

import numpy as np

KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON_EQ = 111.32


def to_km(lat, lon) -> np.ndarray:
    """经纬度（度）→ 等距近似平面坐标（km）。"""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    x = lon * KM_PER_DEG_LON_EQ * np.cos(np.radians(lat))
    y = lat * KM_PER_DEG_LAT
    return np.column_stack([x, y])


def block_ids(lat, lon, block_km: float) -> np.ndarray:
    """把点分进 block_km 大小的方块，返回字符串 id。"""
    if block_km <= 0:
        raise ValueError("block_km 必须为正")
    xy = to_km(lat, lon)
    ix = np.floor(xy[:, 0] / block_km).astype(int)
    iy = np.floor(xy[:, 1] / block_km).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(ix, iy)])


def group_folds(groups, n_splits: int = 5, shuffle: bool = True, seed: int = 0):
    """按组切分：同一组只出现在一折里。"""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < n_splits:
        raise ValueError(f"组数 {len(uniq)} 少于折数 {n_splits}")
    rng = np.random.default_rng(seed)
    if shuffle:
        rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    assign = np.array([fold_of[g] for g in groups])
    return [(np.where(assign != k)[0], np.where(assign == k)[0])
            for k in range(n_splits)]


def spatial_folds(lat, lon, block_km: float, n_splits: int = 5, seed: int = 0):
    """空间分块折。"""
    return group_folds(block_ids(lat, lon, block_km), n_splits=n_splits, seed=seed)


def random_folds(y, n_splits: int = 5, seed: int = 0):
    """普通随机折（对照组）。"""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_splits)
    all_idx = np.arange(len(y))
    return [(np.setdiff1d(all_idx, f), f) for f in folds]


def buffer_train(train_idx: np.ndarray, test_idx: np.ndarray,
                 coords_km: np.ndarray, buffer_km: float | None) -> np.ndarray:
    """从训练集中去掉离任一测试点 buffer_km 以内的样本。"""
    if buffer_km is None or buffer_km <= 0:
        return train_idx
    tr = coords_km[train_idx]
    te = coords_km[test_idx]
    d2 = ((tr[:, None, :] - te[None, :, :]) ** 2).sum(-1)
    keep = (d2 > buffer_km ** 2).all(axis=1)
    return train_idx[keep]


def oof_predict(make_model, X, y, folds) -> np.ndarray:
    """折外预测；无法训练的折留 NaN，并在审计里计入分母说明。"""
    X = np.asarray(X)
    y = np.asarray(y)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if len(tr) == 0 or len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        model = make_model()
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[te])
        oof[te] = proba[:, 1]
    return oof
