"""空间交叉验证与分组切分。"""
from __future__ import annotations

import numpy as np

KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON_EQ = 111.32


def to_km(lat, lon) -> np.ndarray:
    """经纬度（度）→ 局部等距近似平面坐标（km）。"""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    if lat.shape != lon.shape or lat.ndim != 1 or len(lat) == 0:
        raise ValueError("lat 与 lon 必须是等长的非空一维数组")
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        raise ValueError("坐标含 NaN 或无穷值")
    if np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
        raise ValueError("纬度需在 [-90, 90]，经度需在 [-180, 180]")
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


def _check_splits(n_splits: int) -> None:
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError("n_splits 必须是 ≥ 2 的整数")


def group_folds(groups, n_splits: int = 5, shuffle: bool = True, seed: int = 0):
    """按组切分：同一组只出现在一折里。"""
    _check_splits(n_splits)
    groups = np.asarray(groups)
    if len(groups) == 0:
        raise ValueError("groups 不能为空")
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
    _check_splits(n_splits)
    y = np.asarray(y)
    if len(y) == 0:
        raise ValueError("y 不能为空")
    if n_splits > len(y):
        raise ValueError(f"折数 {n_splits} 多于样本数 {len(y)}")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_splits)
    all_idx = np.arange(len(y))
    return [(np.setdiff1d(all_idx, f), f) for f in folds]


def buffer_train(train_idx: np.ndarray, test_idx: np.ndarray,
                 coords_km: np.ndarray, buffer_km: float | None) -> np.ndarray:
    """从训练集中去掉离任一测试点 buffer_km 以内的样本（分块计算距离）。"""
    if buffer_km is None:
        return train_idx
    if buffer_km < 0 or not np.isfinite(buffer_km):
        raise ValueError("buffer_km 必须为非负有限数")
    if buffer_km == 0:
        return train_idx
    coords_km = np.asarray(coords_km, float)
    if coords_km.ndim != 2 or coords_km.shape[1] != 2:
        raise ValueError("coords_km 需要 (n, 2) 形状")
    te = coords_km[test_idx]
    if len(te) == 0:
        return train_idx
    limit2 = buffer_km ** 2
    keep = np.ones(len(train_idx), dtype=bool)
    chunk = max(1, 4_000_000 // max(1, len(te)))
    for start in range(0, len(train_idx), chunk):
        tr = coords_km[train_idx[start:start + chunk]]
        d2 = ((tr[:, None, :] - te[None, :, :]) ** 2).sum(-1)
        keep[start:start + chunk] = (d2 > limit2).all(axis=1)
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
        proba = np.asarray(model.predict_proba(X[te]), float)
        if proba.ndim != 2 or proba.shape[1] < 2 or proba.shape[0] != len(te):
            raise ValueError("predict_proba 必须返回 (n_test, 2) 的正类/负类概率")
        if not np.all(np.isfinite(proba)):
            raise ValueError("predict_proba 返回了 NaN 或无穷值")
        oof[te] = proba[:, 1]
    return oof
