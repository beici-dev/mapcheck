"""两个最小模型：只需 numpy，同时定义接口约定。

任何有 ``fit(X, y)`` 与 ``predict_proba(X)``（返回两列）的对象都可以替代它们。
"""
from __future__ import annotations

import numpy as np


class LogisticRegression:
    """标准化 + L2 正则的逻辑回归（梯度下降）。"""

    def __init__(self, l2: float = 1.0, lr: float = 0.1, n_iter: int = 500):
        self.l2 = l2
        self.lr = lr
        self.n_iter = n_iter

    def fit(self, X, y) -> "LogisticRegression":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-12
        Z = (X - self.mu_) / self.sd_
        self.w_ = np.zeros(Z.shape[1])
        self.b_ = 0.0
        for _ in range(self.n_iter):
            p = 1.0 / (1.0 + np.exp(-(Z @ self.w_ + self.b_)))
            gw = Z.T @ (p - y) / len(y) + self.l2 * self.w_ / len(y)
            gb = float((p - y).mean())
            self.w_ -= self.lr * gw
            self.b_ -= self.lr * gb
        return self

    def predict_proba(self, X) -> np.ndarray:
        Z = (np.asarray(X, float) - self.mu_) / self.sd_
        p = 1.0 / (1.0 + np.exp(-(Z @ self.w_ + self.b_)))
        return np.column_stack([1.0 - p, p])


class KNN:
    """欧氏距离 k 近邻。"""

    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y) -> "KNN":
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y, float)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        d2 = ((X[:, None, :] - self.X_[None, :, :]) ** 2).sum(-1)
        k = min(self.k, len(self.y_))
        nn = np.argsort(d2, axis=1)[:, :k]
        p = self.y_[nn].mean(axis=1)
        return np.column_stack([1.0 - p, p])
