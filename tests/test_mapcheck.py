"""mapcheck 的行为测试。"""
from __future__ import annotations

import unittest

import numpy as np

from mapcheck import (
    KNN, LogisticRegression, auc, audit, block_ids, brier, buffer_train,
    calibration, choose_threshold, expected_calibration_error, group_folds,
    lift, oof_predict, random_folds, spatial_folds, to_km,
)


def synthetic(n=600, seed=0, field_km=250.0, signal=2.0):
    """空间自相关的二分类数据；特征里含坐标。"""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-5, 5, n)
    lon = rng.uniform(-5, 5, n)
    xy = to_km(lat, lon)
    smooth = (np.sin(xy[:, 0] / field_km * 2 * np.pi)
              + np.cos(xy[:, 1] / field_km * 2 * np.pi))
    logit = signal * smooth + rng.normal(0, 1.0, n)
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p, n)
    X = np.column_stack([xy[:, 0], xy[:, 1],
                         np.sin(xy[:, 0] / field_km), np.sin(xy[:, 1] / field_km),
                         rng.normal(0, 1, n)])
    return X, y, lat, lon


class FoldsTest(unittest.TestCase):
    def test_groups_never_span_folds(self):
        lat = np.linspace(0, 3, 60)
        lon = np.linspace(0, 3, 60)
        groups = block_ids(lat, lon, 100)
        for tr, te in group_folds(groups, n_splits=4):
            self.assertFalse(set(groups[tr]) & set(groups[te]))

    def test_spatial_folds_partition_all_points(self):
        rng = np.random.default_rng(1)
        lat, lon = rng.uniform(-2, 2, 100), rng.uniform(-2, 2, 100)
        folds = spatial_folds(lat, lon, 50, n_splits=5)
        seen = np.concatenate([te for _, te in folds])
        self.assertEqual(sorted(seen), list(range(100)))

    def test_random_folds_partition(self):
        y = np.random.default_rng(3).integers(0, 2, 50)
        folds = random_folds(y, n_splits=5)
        seen = np.concatenate([te for _, te in folds])
        self.assertEqual(sorted(seen), list(range(50)))

    def test_buffer_removes_close_training_points(self):
        rng = np.random.default_rng(0)
        coords = rng.uniform(0, 100, (40, 2))
        tr, te = np.arange(20), np.arange(20, 40)
        kept = buffer_train(tr, te, coords, 20.0)
        d = np.sqrt(((coords[kept][:, None] - coords[te][None]) ** 2).sum(-1))
        self.assertGreaterEqual(d.min(), 20.0)

    def test_too_few_blocks(self):
        with self.assertRaises(ValueError):
            spatial_folds([0, 1], [0, 1], 1000, n_splits=5)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            to_km([95.0], [0.0])
        with self.assertRaises(ValueError):
            block_ids([0.0], [0.0], 0.0)
        with self.assertRaises(ValueError):
            spatial_folds([0.0, 1.0], [0.0, 1.0], 10, n_splits=1)
        with self.assertRaises(ValueError):
            random_folds([0, 1], n_splits=3)
        with self.assertRaises(ValueError):
            buffer_train(np.array([0]), np.array([1]), np.zeros((2, 2)), -1.0)

    def test_buffer_chunking_matches_naive(self):
        rng = np.random.default_rng(4)
        coords = rng.uniform(0, 100, (60, 2))
        tr, te = np.arange(40), np.arange(40, 60)
        got = buffer_train(tr, te, coords, 20.0)
        d = np.sqrt(((coords[tr][:, None] - coords[te][None]) ** 2).sum(-1))
        want = tr[(d > 20.0).all(axis=1)]
        np.testing.assert_array_equal(got, want)

    def test_oof_rejects_bad_predict_proba(self):
        class OneColumn:
            def fit(self, X, y):
                return self

            def predict_proba(self, X):
                return np.zeros(len(X))

        X = np.arange(20, dtype=float).reshape(10, 2)
        y = np.array([0, 1] * 5)
        folds = random_folds(y, n_splits=2)
        with self.assertRaises(ValueError):
            oof_predict(OneColumn, X, y, folds)


class MetricsTest(unittest.TestCase):
    def test_auc_perfect_and_chance(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, y), 1.0)
        self.assertAlmostEqual(auc(y, np.ones(4)), 0.5)  # 全并列

    def test_auc_undefined_single_class(self):
        self.assertTrue(np.isnan(auc(np.zeros(3), np.array([0.1, 0.2, 0.3]))))

    def test_auc_rejects_nan_score(self):
        with self.assertRaises(ValueError):
            auc([0, 1], [0.2, float("nan")])

    def test_brier(self):
        self.assertAlmostEqual(brier([0, 1], [0.2, 0.8]), (0.04 + 0.04) / 2)

    def test_bad_bins_and_fractions(self):
        with self.assertRaises(ValueError):
            calibration([0, 1], [0.2, 0.8], n_bins=0)
        with self.assertRaises(ValueError):
            lift([0, 1], [0.2, 0.8], fractions=(1.5,))
        with self.assertRaises(ValueError):
            lift([0, 1], [0.2, 0.8], fractions=())

    def test_lift_n_is_actual_count(self):
        out = lift([0, 1], [0.2, 0.8], fractions=(1.0,))
        self.assertEqual(out[1.0]["n"], 2)

    def test_calibration_diagonal(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 20000)
        y = rng.binomial(1, p)
        for r in calibration(y, p, n_bins=5):
            self.assertAlmostEqual(r["observed"], r["mean_proba"], delta=0.03)
        self.assertLess(expected_calibration_error(y, p, n_bins=5), 0.03)

    def test_lift_perfect_ranking(self):
        y = np.array([0] * 90 + [1] * 10)
        out = lift(y, y.astype(float), fractions=(0.1,))
        self.assertEqual(out[0.1]["capture"], 1.0)
        self.assertAlmostEqual(out[0.1]["lift"], 10.0)


class DecideTest(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        y = rng.binomial(1, 0.4, 200)
        p = np.clip(0.4 * y + rng.uniform(0, 0.6, 200), 0, 1)
        for criterion in ("f1", "youden"):
            _, s = choose_threshold(y, p, criterion)
            best = -np.inf
            for t in np.unique(p):
                pred = p >= t
                tp = int((pred & (y == 1)).sum())
                fp = int((pred & (y == 0)).sum())
                fn = int((~pred & (y == 1)).sum())
                tn = int((~pred & (y == 0)).sum())
                if criterion == "f1":
                    v = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
                else:
                    v = tp / (tp + fn) - fp / (fp + tn)
                best = max(best, v)
            self.assertAlmostEqual(s, best)

    def test_unknown_criterion(self):
        with self.assertRaises(ValueError):
            choose_threshold([0, 1], [0.2, 0.8], "accuracy")

    def test_bad_labels_and_empty(self):
        with self.assertRaises(ValueError):
            choose_threshold([0, 2], [0.2, 0.8])
        with self.assertRaises(ValueError):
            choose_threshold([], [])


class AuditTest(unittest.TestCase):
    def test_inflation_positive_and_deterministic(self):
        inflations = []
        for seed in (0, 1, 2):
            X, y, lat, lon = synthetic(seed=seed)
            r1 = audit(lambda: LogisticRegression(), X, y, lat, lon, block_km=300, seed=seed)
            r2 = audit(lambda: LogisticRegression(), X, y, lat, lon, block_km=300, seed=seed)
            self.assertEqual(r1, r2)
            self.assertLessEqual(r1["n_scored"], r1["n_total"])
            inflations.append(r1["inflation"])
        self.assertGreater(float(np.mean(inflations)), 0.02)

    def test_knn_interface(self):
        X, y, lat, lon = synthetic(seed=5)
        r = audit(lambda: KNN(k=5), X, y, lat, lon, block_km=200, seed=5)
        self.assertFalse(np.isnan(r["random_auc"]))
        self.assertFalse(np.isnan(r["blocked_auc"]))
        self.assertIn("n_scored_random", r)

    def test_invalid_model_arguments(self):
        with self.assertRaises(ValueError):
            KNN(k=0)
        with self.assertRaises(ValueError):
            LogisticRegression(lr=0.0)


if __name__ == "__main__":
    unittest.main()
