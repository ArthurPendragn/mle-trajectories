"""Run with ``python -m unittest skrubify.test_scoring`` (no real model jobs)."""

import unittest
import warnings

import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, ShuffleSplit

from skrubify.scoring import PooledR2Scoring


class CachedPredictions(RegressorMixin, BaseEstimator):
    fits = []
    predictions = []

    def __init__(self, column="a"):
        self.column = column

    def fit(self, X, y):
        type(self).fits.append((X.index.tolist(), np.asarray(y).copy()))
        return self

    def predict(self, X):
        type(self).predictions.append(X.index.tolist())
        return X[self.column].to_numpy()


class PooledScoringTests(unittest.TestCase):
    def search(self, target, predictions, cv=None, choices=False):
        CachedPredictions.fits = []
        CachedPredictions.predictions = []
        index = pd.Index(np.random.RandomState(9).permutation(len(target)) * 13 - 17)
        frame = pd.DataFrame(predictions, index=index)
        with skrub.config_context(eager_data_ops=False):
            X = skrub.var("X", frame).skb.mark_as_X(cv=cv or KFold(2), split_kwargs={})
            y = skrub.y(pd.Series(target, index=index))
            column = skrub.choose_from({"fold_winner": "a", "pool_winner": "b"},
                                      name="variant") if choices else "a"
            pred = X.skb.apply(CachedPredictions(column), y=y)
        scoring = PooledR2Scoring()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            search = pred.skb.make_grid_search(
                n_jobs=1, fitted=True, refit=False, scoring=scoring, error_score="raise")
            before = len(CachedPredictions.fits), len(CachedPredictions.predictions)
            search = scoring.finalize(search, environment=pred.skb.get_data())
        self.assertEqual(before, (len(CachedPredictions.fits), len(CachedPredictions.predictions)))
        self.assertEqual(before, (search.n_splits_ * (2 if choices else 1),) * 2)
        expected = list((cv or KFold(2)).split(frame))
        for i, ((labels, fit_target), scored) in enumerate(zip(
                CachedPredictions.fits, CachedPredictions.predictions)):
            train, test = expected[i % len(expected)]
            self.assertEqual(labels, index[train].tolist())
            self.assertEqual(scored, index[test].tolist())
            self.assertFalse(set(labels).intersection(scored))
            np.testing.assert_array_equal(fit_target, np.asarray(target)[train])
        for result in search.oof_predictions_:
            np.testing.assert_array_equal(result.index, index[result.position])
            np.testing.assert_array_equal(result.target, np.asarray(target)[result.position])
        return search, pred

    def test_equal_folds_are_not_equivalent(self):
        search, _ = self.search([0, 2, 10, 12], {"a": [1, 1, 11, 11]})
        self.assertEqual(search.cv_results_["mean_fold_r2"][0], 0)
        self.assertEqual(search.best_score_, 1 - 4 / 104)
        self.assertEqual(search.results_.mean_test_score.iloc[0], search.best_score_)

    def test_unequal_folds_and_original_row_order(self):
        y = [0, 2, 10, 12, 50, 60, 200]
        p = [1, 1, 11, 11, 48, 57, 180]
        search, _ = self.search(y, {"a": p}, cv=KFold(3, shuffle=True, random_state=42))
        self.assertEqual(search.best_score_, r2_score(y, p))
        np.testing.assert_array_equal(search.oof_predictions_[0].position, np.arange(len(y)))

    def test_variant_ranking_and_best_attributes_change_together(self):
        search, _ = self.search([0, 2, 10, 30],
                                {"a": [0, 2, 20, 30], "b": [2, 2, 10, 30]}, choices=True)
        self.assertGreater(search.cv_results_["mean_fold_r2"][0],
                           search.cv_results_["mean_fold_r2"][1])
        self.assertEqual(search.best_index_, 1)
        self.assertEqual(search.best_params_, search.cv_results_["params"][1])
        self.assertEqual(search.results_.variant.iloc[0], "pool_winner")
        np.testing.assert_array_equal(search.cv_results_["rank_test_score"], [2, 1])

    def test_constant_target_perfect_and_mixed_errors(self):
        for p, expected in (([5, 5, 5, 5], 1), ([5, 5, 6, 6], 0)):
            with self.subTest(p=p):
                search, _ = self.search([5] * 4, {"a": p})
                self.assertEqual(search.best_score_, expected)
                self.assertEqual(search.best_score_, r2_score([5] * 4, p))

    def test_singleton_folds_can_have_defined_pooled_r2(self):
        search, _ = self.search([0, 2], {"a": [1, 1]})
        self.assertTrue(np.isnan(search.cv_results_["mean_fold_r2"][0]))
        self.assertEqual(search.best_score_, 0)

    def test_single_holdout_uses_only_scored_rows(self):
        y, p = np.arange(10), np.arange(10) + 2
        cv = ShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        search, _ = self.search(y, {"a": p}, cv=cv)
        _, rows = next(cv.split(y))
        self.assertEqual(search.best_score_, r2_score(y[rows], p[rows]))
        self.assertAlmostEqual(search.best_score_, search.cv_results_["mean_fold_r2"][0])

    def test_undefined_single_holdout_r2(self):
        search, _ = self.search([0, 2, 8], {"a": [1, 1, 1]},
                                cv=ShuffleSplit(n_splits=1, test_size=1, random_state=42))
        self.assertTrue(np.isnan(search.best_score_))
        self.assertTrue(np.isnan(search.results_.mean_test_score.iloc[0]))

    def test_unrelated_native_search_still_averages_folds(self):
        search, pred = self.search([0, 2, 10, 12], {"a": [1, 1, 11, 11]})
        native = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2", error_score="raise")
        self.assertEqual(native.best_score_, 0)
        self.assertNotEqual(native.best_score_, search.best_score_)

    def test_repeated_scored_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.search(np.arange(20), {"a": np.arange(20)},
                        cv=ShuffleSplit(n_splits=3, test_size=0.6, random_state=42))


if __name__ == "__main__":
    unittest.main()
