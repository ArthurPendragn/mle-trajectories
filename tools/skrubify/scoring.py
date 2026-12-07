"""Opt-in pooled OOF R² for scripts whose originals score predictions once.

Ordinary skrub searches still average fold scores. Use this collector only with
``n_jobs=1, refit=False, return_train_score=False`` and finalize the search before
reading its results. It captures predictions in sklearn's normal test scorer;
no model is fitted or predicted a second time to compute the pooled metric.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import r2_score


class PooledR2Scoring:
    """Collect held-out predictions, then rank a serial skrub search by pooled R².

    Example::

        scoring = PooledR2Scoring()
        search = scoring.finalize(pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring=scoring,
            error_score="raise"), environment=pred.skb.get_data())

    ``results_['mean_test_score']`` and the best/rank attributes then contain
    pooled R². ``fold_r2_`` and ``cv_results_['mean_fold_r2']`` retain the original
    fold diagnostics. ``oof_predictions_`` contains one frame per candidate in
    ``cv_results_['params']`` order, with original row labels, positions and folds.
    Only disjoint scored folds with uniquely indexed pandas inputs are supported.
    Single holdouts are supported; unscored rows are excluded from the metric.
    """

    def __init__(self):
        self.records = []

    def __call__(self, estimator, X, y):
        predictions = np.asarray(estimator.predict(X)).reshape(-1)
        target = np.asarray(y).reshape(-1)
        score = r2_score(target, predictions)
        params = {
            k: v for k, v in estimator.get_params().items()
            if k.startswith("data_op__")
        }
        self.records.append((params, X.index.copy(), target.copy(), predictions.copy()))
        return score

    def finalize(self, search, *, environment):
        """Replace the search's evaluation/ranking fields, keeping fitted work intact."""
        if (search.search.n_jobs != 1 or search.refit_ is not False
                or search.search.return_train_score):
            raise ValueError("Pooled R² requires n_jobs=1, refit=False and no train scores")
        # ParamSearch clones the scorer along with its sklearn search. Read the
        # fitted copy, not this (normally still empty) original instance.
        if not isinstance(search.scorer_, PooledR2Scoring):
            raise TypeError("The search did not use PooledR2Scoring")
        records = search.scorer_.records
        splits = list(search.data_op.skb.iter_cv_splits(environment))
        X, y = splits[0]["X"], np.asarray(splits[0]["y"]).reshape(-1)
        if not X.index.is_unique:
            raise ValueError("Pooled R² requires unique input row labels")
        expected = [np.asarray(s["row_indices_test"]) for s in splits]
        all_rows = np.concatenate(expected)
        if len(np.unique(all_rows)) != len(all_rows):
            raise ValueError("Pooled R² requires disjoint scored folds")

        frames, scores = [], []
        candidates = search.cv_results_["params"]
        used = 0
        for params in candidates:
            blocks = [r for r in records if r[0] == params]
            if len(blocks) != len(expected):
                raise ValueError("Missing or extra held-out predictions for a candidate")
            used += len(blocks)
            seen, parts = set(), []
            for _, labels, target, predictions in blocks:
                positions = X.index.get_indexer(labels)
                matches = [i for i, rows in enumerate(expected)
                           if np.array_equal(positions, rows)]
                if len(matches) != 1 or matches[0] in seen:
                    raise ValueError("Scored row identity/order does not match the plan's CV")
                fold = matches[0]
                seen.add(fold)
                np.testing.assert_array_equal(target, y[positions])
                parts.append(pd.DataFrame({
                    "position": positions, "fold": fold,
                    "target": target, "prediction": predictions,
                }, index=labels))
            frame = pd.concat(parts)
            if len(expected) > 1:
                frame = frame.sort_values("position", kind="stable")
            frames.append(frame)
            scores.append(r2_score(frame["target"], frame["prediction"]))
        if used != len(records):
            raise ValueError("Unexpected scoring calls outside the candidate grid")

        results = search.cv_results_
        search.fold_r2_ = np.column_stack([
            results[f"split{i}_test_score"] for i in range(search.n_splits_)
        ])
        results["mean_fold_r2"] = results["mean_test_score"].copy()
        results["std_fold_r2"] = results["std_test_score"].copy()
        results["mean_test_score"] = np.asarray(scores)
        # There is one pooled score, so a standard deviation over folds has no
        # meaning for this aggregate. Keep the actual fold std under its own name.
        results["std_test_score"] = np.full(len(scores), np.nan)
        comparable = np.where(np.isnan(scores), -np.inf, scores)
        results["rank_test_score"] = rankdata(-comparable, method="min").astype(np.int32)
        search.best_index_ = int(np.argmax(comparable))
        search.best_score_ = scores[search.best_index_]
        search.best_params_ = candidates[search.best_index_]
        search.oof_predictions_ = frames
        search.score_aggregation_ = "pooled_oof_r2"
        return search
