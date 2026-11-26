import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class CategoryFrequencies(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = {}
        self.ranks_ = {}
        for col in X.columns:
            freq = X[col].value_counts(normalize=True)
            self.frequencies_[col] = freq
            self.ranks_[col] = freq.rank(pct=True)
        return self

    def transform(self, X):
        columns = {}
        for col in self.frequencies_:
            columns[f"{col}_freq"] = (
                X[col].map(self.frequencies_[col]).fillna(0).astype(np.float32)
            )
            columns[f"{col}_freq_rank"] = (
                X[col].map(self.ranks_[col]).fillna(0).astype(np.float32)
            )
        return pd.DataFrame(columns, index=X.index)


class TopVarianceColumns(TransformerMixin, BaseEstimator):
    def __init__(self, limit):
        self.limit = limit

    def fit(self, X, y=None):
        self.columns_ = (
            X.columns.tolist()
            if X.shape[1] <= self.limit
            else X.var().nlargest(self.limit).index.tolist()
        )
        return self

    def transform(self, X):
        return X[self.columns_]


class GroupStatistic(TransformerMixin, BaseEstimator):
    def __init__(self, statistic):
        self.statistic = statistic

    def fit(self, X, y=None, *, numbers):
        self.tables_ = {}
        for cat in X.columns:
            grouped = numbers.groupby(X[cat])
            if self.statistic == "iqr":
                table = grouped.quantile(0.75) - grouped.quantile(0.25)
            else:
                table = grouped.agg(self.statistic)
            self.tables_[cat] = table
        return self

    def fit_transform(self, X, y=None, *, numbers):
        return self.fit(X, y, numbers=numbers).transform(X)

    def transform(self, X):
        columns = {}
        for cat, table in self.tables_.items():
            for num in table.columns:
                name = f"{cat}_{num}_{self.statistic}"
                columns[name] = X[cat].map(table[num]).astype(np.float32)
        return pd.DataFrame(columns, index=X.index)


class GroupFeatureColumns(TransformerMixin, BaseEstimator):
    """Assemble the dynamically named group columns in their original order."""

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None, **blocks):
        return self.transform(X, **blocks)

    def transform(self, X, *, categories, medians, minima, maxima, iqrs):
        columns = {}
        for cat in categories.columns:
            for num in X.columns:
                prefix = f"{cat}_{num}"
                median = medians[f"{prefix}_median"]
                columns[f"{prefix}_median"] = median
                columns[f"{prefix}_min"] = minima[f"{prefix}_min"]
                columns[f"{prefix}_max"] = maxima[f"{prefix}_max"]
                columns[f"{prefix}_iqr"] = iqrs[f"{prefix}_iqr"]
                columns[f"{prefix}_diff_median"] = (X[num] - median).astype(
                    np.float32
                )
                columns[f"{prefix}_ratio_median"] = (
                    (X[num] + 1e-5) / (median.abs() + 1e-5)
                ).astype(np.float32)
        return pd.DataFrame(columns, index=X.index)


class QuantileRanks(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.references_ = {
            col: np.sort(X[col].dropna().to_numpy()) for col in X.columns
        }
        return self

    def transform(self, X):
        columns = {}
        for col, reference in self.references_.items():
            present = X[col].notna()
            ranks = pd.Series(np.nan, index=X.index, dtype=np.float32)
            if len(reference):
                values = X.loc[present, col].to_numpy()
                left = np.searchsorted(reference, values, side="left")
                right = np.searchsorted(reference, values, side="right")
                # Exact average percentile ranks for training values and ties.
                # For unseen values, use the fraction of training values below them.
                pct = (left + right + (right > left)) / (2 * len(reference))
                ranks.loc[present] = pct.astype(np.float32)
            columns[f"{col}_qrank"] = ranks
        return pd.DataFrame(columns, index=X.index)


class PairwiseInteractions(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        columns = {}
        for i, col1 in enumerate(X.columns):
            for col2 in X.columns[i + 1 :]:
                a, b = X[col1], X[col2]
                columns[f"{col1}_diff_{col2}"] = (a - b).astype(np.float32)
                columns[f"{col1}_mult_{col2}"] = (a * b).astype(np.float32)
                columns[f"{col1}_ratio_{col2}"] = (
                    (a + 1e-5) / (b.abs() + 1e-5)
                ).astype(np.float32)
        return pd.DataFrame(columns, index=X.index)


class StringLabelCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                dtype=np.int64, handle_unknown="use_encoded_value", unknown_value=-1
            ).set_output(transform="pandas").fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return self.encoder_.transform(X)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # xgb.train used DMatrix, not the sklearn interface's QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def _can_use_inplace_predict(self):
        return False

    def predict(self, X, *, output_margin=False, validate_features=True,
                base_margin=None, iteration_range=None):
        if iteration_range is None:
            # Booster.predict used all retained trees, including the rounds
            # after the best iteration. XGBRegressor defaults to the best one.
            iteration_range = (0, self.get_booster().num_boosted_rounds())
        return super().predict(
            X,
            output_margin=output_margin,
            validate_features=validate_features,
            base_margin=base_margin,
            iteration_range=iteration_range,
        )


def average_predictions(catboost_pred, xgboost_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_pred + 0.5 * xgboost_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Drop the optional test read, its existence check, and the
    # submission code. Preprocessing no longer learns from the test table.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Learn feature statistics on the training rows only. The original
    # combined the full training table and optional test table before splitting.
    numeric = s.filter(pd.api.types.is_numeric_dtype)
    numbers = X.skb.select(numeric)
    categories = X.skb.select(~numeric)
    frequencies = categories.skb.apply(CategoryFrequencies(), no_wrap=True)
    top_group = numbers.skb.apply(TopVarianceColumns(8), no_wrap=True)
    top_interact = numbers.skb.apply(TopVarianceColumns(5), no_wrap=True)

    group_fit_args = {"numbers": top_group}
    medians = categories.skb.apply(
        GroupStatistic("median"), no_wrap=True, fit_transform_kwargs=group_fit_args
    )
    minima = categories.skb.apply(
        GroupStatistic("min"), no_wrap=True, fit_transform_kwargs=group_fit_args
    )
    maxima = categories.skb.apply(
        GroupStatistic("max"), no_wrap=True, fit_transform_kwargs=group_fit_args
    )
    iqrs = categories.skb.apply(
        GroupStatistic("iqr"), no_wrap=True, fit_transform_kwargs=group_fit_args
    )
    group_blocks = {
        "categories": categories,
        "medians": medians,
        "minima": minima,
        "maxima": maxima,
        "iqrs": iqrs,
    }
    group_features = top_group.skb.apply(
        GroupFeatureColumns(),
        no_wrap=True,
        fit_transform_kwargs=group_blocks,
        transform_kwargs=group_blocks,
    )
    ranks = numbers.skb.apply(QuantileRanks(), no_wrap=True)
    interactions = top_interact.skb.apply(PairwiseInteractions(), no_wrap=True)

    concat = skrub.deferred(pd.concat)
    engineered = concat([frequencies, group_features, ranks, interactions], axis=1)
    category_strings = categories.astype(str).fillna("nan")
    raw_cb = concat([numbers, category_strings], axis=1).reindex(columns=X.columns)
    X_cb = concat([raw_cb, engineered], axis=1)

    # Lexicographic codes match LabelEncoder for the fitted vocabulary.
    # Reserve -1 for unseen strings now that validation cannot seed that vocabulary.
    category_codes = category_strings.skb.apply(StringLabelCodes(), no_wrap=True)
    raw_xgb = concat([numbers, category_codes], axis=1).reindex(columns=X.columns)
    X_xgb = (
        concat([raw_xgb, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored rows. Keep the patience and round
    # limits, but use a matching 80/20 split inside the hold-out's training rows
    # for both boosters. The outer validation rows are used only for scoring.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_parts["X"].skb.apply(
        CloneableCatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": categories.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_parts["X"].skb.apply(
        NativePredictionXGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.008,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=xgb_parts.get("y", y),
        fit_kwargs={
            "eval_set": [
                (xgb_parts["X"], xgb_parts["y"]),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(average_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the equal-weight ensemble once, using R² on the outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
