from itertools import combinations

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from skrub import selectors as s


class CategoryStatistic(TransformerMixin, BaseEstimator):
    def __init__(self, normalize=False):
        self.normalize = normalize

    def fit(self, X, y=None):
        self.lookups_ = {
            col: X[col].value_counts(normalize=self.normalize) for col in X.columns
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                col: X[col].map(lookup).astype(np.float32)
                for col, lookup in self.lookups_.items()
            },
            index=X.index,
            columns=X.columns,
        )


class PairKeys(TransformerMixin, BaseEstimator):
    """Build the original named interactions from the first six categoricals."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"inter_{a}_{b}_freq": X[a] + "___" + X[b]
                for a, b in combinations(X.columns[:6], 2)
            },
            index=X.index,
        )


class GroupStatistic(TransformerMixin, BaseEstimator):
    def __init__(self, statistic):
        self.statistic = statistic

    def fit(self, X, y=None):
        is_numeric = X.dtypes.map(pd.api.types.is_numeric_dtype)
        numeric = X.columns[is_numeric][:8]
        categorical = X.columns[~is_numeric]
        categorical = categorical[X[categorical].nunique() > 1][:4]

        self.lookups_ = {}
        for cat in categorical:
            keys = X[cat].astype(str).fillna("nan")
            stats = X[numeric].groupby(keys).agg(self.statistic)
            for num in numeric:
                self.lookups_[cat, num] = stats[num]
        self.columns_ = pd.MultiIndex.from_tuples(
            list(self.lookups_), names=["cat", "num"]
        )
        return self

    def transform(self, X):
        values = {
            (cat, num): X[cat].astype(str).fillna("nan").map(lookup)
            for (cat, num), lookup in self.lookups_.items()
        }
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class LatentSVD(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        width = X.shape[1]
        self.n_components_ = min(5, max(2, width - 1)) if width > 1 else width
        self.columns_ = [f"latent_svd_{i}" for i in range(self.n_components_)]
        self.svd_ = None
        if width > 1:
            self.svd_ = TruncatedSVD(
                n_components=self.n_components_, random_state=42
            )
            return pd.DataFrame(
                self.svd_.fit_transform(X.to_numpy()),
                index=X.index,
                columns=self.columns_,
            )
        return self.transform(X)

    def transform(self, X):
        # A single nonnegative input column is already its rank-one projection.
        values = X.to_numpy()
        if self.svd_ is not None:
            values = self.svd_.transform(values)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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


class AllRoundsXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # The original trained on DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict used all fitted trees, including the rounds
        # after best_iteration. XGBRegressor.predict would stop at best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def all_columns(frame):
    return frame.columns.tolist()


def on_nonempty_block(transformer):
    # A single-estimator ColumnTransformer skips zero-column blocks and
    # returns a pandas frame with the same row index.
    return ColumnTransformer(
        [("transform", transformer, all_columns)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


concat = skrub.deferred(pd.concat)
multi_index_from_product = skrub.deferred(pd.MultiIndex.from_product)

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read. The optional test-file read,
    #    test predictions, and submission are not part of validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the exact outer holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two original ensemble members.
    #    Learn all lookup tables, vocabularies, scaling, and SVD from the outer
    #    training rows only, not from the scored rows or the optional test file.
    numeric_selector = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    numeric = X.skb.select(numeric_selector)
    categorical = X.skb.select(~numeric_selector).astype(str).fillna("nan")

    freq = categorical.skb.apply(CategoryStatistic(normalize=True), no_wrap=True)
    count = categorical.skb.apply(CategoryStatistic(), no_wrap=True)
    cat_stat_order = multi_index_from_product([categorical.columns, ["freq", "count"]])
    cat_stats = (
        concat([freq, count], axis=1, keys=["freq", "count"])
        .swaplevel(0, 1, axis=1)
        .reindex(columns=cat_stat_order)
    )
    cat_stats = cat_stats.set_axis(
        cat_stat_order.get_level_values(0) + "_" + cat_stat_order.get_level_values(1),
        axis=1,
    )

    pair_keys = categorical.skb.apply(PairKeys(), no_wrap=True)
    pair_freq = pair_keys.skb.apply(CategoryStatistic(normalize=True), no_wrap=True)

    group_mean = X.skb.apply(
        GroupStatistic("mean"), no_wrap=True
    ).astype(np.float32)
    group_std = (
        X.skb.apply(GroupStatistic("std"), no_wrap=True)
        .fillna(0.0)
        .astype(np.float32)
    )
    # Give each learned pair an ordinary column name before row-wise math.
    group_pairs = group_mean.columns
    group_names = (
        "grp_" + group_pairs.get_level_values("cat")
        + "_" + group_pairs.get_level_values("num")
    )
    group_means = group_mean.set_axis(group_names, axis=1)
    group_stds = group_std.set_axis(group_names, axis=1)

    # Repeat each original numeric column for the categories that use it.
    # Use an array while repeating, so no frame has duplicate column names.
    group_numeric = numeric[
        group_pairs.get_level_values("num").unique()
    ].astype(np.float32)
    group_numeric_positions = group_numeric.columns.get_indexer(
        group_pairs.get_level_values("num")
    )
    group_original_values = group_numeric.to_numpy().skb.apply_func(
        np.take, group_numeric_positions, axis=1
    )
    group_original = skrub.deferred(pd.DataFrame)(
        group_original_values, index=X.index, columns=group_names
    )
    group_diffs = group_original - group_means
    group_ratios = group_original / (group_means.abs() + 1e-5)

    mean_features = group_means.add_suffix("_mean")
    std_features = group_stds.add_suffix("_std")
    diff_features = group_diffs.add_suffix("_diff")
    ratio_features = group_ratios.add_suffix("_ratio")
    # Keep mean, std, diff, ratio adjacent for every pair, as in the source.
    # The tuple node preserves NumPy's grouped argument on both engines.
    group_column_blocks = skrub.deferred(tuple)([
        mean_features.columns, std_features.columns,
        diff_features.columns, ratio_features.columns,
    ])
    group_order = group_column_blocks.skb.apply_func(np.column_stack).ravel()
    group_features = concat(
        [mean_features, std_features, diff_features, ratio_features], axis=1
    ).reindex(columns=group_order)

    numeric_clean = numeric.skb.apply(
        on_nonempty_block(SimpleImputer(strategy="median", keep_empty_features=True)),
        no_wrap=True,
    ).fillna(0)
    numeric_scaled = numeric_clean.skb.apply(
        on_nonempty_block(MinMaxScaler(feature_range=(0, 1))),
        no_wrap=True,
    )
    categorical_onehot = categorical.skb.apply(
        on_nonempty_block(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        no_wrap=True,
    )
    latent_input = concat([numeric_scaled, categorical_onehot], axis=1)
    latent = latent_input.skb.apply(LatentSVD(), no_wrap=True)

    engineered = concat([cat_stats, pair_freq, group_features, latent], axis=1)
    cb_base = concat([numeric, categorical], axis=1).reindex(columns=X.columns)
    X_cb = concat([cb_base, engineered], axis=1)

    # OrdinalEncoder assigns the same sorted string codes as LabelEncoder for
    # known categories; -1 handles categories unseen in the fold's training data.
    categorical_codes = categorical.skb.apply(
        on_nonempty_block(
            OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
            )
        ),
        no_wrap=True,
    )
    xgb_base = concat([numeric, categorical_codes], axis=1).reindex(columns=X.columns)
    X_xgb = (
        concat([xgb_base, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored holdout. Use the same 20% split
    # fraction and seed inside the outer training fold instead, with identical
    # inner row indices for both models. The outer holdout is used only to score.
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
            "cat_features": categorical.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_fit = xgb_parts["X"]
    xgb_y_fit = xgb_parts.get("y", y)
    xgb_pred = xgb_fit.skb.apply(
        AllRoundsXGBRegressor(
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
        y=xgb_y_fit,
        fit_kwargs={
            "eval_set": [
                (xgb_fit, xgb_y_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the single 50/50 ensemble with R² on the original holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
