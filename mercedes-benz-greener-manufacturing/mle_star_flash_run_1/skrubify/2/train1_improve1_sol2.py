import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = {
            col: X[col].value_counts(normalize=True) for col in X.columns
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"{col}_freq": X[col].map(freq).fillna(0).astype(np.float32)
                for col, freq in self.frequencies_.items()
            },
            index=X.index,
        )


class GroupStatisticEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, statistic):
        self.statistic = statistic

    def fit(self, X, y=None, *, numbers):
        self.statistics_ = {
            col: numbers.groupby(X[col]).agg(self.statistic)
            for col in X.columns
        }
        return self

    def fit_transform(self, X, y=None, *, numbers):
        return self.fit(X, y, numbers=numbers).transform(X)

    def transform(self, X):
        return pd.DataFrame(
            {
                f"grp_{cat}_{num}_{self.statistic}": (
                    X[cat].map(stats[num]).fillna(0).astype(np.float32)
                )
                for cat, stats in self.statistics_.items()
                for num in stats.columns
            },
            index=X.index,
        )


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


class DMatrixXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Preserve the native script's DMatrix rather than using QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses all retained rounds, including any rounds
        # after the best iteration. XGBRegressor.predict would stop at the best.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. The optional test read and the submission code are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features. Frequency maps, group statistics, and label
    #    vocabularies now learn only from outer training rows, not from the full
    #    training table plus the optional test table.
    numeric = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    raw_cats = X.skb.select(~numeric)
    numbers = X.skb.select(numeric).apply(pd.to_numeric, errors="coerce")
    # Preserve the literal "nan" category when pandas' string dtype retains NA.
    cats = raw_cats.astype(str).fillna("nan")

    frequency = cats.skb.apply(FrequencyEncoder(), no_wrap=True)

    row_stats = numbers.iloc[:, :0].assign(
        row_mean=numbers.mean(axis=1).astype(np.float32),
        row_std=numbers.std(axis=1).fillna(0).astype(np.float32),
        row_sum=numbers.sum(axis=1).astype(np.float32),
        row_min=numbers.min(axis=1).astype(np.float32),
        row_max=numbers.max(axis=1).astype(np.float32),
        row_nonzero_count=(numbers != 0).sum(axis=1).astype(np.float32),
        row_null_count=numbers.isna().sum(axis=1).astype(np.float32),
    )
    row_stats = row_stats.iloc[:, : (7 * (numbers.shape[1] > 1))]

    cardinalities = raw_cats.nunique()
    key_cat_cols = cardinalities[cardinalities < 100].index[:4]
    key_cats = cats[key_cat_cols]
    key_numbers = numbers.iloc[:, :4]
    group_mean = key_cats.skb.apply(
        GroupStatisticEncoder("mean"),
        no_wrap=True,
        fit_transform_kwargs={"numbers": key_numbers},
    )
    group_std = key_cats.skb.apply(
        GroupStatisticEncoder("std"),
        no_wrap=True,
        fit_transform_kwargs={"numbers": key_numbers},
    )
    # Restore the original alternating mean/std order for each category/number pair.
    group_order = skrub.deferred(np.column_stack)(
        [group_mean.columns, group_std.columns]
    ).ravel()
    group_features = skrub.deferred(pd.concat)(
        [group_mean, group_std], axis=1
    )[group_order]
    engineered = skrub.deferred(pd.concat)(
        [frequency, row_stats, group_features], axis=1
    )

    raw_numeric = X.drop(columns=raw_cats.columns)
    cb_base = skrub.deferred(pd.concat)([raw_numeric, cats], axis=1)[X.columns]
    X_cb = skrub.deferred(pd.concat)([cb_base, engineered], axis=1)

    # OrdinalEncoder assigns the same sorted string codes as per-column
    # LabelEncoder. Unseen categories now use the existing zero-fill path.
    encoded_cats = (cats.shape[1] > 0).skb.if_else(
        cats.skb.apply(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
            .set_output(transform="pandas"),
            no_wrap=True,
        ),
        cats,
    )
    xgb_base = skrub.deferred(pd.concat)(
        [raw_numeric, encoded_cats], axis=1
    )[X.columns]
    X_xgb = (
        skrub.deferred(pd.concat)([xgb_base, engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored hold-out. Keep that hold-out
    # untouched and use the same inner 80/20 split for both models, drawn only
    # from the outer training rows. This changes the original leaky score.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_fit, cb_y_fit = cb_parts["X"], cb_parts.get("y", y)
    xgb_fit, xgb_y_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = cb_fit.skb.apply(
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
        y=cb_y_fit,
        fit_kwargs={
            "cat_features": raw_cats.columns.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_fit.skb.apply(
        DMatrixXGBRegressor(
            n_estimators=1500,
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

    # 4. Score the equal-weight ensemble by R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
