import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


def _union_frames(keys, values, test_keys, test_values):
    """Stack fold rows over test rows, aligned by index within each table."""
    values = values.reindex(index=keys.index)
    test_keys = test_keys.reindex(columns=keys.columns)
    test_values = test_values.reindex(columns=values.columns, index=test_keys.index)
    return (
        pd.concat([keys, test_keys], ignore_index=True),
        pd.concat([values, test_values], ignore_index=True),
    )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Normalized category counts from the fold union test.csv."""

    def fit(self, X, y=None, *, test_values):
        extra = test_values.reindex(columns=X.columns)
        combined = pd.concat([X, extra], ignore_index=True)
        self.frequencies_ = {
            col: combined[col].value_counts(normalize=True) for col in X.columns
        }
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        columns = {
            f"{col}_freq": X[col].map(freq).fillna(0).astype(np.float32)
            for col, freq in self.frequencies_.items()
        }
        return pd.DataFrame(columns, index=X.index)


class GroupMeanStd(TransformerMixin, BaseEstimator):
    """Per-category mean and std from the fold union test.csv.

    Columns alternate mean, std for each category/number pair, which is the
    order the original nested loop wrote. Both statistics are learned here so
    the interleave is not a second node.
    """

    def fit(self, X, y=None, *, numbers, test_categories, test_numbers):
        self.means_ = {}
        self.stds_ = {}
        self.pairs_ = []
        if X.shape[1] == 0 or numbers.shape[1] == 0:
            return self
        cats, nums = _union_frames(X, numbers, test_categories, test_numbers)
        for col in X.columns:
            grouped = nums.groupby(cats[col])
            means = grouped.mean()
            stds = grouped.std().fillna(0)
            for num in numbers.columns:
                self.means_[(col, num)] = means[num]
                self.stds_[(col, num)] = stds[num]
                self.pairs_.append((col, num))
        return self

    def fit_transform(self, X, y=None, *, numbers, test_categories, test_numbers):
        return self.fit(
            X,
            y,
            numbers=numbers,
            test_categories=test_categories,
            test_numbers=test_numbers,
        ).transform(X)

    def transform(self, X):
        columns = {}
        for col, num in self.pairs_:
            columns[f"grp_{col}_{num}_mean"] = (
                X[col].map(self.means_[(col, num)]).fillna(0).astype(np.float32)
            )
            columns[f"grp_{col}_{num}_std"] = (
                X[col].map(self.stds_[(col, num)]).fillna(0).astype(np.float32)
            )
        return pd.DataFrame(columns, index=X.index)


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Learn sorted string-label codes from the fold and the test vocabulary."""

    def fit(self, X, y=None, *, test_values):
        self.encoder_ = None
        if X.shape[1] == 0:
            return self

        extra = test_values.reindex(columns=X.columns)
        combined = pd.concat([X, extra], ignore_index=True)
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        ).fit(combined.to_numpy(dtype=object, na_value=np.nan))

        # A genuine missing value sorts last, as in LabelEncoder. NaNs added
        # only to align absent test columns must not become learned labels.
        seen_missing = X.isna().any() | test_values.isna().any().reindex(
            X.columns, fill_value=False
        )
        last_codes = pd.Series(self.encoder_.categories_, index=X.columns).str.len() - 1
        self.missing_codes_ = last_codes.where(seen_missing, -1)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if self.encoder_ is None:
            return X
        codes = self.encoder_.transform(X.to_numpy(dtype=object, na_value=np.nan))
        return (
            pd.DataFrame(codes, index=X.index, columns=X.columns)
            .fillna(self.missing_codes_)
            .astype(np.int64)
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
    # 1. Load data. test.csv contributes to frequency maps, group mean/std, and
    #    the XGBoost vocabulary. Test prediction and the submission are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features. Frequency maps, group mean/std, and label codes are
    #    fit on the outer training rows union test.csv. The scored hold-out is
    #    not part of that fit. Row-wise numeric summaries stay row-local.
    numeric = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    raw_cats = X.skb.select(~numeric)
    numbers = X.skb.select(numeric).apply(pd.to_numeric, errors="coerce")
    # Preserve the literal "nan" category when pandas' string dtype retains NA.
    cats = raw_cats.astype(str).fillna("nan")
    test_cats = test_data[cats.columns].astype(str).fillna("nan")
    test_numbers = test_data[numbers.columns].apply(pd.to_numeric, errors="coerce")

    frequency = cats.skb.apply(
        FrequencyEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_cats},
    )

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
    group_features = key_cats.skb.apply(
        GroupMeanStd(),
        no_wrap=True,
        fit_transform_kwargs={
            "numbers": key_numbers,
            "test_categories": test_cats[key_cats.columns],
            "test_numbers": test_numbers[key_numbers.columns],
        },
    )
    engineered = frequency.skb.concat([row_stats, group_features], axis=1)

    raw_numeric = X.drop(columns=raw_cats.columns)
    cb_base = raw_numeric.skb.concat([cats], axis=1).reindex(columns=X.columns)
    X_cb = cb_base.skb.concat([engineered], axis=1)

    # OrdinalEncoder assigns the same sorted string codes as per-column
    # LabelEncoder. A hold-out-only string, absent from the fold and from
    # test.csv, gets -1.
    encoded = cats.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_cats},
    )
    xgb_base = raw_numeric.skb.concat([encoded], axis=1).reindex(columns=X.columns)
    X_xgb = (
        xgb_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored hold-out. Keep that hold-out
    # untouched and use the same inner 80/20 split for both models, drawn only
    # from the outer training rows.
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
