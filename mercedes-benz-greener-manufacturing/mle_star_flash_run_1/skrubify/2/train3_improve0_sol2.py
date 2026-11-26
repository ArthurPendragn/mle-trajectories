import itertools

import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class CategoricalPairInteractions(TransformerMixin, BaseEstimator):
    """Append the original named pairs in source-column order."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = X.copy()
        categorical = X.select_dtypes(exclude=["number", "bool"]).columns[:5]
        for left, right in itertools.combinations(categorical, 2):
            result[f"inter_{left}_{right}"] = (
                result[left].astype(str).fillna("nan")
                + "_"
                + result[right].astype(str).fillna("nan")
            )
        return result


class GetXY(TransformerMixin, BaseEstimator):
    """Split only the current fold's training rows for early stopping."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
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


class FullBoosterXGBRegressor(xgb.XGBRegressor):
    def predict(self, X):
        # The original used Booster.predict, which uses all retained trees.
        # XGBRegressor.predict would instead stop at best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read. Omit the optional test-file
    #    read, its existence guard, and submission generation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — keep the raw target and reproduce the original
    #    unstratified 80/20 holdout, including its exact validation rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two ensemble members.
    numeric = X.select_dtypes(include=["number", "bool"])
    matrix = numeric.fillna(0).to_numpy()
    with_sparsity = X.assign(
        row_active_sum=matrix.skb.apply_func(np.sum, axis=1),
        row_active_count=(matrix > 0).skb.apply_func(np.sum, axis=1),
        row_zero_count=(matrix == 0).skb.apply_func(np.sum, axis=1),
        row_mean=matrix.skb.apply_func(np.mean, axis=1),
        row_std=matrix.skb.apply_func(np.std, axis=1, ddof=0),
    )
    with_sparsity = (numeric.shape[1] > 0).skb.if_else(with_sparsity, X)
    features = with_sparsity.skb.apply(
        CategoricalPairInteractions(), no_wrap=True
    )

    numeric_features = features.select_dtypes(include=["number", "bool"])
    categorical_features = features.select_dtypes(exclude=["number", "bool"])
    cat_features = categorical_features.columns.tolist()
    # Keep CSV missing values as the literal "nan" category, including on
    # pandas versions where astype(str) preserves missing values.
    categorical_strings = categorical_features.astype(str).fillna("nan")
    X_cb = numeric_features.skb.concat([categorical_strings], axis=1)[
        features.columns
    ]

    # OrdinalEncoder gives the same sorted string codes as LabelEncoder for
    # known categories. Learn them on this fold's training rows only, not
    # from validation or test data; unseen categories receive -1.
    X_xgb = X_cb.skb.apply(
        OrdinalEncoder(
            dtype=np.int64,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ).set_output(transform="pandas"),
        cols=s.filter(lambda col: not pd.api.types.is_numeric_dtype(col)),
    )
    X_xgb = X_xgb[features.columns].apply(pd.to_numeric, errors="coerce").fillna(0)

    # The original early-stopped on the scored holdout. Keep the stopping
    # patience, but use a separate 80/20 split of the fold's training rows.
    # Using the same seed in both branches gives both models the same rows.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_pred = cb_parts["X"].skb.apply(
        CloneableCatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            bootstrap_type="Bernoulli",
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_pred = xgb_parts["X"].skb.apply(
        FullBoosterXGBRegressor(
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
        y=xgb_parts.get("y", y),
        fit_kwargs={
            # Validation remains last, so it drives XGBoost's early stopping.
            "eval_set": [
                (xgb_parts["X"], xgb_parts["y"]),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the original 50/50 blend with R² on the single holdout.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
