import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer fold's training rows into fit and early-stopping sets."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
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
    """Keep the original DMatrix path and native Booster prediction behavior."""

    def _create_dmatrix(self, ref=None, **kwargs):
        return xgb.DMatrix(**kwargs)

    def predict(self, X):
        # Native Booster.predict uses all retained trees, not just those up
        # to best_iteration as the sklearn XGBRegressor.predict usually does.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load training data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and preserve the original shared 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the two model branches.
    non_numeric = s.filter(lambda col: not is_numeric_dtype(col.dtype))
    cats = X.skb.select(non_numeric)
    cat_features = cats.columns.to_list()
    # Preserve the original stringification of missing CSV categories even
    # on pandas versions where astype(str) leaves missing values intact.
    cat_strings = cats.astype(str).fillna("nan")
    X_cb = (
        X.drop(columns=cat_features)
        .skb.concat([cat_strings], axis=1)
        .reindex(columns=X.columns)
    )

    # OrdinalEncoder gives the same sorted per-column codes as LabelEncoder
    # for known strings. Learn those codes on the outer training rows only,
    # rather than leaking the scored rows' vocabulary; unseen strings get -1.
    X_xgb = (
        X_cb.skb.apply(
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.int64,
            ).set_output(transform="pandas"),
            cols=non_numeric,
        )
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored hold-out. Keep the patience
    # and round limits, but reserve an inner 20% of the outer training rows
    # for early stopping so neither model sees the scored rows during fit.
    cb_parts = X_cb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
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
            # Pass the dtype-discovered names at fit time, rather than
            # hard-coding them or reading the CSV while building the plan.
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_parts = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)
    xgb_pred = X_xgb_fit.skb.apply(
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
        y=y_xgb_fit,
        fit_kwargs={
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    ensemble_pred = cb_pred.skb.apply_func(
        blend_predictions, xgb_pred, skrub.eval_mode()
    )
    variants = {
        "Full Ensemble (Baseline)": ensemble_pred,
        "Ablation 1 (CatBoost Only - Disabling XGBoost)": cb_pred,
        "Ablation 2 (XGBoost Only - Disabling CatBoost)": xgb_pred,
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score exactly the three original variants with R² on the same hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
