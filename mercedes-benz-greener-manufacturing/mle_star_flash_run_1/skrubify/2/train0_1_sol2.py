import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


class GetXY(TransformerMixin, BaseEstimator):
    """Split the outer fold's training rows for early stopping."""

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


class DMatrixXGBRegressor(xgb.XGBRegressor):
    """Keep the DMatrix input and full-booster prediction of xgb.train."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all fitted rounds, including patience rounds
        # after best_iteration. XGBRegressor.predict defaults to the best round.
        return self.get_booster().predict(xgb.DMatrix(X))


def average_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. The optional test read and submission are omitted; the
    #    category vocabulary is learned from training rows, not from test.csv.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 scored hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record both preprocessing branches, preserving the original dtype
    #    test and feature order. CatBoost receives native categorical strings.
    categorical = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = X.skb.select(categorical).columns
    cat_names = cat_columns.tolist()
    string_dtypes = X.dtypes.where(~X.columns.isin(cat_columns), "str").to_dict()
    X_cb = X.astype(string_dtypes)

    # OrdinalEncoder assigns the same sorted integer ranks as LabelEncoder for
    # the fitted string vocabulary. Fit it on outer training rows only, rather
    # than including scored rows or test.csv; unseen strings receive -1.
    X_xgb = (
        X_cb.skb.apply(
            OrdinalEncoder(
                dtype=np.int64, handle_unknown="use_encoded_value", unknown_value=-1
            ).set_output(transform="pandas"),
            cols=categorical,
        )
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original early-stopped on the scored hold-out. Keep the patience
    # and round limits, but use matching inner splits of the outer training
    # rows so neither booster sees the scored rows during fitting.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
    X_cb_fit, y_cb_fit = cb_parts["X"], cb_parts.get("y", y)
    X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = X_cb_fit.skb.apply(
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
        y=y_cb_fit,
        fit_kwargs={
            "cat_features": cat_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_xgb_fit.skb.apply(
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
        y=y_xgb_fit,
        fit_kwargs={
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_pred.skb.apply_func(
        average_predictions, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the single blended prediction on the hold-out set by mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
