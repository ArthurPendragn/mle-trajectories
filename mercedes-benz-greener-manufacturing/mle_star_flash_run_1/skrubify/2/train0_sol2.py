import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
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


class NativeDMatrixXGBRegressor(xgb.XGBRegressor):
    """Keep the original DMatrix training and native Booster prediction."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all retained trees, including those grown after
        # the best iteration. XGBRegressor.predict defaults to the best iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load training data. Omit the optional test read and submission output;
    # neither is needed for validation, and test rows should not fit the encoder.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Prepare each model's features, retaining the original column order.
    non_numeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    categorical = X.skb.select(non_numeric)
    cat_features = categorical.columns.tolist()
    # Keep CSV missing values as the literal "nan" category even on pandas
    # versions where astype(str) preserves missing values.
    strings = categorical.astype(str).fillna("nan")
    X_cb = X.skb.drop(non_numeric).skb.concat([strings], axis=1)[X.columns]

    # OrdinalEncoder gives the same sorted, zero-based codes as per-column
    # LabelEncoder on known strings. Fit only on outer training rows, not on
    # validation or test rows; categories unseen during fitting get code -1.
    X_xgb = X_cb.skb.apply(
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        cols=non_numeric,
        unsupervised=True,
    )
    X_xgb = X_xgb[X.columns].apply(pd.to_numeric, errors="coerce").fillna(0)

    # The original early-stopped on the scored holdout. Keep the 50-round
    # patience, but carve out a separate 20% eval set from the outer training
    # rows. The same seed gives both models the same inner split.
    cb_parts = X_cb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_parts = X_xgb.skb.apply(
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
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    X_xgb_fit = xgb_parts["X"]
    y_xgb_fit = xgb_parts.get("y", y)
    xgb_pred = X_xgb_fit.skb.apply(
        NativeDMatrixXGBRegressor(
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

    pred = cb_pred.skb.apply_func(blend_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score the equal-weight ensemble once on the outer holdout using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
