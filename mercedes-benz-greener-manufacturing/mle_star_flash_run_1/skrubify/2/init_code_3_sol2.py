import pandas as pd
import skrub
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import ShuffleSplit, train_test_split
from skrub import selectors as s


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the outer training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return {"X": X_fit, "X_val": X_val, "y": y_fit, "y_val": y_val}

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


def record_model(X, y, X_val, y_val, cat_features):
    """Record CatBoost on the fit rows, with their unchanged target values."""
    model = CloneableCatBoostRegressor(
        iterations=1200,
        learning_rate=0.02,
        depth=4,
        l2_leaf_reg=5.0,
        subsample=0.8,
        random_seed=42,
        eval_metric="RMSE",
        verbose=False,
    )
    return X.skb.apply(
        model,
        y=y,
        fit_kwargs={
            "cat_features": cat_features,
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit the optional test
    #    read and submission output because they do not affect validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep the original hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — cast only non-numeric columns to strings,
    #    preserving column order. Supply their names to CatBoost at fit time.
    categorical = X.skb.select(
        s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    )
    cat_features = categorical.columns.tolist()
    string_dtypes = cat_features.skb.apply_func(dict.fromkeys, str)
    features = X.astype(string_dtypes)

    # The original early-stopped on the scored hold-out. Instead, reserve 20%
    # of the outer training rows for early stopping. GetXY selects rows from
    # the raw target without changing its values or the prediction scale.
    parts = features.skb.apply(GetXY(), y=y, no_wrap=True)
    pred = record_model(
        parts["X"],
        parts.get("y", y),
        parts["X_val"],
        parts["y_val"],
        cat_features,
    )

    # 4. Score R² on the original hold-out using the splitter on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}"
        )
