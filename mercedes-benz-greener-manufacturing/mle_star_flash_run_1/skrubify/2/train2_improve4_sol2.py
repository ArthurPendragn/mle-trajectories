import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from skrub import selectors as s
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, ShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


class DropConstantColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.keep_ = X.columns[X.nunique(dropna=False) > 1]
        return self

    def transform(self, X):
        return X.loc[:, self.keep_]


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.keep_ = X.columns[~X.T.duplicated(keep="first")]
        return self

    def transform(self, X):
        return X.loc[:, self.keep_]


def is_numeric_column(column):
    return pd.api.types.is_numeric_dtype(column.dtype)


def category_pairs(X):
    # Positional feature keys keep otherwise identical values in different
    # columns separate. melt emits one block of rows per input column.
    return X.set_axis(pd.RangeIndex(X.shape[1]), axis=1).melt(
        var_name="feature", value_name="category"
    )


def encode_categories(X, mapping, fallback, suffix):
    keys = pd.MultiIndex.from_frame(category_pairs(X))
    values = mapping.reindex(keys).fillna(fallback).to_numpy()
    return pd.DataFrame(
        values.reshape(X.shape[1], len(X)).T,
        index=X.index,
        columns=X.columns + suffix,
    )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        counts = category_pairs(X).groupby(
            ["feature", "category"], sort=False, dropna=False
        ).size()
        self.mapping_ = counts / len(X)
        return self

    def transform(self, X):
        return encode_categories(X, self.mapping_, 0.0, "_freq")


class OOFTargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, smooth_weight=10.0, n_splits=5, random_state=42):
        self.smooth_weight = smooth_weight
        self.n_splits = n_splits
        self.random_state = random_state

    def _mapping(self, X, y):
        pairs = category_pairs(X).assign(target=np.tile(y, X.shape[1]))
        stats = pairs.groupby(
            ["feature", "category"], sort=False, dropna=False
        )["target"].agg(["count", "mean"])
        return (
            stats["count"] * stats["mean"] + self.smooth_weight * self.prior_
        ) / (stats["count"] + self.smooth_weight)

    def fit(self, X, y):
        if X.shape[1]:
            y = np.asarray(y)
            self.prior_ = np.mean(y)
            self.mapping_ = self._mapping(X, y)
        return self

    def fit_transform(self, X, y):
        if not X.shape[1]:
            return X
        y = np.asarray(y)
        self.fit(X, y)
        # The smoothing prior uses all of this outer fold's training targets,
        # as in the original inner OOF recipe, but never the outer hold-out.
        inner = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        parts = []
        for tr, val in inner.split(X, y):
            mapping = self._mapping(X.iloc[tr], y[tr])
            parts.append(
                encode_categories(X.iloc[val], mapping, self.prior_, "_oof_te")
            )
        return pd.concat(parts).reindex(X.index)

    def transform(self, X):
        if not X.shape[1]:
            return X
        return encode_categories(X, self.mapping_, self.prior_, "_oof_te")


class FitIfColumns(TransformerMixin, BaseEstimator):
    """Apply one named-output sklearn transform, or preserve an empty block."""

    def __init__(self, estimator):
        self.estimator = estimator

    def _initialize(self, X):
        self.estimator_ = (
            clone(self.estimator).set_output(transform="pandas")
            if X.shape[1]
            else None
        )

    def fit(self, X, y=None):
        self._initialize(X)
        if self.estimator_ is not None:
            self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        return X if self.estimator_ is None else self.estimator_.fit_transform(X)

    def transform(self, X):
        return X if self.estimator_ is None else self.estimator_.transform(X)


class LatentProjection(TransformerMixin, BaseEstimator):
    """Fit one decomposition and name its output columns."""

    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _initialize(self, X):
        # Six is the original cap. Keep the width-dependent rule because
        # fold-local column filtering and one-hot encoding can change width.
        width = X.shape[1]
        n_components = min(6, max(2, width - 1)) if width > 1 else 1
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        self.columns_ = self.prefix + pd.RangeIndex(n_components).astype(str)

    def fit(self, X, y=None):
        self._initialize(X)
        self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        values = self.estimator_.fit_transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        values = self.estimator_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class GetXY(TransformerMixin, BaseEstimator):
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


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref=None, **kwargs):
        # Match the original xgb.train inputs rather than using QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all fitted rounds, including the patience tail.
        # The sklearn default instead stops prediction at best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(catboost_predictions, xgboost_predictions, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_predictions + 0.5 * xgboost_predictions


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read. Test predictions and the
    #    submission are omitted; test categories do not seed the fold's encoder.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the single scored
    #    train_test_split. The earlier four-model OOF blend was never scored
    #    or consumed by the final ensemble, so it is omitted.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit — learn column filters, encodings, medians and
    #    decompositions only from the outer training rows, not the full table.
    clean = X.skb.apply(DropConstantColumns(), no_wrap=True)
    clean = clean.skb.apply(DropDuplicateColumns(), no_wrap=True)
    numeric_selector = s.filter(is_numeric_column)
    numeric = clean.skb.select(numeric_selector)
    # Retain the original string representation of CSV missing values even
    # on pandas versions where astype(str) preserves missingness.
    categorical = clean.skb.select(~numeric_selector).astype(str).fillna("nan")
    empty = clean.iloc[:, :0]

    filled = numeric.fillna(0)
    nonzero = filled.ne(0).sum(axis=1).rename("active_non_zero_count").to_frame()
    positive = filled.gt(0).sum(axis=1).rename("active_positive_count").to_frame()
    counts = (numeric.shape[1] > 0).skb.if_else(
        nonzero.skb.concat([positive], axis=1), empty
    )

    frequency = categorical.skb.apply(FrequencyEncoder(), no_wrap=True)
    target_encoding = categorical.skb.apply(
        OOFTargetEncoder(smooth_weight=10.0, n_splits=5, random_state=42),
        y=y,
        no_wrap=True,
    )

    numeric_imputed = numeric.skb.apply(
        FitIfColumns(SimpleImputer(strategy="median", keep_empty_features=True)),
        no_wrap=True,
    ).fillna(0)
    numeric_scaled = numeric_imputed.skb.apply(
        FitIfColumns(StandardScaler()), no_wrap=True
    )
    one_hot = categorical.skb.apply(
        FitIfColumns(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        no_wrap=True,
    )
    decomposition_input = numeric_scaled.skb.concat([one_hot], axis=1)
    Z = (decomposition_input.shape[1] > 0).skb.if_else(
        decomposition_input, empty.assign(_zero=0.0)
    )

    pca = Z.skb.apply(
        LatentProjection(PCA(random_state=42), "latent_pca_"), no_wrap=True
    )
    svd = Z.skb.apply(
        LatentProjection(TruncatedSVD(random_state=42), "latent_svd_"), no_wrap=True
    )
    ica = Z.skb.apply(
        LatentProjection(
            FastICA(random_state=42, max_iter=400, tol=1e-3), "latent_ica_"
        ),
        no_wrap=True,
    )
    fa = Z.skb.apply(
        LatentProjection(FactorAnalysis(random_state=42, max_iter=300), "latent_fa_"),
        no_wrap=True,
    )
    engineered = counts.skb.concat(
        [frequency, target_encoding, pca, svd, ica, fa], axis=1
    )

    X_cb = numeric.skb.concat([categorical], axis=1)[clean.columns]
    X_cb = X_cb.skb.concat([engineered], axis=1)

    # OrdinalEncoder gives each column LabelEncoder's sorted string codes.
    # Categories unseen in the fold become missing, then follow the zero fill.
    ordinal = categorical.skb.apply(
        FitIfColumns(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        ),
        no_wrap=True,
    )
    X_xgb = numeric.skb.concat([ordinal], axis=1)[clean.columns]
    X_xgb = X_xgb.skb.concat([engineered], axis=1)
    X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)

    # The original early-stopped on the scored hold-out. Keep its 50-round
    # patience and use an aligned 80/20 split of the outer training rows instead.
    cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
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

    xgb_parts = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_fit, xgb_y_fit = xgb_parts["X"], xgb_parts.get("y", y)
    xgb_pred = xgb_fit.skb.apply(
        NativePredictionXGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=1500,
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

    # 4. Score the 50/50 blend with R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
