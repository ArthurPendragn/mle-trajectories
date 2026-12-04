import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.random_projection import GaussianRandomProjection
from skrub import selectors as s


class DropConstantNumerics(TransformerMixin, BaseEstimator):
    """Learn only numeric constant-column removal on this fold's training rows."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
        constants = numeric.columns[numeric.nunique() <= 1]
        self.columns_ = X.columns.drop(constants)
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DropDuplicateNumerics(TransformerMixin, BaseEstimator):
    """Learn the source tuple-equivalent duplicate filter after constants."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
        # Distinct boxed float NaNs in the source tuple keys do not compare
        # equal. Retain every column with missing values, as in the raw plan.
        comparable = numeric.loc[:, numeric.notna().all(axis=0)]
        duplicates = comparable.columns[comparable.astype(object).T.duplicated()]
        self.columns_ = X.columns.drop(duplicates)
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DecompositionBlock(TransformerMixin, BaseEstimator):
    """Fit one decomposition and preserve its training-time fit_transform."""

    def __init__(self, estimator, prefix, max_components=8, optional=False):
        self.estimator = estimator
        self.prefix = prefix
        self.max_components = max_components
        self.optional = optional

    def _frame(self, values, index):
        return pd.DataFrame(values, index=index).add_prefix(self.prefix)

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        width = X.shape[1]
        if width == 0:
            return pd.DataFrame(index=X.index)

        # The original cap is 8, but the actual width depends on which
        # numeric columns survive filtering in this fold.
        n_components = (
            min(self.max_components, max(2, width - 1)) if width > 1 else 1
        )
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X)
        except Exception:
            if not self.optional:
                raise
            return pd.DataFrame(index=X.index)

        self.estimator_ = estimator
        return self._frame(values, X.index)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return self._frame(self.estimator_.transform(X), X.index)


class CategoryCounts(TransformerMixin, BaseEstimator):
    """Learn source counts on fold-training plus the external test reference."""

    def fit(self, X, y=None, *, test_values=None):
        combined = X if test_values is None else pd.concat(
            [X, test_values.reindex(columns=X.columns)], ignore_index=True
        )
        # value_counts excludes missing categories, exactly as the source.
        self.counts_ = combined.melt(
            var_name="column", value_name="category"
        ).value_counts(sort=False)
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        keys = pd.MultiIndex.from_frame(
            X.melt(var_name="column", value_name="category")
        )
        values = self.counts_.reindex(keys, fill_value=0).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape, order="F"), index=X.index, columns=X.columns
        ).add_prefix("freq_")


class FoldReferenceLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder vocabulary from fold-training plus test."""

    def fit(self, X, y=None, *, test_values=None):
        def fit_column(column):
            if test_values is not None and column.name in test_values.columns:
                # Preserve the source list/set path: its dtype coercion also
                # determines how LabelEncoder treats missing string values.
                values = list(set(column).union(set(test_values[column.name])))
            else:
                values = column
            return LabelEncoder().fit(values)

        self.encoders_ = X.apply(fit_column, result_type="reduce")
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X

        def encode_column(column):
            encoder = self.encoders_[column.name]
            # LabelEncoder.transform casts to classes_.dtype before encoding.
            # Unknown outer-held-out levels keep the fold-local -1 fallback.
            values = np.asarray(column, dtype=encoder.classes_.dtype)
            codes = pd.Index(encoder.classes_).get_indexer(values)
            return pd.Series(codes, index=column.index, name=column.name)

        return X.apply(encode_column)


class GetXY(TransformerMixin, BaseEstimator):
    """Split only the outer fold's training rows for early stopping."""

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


class NativeXGBRegressor(RegressorMixin, BaseEstimator):
    """Adapt xgb.train without changing DMatrix or booster prediction semantics."""

    def __init__(self, params, n_estimators, early_stopping_rounds):
        self.params = params
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y, *, eval_set):
        dtrain = xgb.DMatrix(X, label=y)
        X_val, y_val = eval_set[0]
        dval = xgb.DMatrix(X_val, label=y_val)
        self.booster_ = xgb.train(
            self.params,
            dtrain,
            num_boost_round=self.n_estimators,
            evals=[(dtrain, "train"), (dval, "val")],
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=False,
        )
        return self

    def predict(self, X):
        # Native Booster.predict uses every retained tree, not best_iteration.
        return self.booster_.predict(xgb.DMatrix(X))


def blend_predictions(catboost_pred, xgboost_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_pred + 0.5 * xgboost_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Record both documented input reads. The test table contributes only
    # source reference vocabularies/counts; omit test predictions/submissions.
    # Drop the environment-only exists guard, not the reference contribution.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)
    test = test.drop(columns=["ID"], errors="ignore")

    # 2. Mark the raw target and reproduce the original 80/20 scored split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Fit independent filters and decompositions on outer-training rows.
    # Counts and vocabularies retain external test rows, excluding scored rows.
    is_numeric = s.filter(pd.api.types.is_numeric_dtype)
    # Keep independent learned filters as separate timing nodes.
    base = X.skb.apply(DropConstantNumerics(), no_wrap=True)
    base = base.skb.apply(DropDuplicateNumerics(), no_wrap=True)
    numeric = base.skb.select(is_numeric).fillna(0)
    categorical = base.skb.select(~is_numeric).astype(str)
    cat_names = categorical.columns.tolist()

    stats = numeric[[]].assign(
        row_active_sum=numeric.sum(axis=1),
        row_active_mean=numeric.mean(axis=1),
        row_active_std=numeric.std(axis=1),
    )
    # The original added no statistics or embeddings when no numeric columns
    # survived. The decomposition nodes also return empty frames in that case.
    stats = stats.iloc[:, : 3 * (numeric.shape[1] > 0)]

    svd = numeric.skb.apply(
        DecompositionBlock(TruncatedSVD(random_state=42), "svd_"),
        no_wrap=True,
    )
    pca = numeric.skb.apply(
        DecompositionBlock(PCA(random_state=42), "pca_"),
        no_wrap=True,
    )
    ica = numeric.skb.apply(
        DecompositionBlock(
            FastICA(random_state=42, max_iter=500, tol=1e-3),
            "ica_",
            optional=True,
        ),
        no_wrap=True,
    )
    grp = numeric.skb.apply(
        DecompositionBlock(
            GaussianRandomProjection(eps=0.1, random_state=42), "grp_"
        ),
        no_wrap=True,
    )
    reference_categories = test[categorical.columns].astype(str)
    counts = categorical.skb.apply(
        CategoryCounts(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_categories},
    )
    engineered = stats.skb.concat([svd, pca, ica, grp, counts], axis=1)

    cat_dtypes = categorical.columns.skb.apply_func(dict.fromkeys, str)
    X_cb = base.astype(cat_dtypes).skb.concat([engineered], axis=1)

    cat_codes = categorical.skb.apply(
        FoldReferenceLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"test_values": reference_categories},
    )
    xgb_base = (
        base.drop(columns=cat_names)
        .skb.concat([cat_codes], axis=1)
        .reindex(columns=base.columns)
    )
    X_xgb = (
        xgb_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # The original stopped on the same rows it scored. Use the same 20% split
    # fraction inside the outer training fold instead, retaining both models'
    # iteration budgets and 50-round patience. Both branches use the same rows.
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
            "cat_features": cat_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = xgb_parts["X"].skb.apply(
        NativeXGBRegressor(
            params={
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "learning_rate": 0.008,
                "max_depth": 3,
                "subsample": 0.75,
                "colsample_bytree": 0.7,
                "alpha": 2.0,
                "lambda": 5.0,
                "random_state": 42,
                "tree_method": "hist",
            },
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=xgb_parts.get("y", y),
        fit_kwargs={"eval_set": [(xgb_parts["X_val"], xgb_parts["y_val"])]},
    )
    pred = cb_pred.skb.apply_func(
        blend_predictions, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the original equal-weight ensemble with R² on the single holdout.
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
