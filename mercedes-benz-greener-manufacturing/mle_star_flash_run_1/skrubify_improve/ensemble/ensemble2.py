import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from pandas.api.types import is_numeric_dtype
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


class DropDuplicateNumericColumns(TransformerMixin, BaseEstimator):
    """Keep the first nonconstant numeric column for each original tuple key."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(is_numeric_dtype)]
        seen = set()
        duplicates = set()
        for name, column in numeric.items():
            # Match the original tuple comparison, including its NaN behavior.
            key = tuple(column.values)
            if key in seen:
                duplicates.add(name)
            else:
                seen.add(key)
        self.columns_ = X.columns[~X.columns.isin(duplicates)]
        return self

    def transform(self, X):
        return X[self.columns_]


class NumericEmbedding(TransformerMixin, BaseEstimator):
    """Fit one projection with the component count set by the retained columns."""

    def __init__(self, prefix):
        self.prefix = prefix

    def _make_estimator(self, n_components):
        params = {"n_components": n_components, "random_state": 42}
        if self.prefix == "pca":
            return PCA(**params)
        if self.prefix == "svd":
            return TruncatedSVD(**params)
        if self.prefix == "ica":
            return FastICA(max_iter=1000, tol=1e-3, **params)
        if self.prefix == "grp":
            return GaussianRandomProjection(eps=0.1, **params)
        return SparseRandomProjection(dense_output=True, **params)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        self.columns_ = []
        width = X.shape[1]
        if width == 0:
            return X.iloc[:, :0]

        n_components = min(10, max(2, width - 1)) if width > 1 else 1
        estimator = self._make_estimator(n_components)
        try:
            values = estimator.fit_transform(X)
        except Exception:
            if self.prefix != "ica":
                raise
            # The original omits the ICA block when fitting it fails.
            return X.iloc[:, :0]

        self.estimator_ = estimator
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return pd.DataFrame(
            self.estimator_.transform(X), index=X.index, columns=self.columns_
        )


class CategoryFrequencies(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        self.counts_ = {}
        for name, column in X.items():
            values = column
            if name in test_values.columns:
                values = pd.concat(
                    [column, test_values[name].astype(str)], ignore_index=True
                )
            self.counts_[name] = values.value_counts()
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        return pd.DataFrame(
            {
                f"freq_{name}": X[name].map(counts).fillna(0)
                for name, counts in self.counts_.items()
            },
            index=X.index,
        )


class TreeCategoryLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        self.vocabularies_ = {}
        for name, column in X.items():
            values = column
            if name in test_values.columns:
                values = pd.concat(
                    [column, test_values[name].astype(str)], ignore_index=True
                )
            self.vocabularies_[name] = pd.Index(LabelEncoder().fit(values).classes_)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        # Keep LabelEncoder's numbering for known levels. Validation-only
        # levels are unseen with a fold-local vocabulary and receive -1.
        return pd.DataFrame(
            {
                name: vocabulary.get_indexer(X[name])
                for name, vocabulary in self.vocabularies_.items()
            },
            index=X.index,
        )


class DenseCategoricalOneHot(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.encoder_.fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X.iloc[:, :0]
        return pd.DataFrame(
            self.encoder_.transform(X),
            index=X.index,
            columns=self.encoder_.get_feature_names_out(),
        )


def make_base_models(fold):
    seed = 42 + fold
    return (
        xgb.XGBRegressor(
            n_estimators=350,
            learning_rate=0.015,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=seed,
            tree_method="hist",
            verbosity=0,
        ),
        CatBoostRegressor(
            iterations=500,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            verbose=False,
        ),
        lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.02,
            max_depth=3,
            num_leaves=7,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        ),
        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        BayesianRidge(
            max_iter=1000,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
        ),
        HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
    )


TREE_PREFIX = "tree__"
LINEAR_PREFIX = "linear__"
LATENT_PREFIX = "latent__"


class OOFStackedBlend(RegressorMixin, BaseEstimator):
    """Train the inner OOF stack and retain all five models per base learner."""

    @staticmethod
    def _unpack_features(X):
        tree = X.loc[:, X.columns.str.startswith(TREE_PREFIX)].rename(
            columns=lambda name: name.removeprefix(TREE_PREFIX)
        )
        linear = X.loc[:, X.columns.str.startswith(LINEAR_PREFIX)].to_numpy()
        latent = X.loc[:, X.columns.str.startswith(LATENT_PREFIX)].to_numpy()
        return tree, linear, latent

    def fit(self, X, y):
        tree, linear, latent = self._unpack_features(X)

        inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
        num_models = 6
        oof = np.zeros((len(y), num_models), dtype=np.float32)
        self.fold_models_ = []
        self.n_splits_ = inner_cv.n_splits

        # This loop builds OOF meta-features within the outer training rows.
        # Its holdouts are not the rows on which skrub reports the score.
        for fold, (inner_train, inner_holdout) in enumerate(inner_cv.split(tree, y)):
            models = make_base_models(fold)
            fold_targets = y.iloc[inner_train]
            for j, model in enumerate(models):
                if j < 3:
                    X_train = tree.iloc[inner_train]
                    X_holdout = tree.iloc[inner_holdout]
                else:
                    X_train = linear[inner_train]
                    X_holdout = linear[inner_holdout]
                model.fit(X_train, fold_targets)
                oof[inner_holdout, j] = model.predict(X_holdout)
            self.fold_models_.append(models)

        self.meta_learner_ = RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5)
        self.meta_learner_.fit(np.column_stack([oof, latent]), y)

        def loss(weights):
            residuals = y - oof @ weights
            return np.mean(residuals**2)

        initial_weights = np.ones(num_models) / num_models
        result = minimize(
            loss,
            initial_weights,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * num_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x if result.success else initial_weights
        self.target_min_, self.target_max_ = y.min(), y.max()
        return self

    def predict(self, X):
        tree, linear, latent = self._unpack_features(X)
        base_preds = np.zeros((len(X), 6), dtype=np.float32)

        for models in self.fold_models_:
            for j, model in enumerate(models):
                features = tree if j < 3 else linear
                base_preds[:, j] += model.predict(features) / self.n_splits_

        meta_preds = self.meta_learner_.predict(np.column_stack([base_preds, latent]))
        blend_preds = base_preds @ self.weights_
        return np.clip(
            0.70 * meta_preds + 0.30 * blend_preds,
            self.target_min_,
            self.target_max_,
        )


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. test.csv is concatenated into frequency
    # maps and label vocabularies. Test prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the unmodified target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Build the tree, linear, and latent feature blocks. Projections,
    # one-hot, and column filters refit on the outer training rows. Frequency
    # maps and label codes also include test rows. Hold-out rows stay out.
    filtered = X.skb.select(
        s.filter(lambda column: not is_numeric_dtype(column) or column.nunique() > 1)
    ).skb.apply(DropDuplicateNumericColumns(), no_wrap=True)
    numeric_mask = filtered.dtypes.map(is_numeric_dtype)
    numeric = filtered[filtered.columns[numeric_mask]]
    categorical = filtered[filtered.columns[~numeric_mask]].astype(str)

    numeric_clean = numeric.fillna(0).astype(np.float32)
    empty_numeric = numeric_clean.iloc[:, :0]
    row_stats = empty_numeric.assign(
        row_active_sum=numeric_clean.sum(axis=1),
        row_active_mean=numeric_clean.mean(axis=1),
        row_active_std=numeric_clean.std(axis=1),
    )
    row_stats = (numeric_clean.shape[1] > 0).skb.if_else(row_stats, empty_numeric)

    pca = numeric_clean.skb.apply(NumericEmbedding("pca"), no_wrap=True)
    svd = numeric_clean.skb.apply(NumericEmbedding("svd"), no_wrap=True)
    ica = numeric_clean.skb.apply(NumericEmbedding("ica"), no_wrap=True)
    grp = numeric_clean.skb.apply(NumericEmbedding("grp"), no_wrap=True)
    srp = numeric_clean.skb.apply(NumericEmbedding("srp"), no_wrap=True)
    shared_columns = test_data.columns.intersection(categorical.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    frequencies = categorical.skb.apply(
        CategoryFrequencies(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    engineered = row_stats.skb.concat([pca, svd, ica, grp, srp, frequencies], axis=1)

    labels = categorical.skb.apply(
        TreeCategoryLabels(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    tree_base = numeric.skb.concat([labels], axis=1)[filtered.columns]
    tree = (
        tree_base.skb.concat([engineered], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    one_hot = categorical.skb.apply(DenseCategoricalOneHot(), no_wrap=True)
    linear = (
        one_hot.skb.concat([numeric, engineered], axis=1)
        .astype(np.float32)
        .skb.apply(RobustScaler().set_output(transform="pandas"), no_wrap=True)
    )

    latent_order = skrub.as_data_op(
        pd.Index(["pca_0", "pca_1", "pca_2", "row_active_sum"])
    )
    latent_cols = latent_order.intersection(engineered.columns, sort=False)
    latent = engineered[latent_cols].skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )

    # Use flat, prefixed column names so the estimator can recover each block
    # without relying on a pandas MultiIndex surviving the DataOps boundary.
    features = tree.add_prefix(TREE_PREFIX).skb.concat(
        [linear.add_prefix(LINEAR_PREFIX), latent.add_prefix(LATENT_PREFIX)],
        axis=1,
    )
    pred = features.skb.apply(OOFStackedBlend(), no_wrap=True, y=y)

    # 4. Score the one outer holdout with the original R² metric.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
