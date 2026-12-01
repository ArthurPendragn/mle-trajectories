import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


class NumericColumnPruner(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        valid = X.loc[:, X.nunique() > 1]
        keys = tuple(map(tuple, valid.to_dict(orient="series").values()))
        # Match the original tuple equality and keep the first column for
        # each key, in the original column order.
        first_positions = dict(zip(reversed(keys), range(len(keys) - 1, -1, -1)))
        self.columns_ = valid.columns[sorted(first_positions.values())]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = X.apply(pd.Series.value_counts) if X.shape[1] else X.copy()
        return self

    def transform(self, X):
        if not X.shape[1]:
            return X.copy()
        return X.apply(
            lambda col: col.map(self.counts_[col.name]).fillna(0).astype(np.int64)
        ).add_prefix("frequency_")


class CategoricalBlock(TransformerMixin, BaseEstimator):
    def __init__(self, encoder, prefix):
        self.encoder = encoder
        self.prefix = prefix

    def fit(self, X, y=None):
        self.encoder_ = clone(self.encoder).fit(X) if X.shape[1] else None
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return pd.DataFrame(index=X.index)
        values = self.encoder_.transform(X)
        names = pd.RangeIndex(values.shape[1]).astype(str).map(self.prefix.__add__)
        return pd.DataFrame(values, index=X.index, columns=names)


class DecompositionBlock(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _make_estimator(self, X):
        # The post-pruning width cannot be inferred from the source. Resolve
        # the original component-count formula on the outer training rows.
        n_components = min(10, max(2, X.shape[1] - 1))
        return clone(self.estimator).set_params(n_components=n_components)

    def _as_frame(self, values, index):
        if issparse(values):
            values = values.toarray()
        names = pd.RangeIndex(values.shape[1]).astype(str).map(self.prefix.__add__)
        return pd.DataFrame(values, index=index, columns=names)

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        values = self.estimator_.fit_transform(X.to_numpy())
        return self._as_frame(values, X.index)

    def transform(self, X):
        return self._as_frame(self.estimator_.transform(X.to_numpy()), X.index)


def get_base_models():
    return (
        xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.015,
            max_depth=3,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=2.0,
            reg_lambda=3.0,
            tree_method="hist",
            random_state=42,
            verbosity=0,
        ),
        lgb.LGBMRegressor(
            n_estimators=350,
            learning_rate=0.018,
            max_depth=3,
            num_leaves=7,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=1.5,
            reg_lambda=2.0,
            random_state=42,
            verbose=-1,
        ),
        CatBoostRegressor(
            iterations=550,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            verbose=False,
        ),
        KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5),
        HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        BayesianRidge(
            max_iter=1000,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
        ),
        ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99],
            cv=5,
            max_iter=2000,
            random_state=42,
        ),
    )


def optimize_convex_weights(pred_matrix, y_true):
    n_models = pred_matrix.shape[1]
    init_w = np.ones(n_models) / n_models
    bounds = [(0, 1)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    def loss_func(w):
        return np.mean((y_true - np.dot(pred_matrix, w)) ** 2)

    res = minimize(
        loss_func, init_w, method="SLSQP", bounds=bounds, constraints=constraints
    )
    return res.x if res.success else init_w


class HierarchicalEnsemble(RegressorMixin, BaseEstimator):
    @staticmethod
    def _tracks(X):
        # Prefixed flat names: concat(keys=) MultiIndex columns do not survive
        # the DataOps boundary (KeyError: 'tree' under skrub).
        tree = X.loc[:, X.columns.str.startswith("tree__")].to_numpy()
        linear = X.loc[:, X.columns.str.startswith("linear__")].to_numpy()
        return tree, linear

    def fit(self, X, y):
        tree, linear = self._tracks(X)
        # stratum passes y as a Series; np.take on that Series has no axis.
        y = np.asarray(y)
        inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
        self.n_splits_ = inner_cv.n_splits
        self.fold_models_ = []
        oof = np.zeros((len(y), 7))

        # This inner loop generates the ensemble's OOF training features.
        # Both feature tracks are fitted once on the outer training rows and
        # shared by the inner folds, exactly as in the original.
        for train_idx, oof_idx in inner_cv.split(tree, y):
            models = get_base_models()
            for i, model in enumerate(models):
                track = tree if i < 3 else linear
                model.fit(track[train_idx], y[train_idx])
                oof[oof_idx, i] = model.predict(track[oof_idx])
            self.fold_models_.append(models)

        oof_tree, oof_linear = oof[:, :3], oof[:, 3:]
        self.w_tree_ = optimize_convex_weights(oof_tree, y)
        self.w_linear_ = optimize_convex_weights(oof_linear, y)
        oof_families = np.column_stack(
            [np.dot(oof_tree, self.w_tree_), np.dot(oof_linear, self.w_linear_)]
        )
        self.w_families_ = optimize_convex_weights(oof_families, y)
        self.meta_ridge_ = RidgeCV(alphas=np.logspace(-2, 4, 30), cv=5).fit(oof, y)
        self.y_min_, self.y_max_ = np.min(y), np.max(y)
        return self

    def predict(self, X):
        tree, linear = self._tracks(X)
        streams = np.zeros((len(X), 7))
        for models in self.fold_models_:
            for i, model in enumerate(models):
                track = tree if i < 3 else linear
                streams[:, i] += model.predict(track) / self.n_splits_

        families = np.column_stack(
            [
                np.dot(streams[:, :3], self.w_tree_),
                np.dot(streams[:, 3:], self.w_linear_),
            ]
        )
        hierarchical = np.dot(families, self.w_families_)
        regularized = self.meta_ridge_.predict(streams)
        return np.clip(
            0.60 * hierarchical + 0.40 * regularized, self.y_min_, self.y_max_
        )


concat_frames = skrub.deferred(pd.concat)

with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training CSV read. The optional test-file
    # check, test predictions, and submission write do not affect the score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original 80/20
    # hold-out. Only this outer split determines which rows are scored.
    target = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Build both feature tracks in their original block and column order.
    numeric = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    X_num = (
        X.skb.select(numeric)
        .skb.apply(NumericColumnPruner(), no_wrap=True)
        .fillna(0)
        .astype(np.float32)
    )
    X_cat = X.skb.select(~numeric).astype(str)

    stats_cols = ["active_sum", "active_mean", "active_std"]
    stats = X_num.assign(
        active_sum=X_num.sum(axis=1),
        active_mean=X_num.mean(axis=1),
        active_std=X_num.std(axis=1),
    )[stats_cols]

    pca = X_num.skb.apply(
        DecompositionBlock(PCA(random_state=42), "pca_"), no_wrap=True
    )
    svd = X_num.skb.apply(
        DecompositionBlock(TruncatedSVD(random_state=42), "svd_"), no_wrap=True
    )
    ica = X_num.skb.apply(
        DecompositionBlock(
            FastICA(random_state=42, max_iter=1000, tol=1e-3), "ica_"
        ),
        no_wrap=True,
    )
    grp = X_num.skb.apply(
        DecompositionBlock(GaussianRandomProjection(random_state=42), "grp_"),
        no_wrap=True,
    )
    srp = X_num.skb.apply(
        DecompositionBlock(SparseRandomProjection(random_state=42), "srp_"),
        no_wrap=True,
    )

    frequency = X_cat.skb.apply(FrequencyEncoder(), no_wrap=True)
    ordinal = X_cat.skb.apply(
        CategoricalBlock(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            "ordinal_",
        ),
        no_wrap=True,
    )
    one_hot = X_cat.skb.apply(
        CategoricalBlock(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False), "one_hot_"
        ),
        no_wrap=True,
    )

    X_tree = concat_frames(
        [X_num, ordinal, frequency, stats, pca, svd, ica, grp, srp], axis=1
    ).astype(np.float32)
    dense_linear = concat_frames([X_num, stats, pca, svd, ica, grp, srp], axis=1)
    scaled_linear = (
        dense_linear.to_numpy()
        .skb.apply(RobustScaler(), no_wrap=True)
        .skb.apply_func(
            pd.DataFrame, index=dense_linear.index, columns=dense_linear.columns
        )
    )
    X_linear = concat_frames([one_hot, scaled_linear], axis=1).astype(np.float32)

    # Flat prefixes keep each track's column order without a MultiIndex.
    # The raw marked target is passed directly to the predictor.
    features = X_tree.add_prefix("tree__").skb.concat(
        [X_linear.add_prefix("linear__")], axis=1
    )
    pred = features.skb.apply(HierarchicalEnsemble(), y=target, no_wrap=True)

    # 4. Score the clipped blend with R² on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
