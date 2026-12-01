import warnings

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
from sklearn.linear_model import BayesianRidge, ElasticNetCV, HuberRegressor, LinearRegression
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


def read_optional_test(path):
    # Read directly, without an existence check. The original can also run
    # without this file; when present, it supplies category counts only.
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


class DuplicateNumericPruner(TransformerMixin, BaseEstimator):
    """Keep the first numeric column for each tuple of training values."""

    def fit(self, X, y=None):
        signatures = X.apply(
            lambda column: tuple(column.values), axis=0, result_type="reduce"
        )
        self.columns_ = signatures.index[~signatures.duplicated(keep="first")]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DecompositionBlock(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, optional=False):
        self.estimator = estimator
        self.prefix = prefix
        self.optional = optional

    def _frame(self, values, index):
        if issparse(values):
            values = values.toarray()
        names = pd.RangeIndex(values.shape[1]).map(f"{self.prefix}_{{}}".format)
        return pd.DataFrame(values, index=index, columns=names)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        # Pruning determines the width at fit time. Keep the original cap of
        # 10 and its fallback for narrower inputs.
        n_components = min(10, max(2, X.shape[1] - 1))
        try:
            self.estimator_ = clone(self.estimator).set_params(
                n_components=n_components
            )
            return self._frame(self.estimator_.fit_transform(X), X.index)
        except Exception:
            if not self.optional:
                raise
            # A failed ICA fit contributes no columns, as in the original.
            self.estimator_ = None
            return pd.DataFrame(index=X.index)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return self._frame(self.estimator_.transform(X), X.index)


def category_keys(X):
    """One (column, category) key per cell, in column-major order."""
    return pd.MultiIndex.from_arrays(
        [np.repeat(X.columns.to_numpy(), len(X)), X.to_numpy().T.ravel()]
    )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, auxiliary=None):
        counts_input = X
        if auxiliary is not None:
            counts_input = pd.concat(
                [X, auxiliary.loc[:, X.columns].astype(str)], ignore_index=True
            )
        keys = category_keys(counts_input)
        self.counts_ = keys[keys.get_level_values(1).notna()].value_counts()
        return self

    def fit_transform(self, X, y=None, *, auxiliary=None):
        return self.fit(X, y, auxiliary=auxiliary).transform(X)

    def transform(self, X):
        values = self.counts_.reindex(category_keys(X)).fillna(0).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape[1], len(X)).T,
            index=X.index,
            columns="freq_" + X.columns,
        )


class OOFTargetEncoder(TransformerMixin, BaseEstimator):
    def __init__(self, statistic):
        self.statistic = statistic

    def _fit_mapping(self, X, targets):
        repeated = pd.Series(np.tile(targets, X.shape[1]), index=category_keys(X))
        grouped = repeated.groupby(level=[0, 1])
        if self.statistic == "mean":
            stats = grouped.agg(["count", "mean"])
            return (stats["count"] * stats["mean"] + 10 * self.global_mean_) / (
                stats["count"] + 10
            )
        return grouped.std().fillna(0)

    def _encode(self, X, mapping):
        default = self.global_mean_ if self.statistic == "mean" else 0.0
        values = mapping.reindex(category_keys(X)).fillna(default).to_numpy()
        return values.reshape(X.shape[1], len(X)).T

    def _frame(self, X, values):
        return pd.DataFrame(
            values, index=X.index, columns=f"te_{self.statistic}_" + X.columns
        )

    def fit(self, X, y):
        targets = np.asarray(y)
        self.global_mean_ = targets.mean()
        self.mapping_ = self._fit_mapping(X, targets) if X.shape[1] else None
        return self

    def fit_transform(self, X, y):
        targets = np.asarray(y)
        self.fit(X, y)
        out = np.zeros(X.shape)
        if self.mapping_ is not None:
            # This is the encoder's inner cross-fitting, not outer validation.
            # Preserve the original smoothing prior from the outer fit rows.
            inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
            for fit_rows, oof_rows in inner_cv.split(X):
                mapping = self._fit_mapping(X.iloc[fit_rows], targets[fit_rows])
                out[oof_rows] = self._encode(X.iloc[oof_rows], mapping)
        return self._frame(X, out)

    def transform(self, X):
        if self.mapping_ is None:
            return self._frame(X, np.empty(X.shape))
        return self._frame(X, self._encode(X, self.mapping_))


class TreeLabelEncoder(TransformerMixin, BaseEstimator):
    """Sorted integer codes like LabelEncoder, with -1 for unseen values.

    The vocabulary is the outer training rows plus test levels. Hold-out-only
    strings stay unknown.
    """

    def fit(self, X, y=None, *, test_values=None):
        combined = X
        if test_values is not None and X.shape[1]:
            extra = test_values.loc[:, X.columns].astype(str)
            combined = pd.concat([X, extra], ignore_index=True)
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).fit(combined)
        # If astype(str) preserves missing values, LabelEncoder sorts them last.
        self.missing_codes_ = np.fromiter(
            map(len, self.encoder_.categories_), dtype=np.int64
        ) - 1
        return self

    def fit_transform(self, X, y=None, *, test_values=None):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        values = self.encoder_.transform(X)
        values = np.where(np.isnan(values), self.missing_codes_, values).astype(np.int64)
        return pd.DataFrame(values, index=X.index, columns=X.columns)


def get_base_models():
    return {
        "xgb": (
            "tree",
            xgb.XGBRegressor(
                n_estimators=350,
                learning_rate=0.015,
                max_depth=3,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42,
                tree_method="hist",
                verbosity=0,
            ),
        ),
        "lgb": (
            "tree",
            lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.015,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.6,
                subsample=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
        ),
        "cb": (
            "tree",
            CatBoostRegressor(
                iterations=450,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                random_seed=42,
                verbose=False,
            ),
        ),
        "bayesian_ridge": (
            "linear",
            BayesianRidge(
                max_iter=1000, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6, lambda_2=1e-6
            ),
        ),
        "huber": (
            "linear",
            HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000),
        ),
        "elastic_net": (
            "linear",
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99],
                cv=5,
                random_state=42,
                max_iter=2000,
            ),
        ),
        "krr": (
            "linear",
            KernelRidge(alpha=0.8, kernel="polynomial", degree=2, coef0=2.5),
        ),
        "svr": ("linear", SVR(C=2.0, epsilon=0.1, kernel="rbf")),
    }


def huber_loss(w, X_mat, y_true, delta=1.5):
    diff = np.abs(y_true - X_mat @ w)
    return np.mean(
        np.where(diff <= delta, 0.5 * diff**2, delta * (diff - 0.5 * delta))
    )


class CalibratedStack(RegressorMixin, BaseEstimator):
    def fit(self, X, y, *, linear_X):
        spaces = {"tree": np.asarray(X), "linear": np.asarray(linear_X)}
        targets = np.asarray(y)
        configs = get_base_models()
        n_models = len(configs)
        inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros((len(targets), n_models))
        self.fold_models_ = []

        # The original prepares both spaces on the outer fit rows before
        # constructing the stack's inner out-of-fold prediction matrix.
        for j, (key, (kind, _)) in enumerate(configs.items()):
            features = spaces[kind]
            fold_models = []
            for fit_rows, oof_rows in inner_cv.split(features):
                _, model = get_base_models()[key]
                model.fit(features[fit_rows], targets[fit_rows])
                oof[oof_rows, j] = model.predict(features[oof_rows])
                fold_models.append(model)
            self.fold_models_.append((kind, fold_models))

        result = minimize(
            huber_loss,
            np.ones(n_models) / n_models,
            args=(oof, targets, 1.5),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        self.convex_weights_ = result.x
        self.bayes_meta_ = BayesianRidge(
            alpha_1=1e-4, alpha_2=1e-4, lambda_1=1e-4, lambda_2=1e-4
        ).fit(oof, targets)
        self.calibrator_ = LinearRegression().fit(
            self._blend(oof).reshape(-1, 1), targets
        )
        self.y_min_, self.y_max_ = targets.min(), targets.max()
        return self

    def _blend(self, matrix):
        return 0.65 * (matrix @ self.convex_weights_) + 0.35 * self.bayes_meta_.predict(
            matrix
        )

    def predict(self, X, *, linear_X):
        spaces = {"tree": np.asarray(X), "linear": np.asarray(linear_X)}
        matrix = np.zeros((len(X), len(self.fold_models_)))
        for j, (kind, models) in enumerate(self.fold_models_):
            for model in models:
                matrix[:, j] += model.predict(spaces[kind]) / 5.0
        calibrated = self.calibrator_.predict(self._blend(matrix).reshape(-1, 1))
        return np.clip(calibrated, self.y_min_, self.y_max_)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. The optional unlabeled file affects validation through
    #    frequency counts. Test prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    auxiliary = skrub.as_data_op("./input/test.csv").skb.apply_func(read_optional_test)

    # 2. Mark the unchanged target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )
    X = X.reset_index(drop=True)

    # 3. Fit pruning and encoders on the outer fit rows, construct both
    #    feature spaces, and train the calibrated stack.
    numeric = s.filter(pd.api.types.is_numeric_dtype)
    nonconstant = X.skb.drop(numeric & s.filter(lambda col: col.nunique() <= 1))
    clean_num = nonconstant.skb.select(numeric).skb.apply(
        DuplicateNumericPruner(), no_wrap=True
    )
    cats = X.skb.select(~numeric).astype(str)

    decomp_input = clean_num.fillna(0)
    pca = decomp_input.skb.apply(
        DecompositionBlock(PCA(random_state=42), "pca"), no_wrap=True
    )
    svd = decomp_input.skb.apply(
        DecompositionBlock(TruncatedSVD(random_state=42), "svd"), no_wrap=True
    )
    grp = decomp_input.skb.apply(
        DecompositionBlock(GaussianRandomProjection(random_state=42), "grp"),
        no_wrap=True,
    )
    srp = decomp_input.skb.apply(
        DecompositionBlock(SparseRandomProjection(random_state=42), "srp"),
        no_wrap=True,
    )
    ica = decomp_input.skb.apply(
        DecompositionBlock(
            FastICA(random_state=42, max_iter=1000, tol=1e-3),
            "ica",
            optional=True,
        ),
        no_wrap=True,
    )

    frequencies = cats.skb.apply(
        FrequencyEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"auxiliary": auxiliary},
    )
    target_names = skrub.as_data_op(pd.Index(["X0", "X1", "X2", "X5"]))
    target_cats = cats[target_names.intersection(cats.columns, sort=False)]
    te_mean = target_cats.skb.apply(OOFTargetEncoder("mean"), y=y, no_wrap=True)
    te_std = target_cats.skb.apply(OOFTargetEncoder("std"), y=y, no_wrap=True)
    derived = pca.skb.concat([svd, grp, srp, ica, frequencies, te_mean, te_std], axis=1)

    # Label codes include test levels and exclude the scored hold-out.
    # Frequency counts already keep test.csv via FrequencyEncoder.
    tree_cats = cats.skb.apply(
        TreeLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": auxiliary},
    )
    tree_raw = clean_num.skb.concat([tree_cats], axis=1)
    tree_raw = tree_raw[X.columns[X.columns.isin(tree_raw.columns)]]
    tree = tree_raw.assign(
        row_active_sum=clean_num.sum(axis=1),
        row_active_mean=clean_num.mean(axis=1),
        row_active_std=clean_num.std(axis=1),
    ).skb.concat([derived], axis=1)

    one_hot = cats.skb.apply(
        OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
            transform="pandas"
        ),
        no_wrap=True,
    )
    scaled = clean_num.skb.concat([derived], axis=1).skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )
    linear = one_hot.skb.concat([scaled], axis=1)

    pred = tree.skb.apply(
        CalibratedStack(),
        y=y,
        no_wrap=True,
        fit_kwargs={"linear_X": linear},
        predict_kwargs={"linear_X": linear},
    )

    # 4. Score the calibrated, clipped ensemble on the single outer holdout.
    if __name__ == "__main__":
        warnings.filterwarnings("ignore")
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
