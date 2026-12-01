import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


class NumericColumnPruner(TransformerMixin, BaseEstimator):
    """Keep the first copy of each nonconstant numeric column."""

    def fit(self, X, y=None):
        valid = X.columns[X.nunique() > 1]
        if len(valid):
            signatures = X[valid].apply(
                lambda column: tuple(column.values), result_type="reduce"
            )
            valid = valid[~signatures.duplicated(keep="first")]
        self.columns_ = valid
        return self

    def transform(self, X):
        return X[self.columns_]


class AdaptiveDecomposition(TransformerMixin, BaseEstimator):
    """Fit one decomposition using the number of retained numeric columns."""

    def __init__(self, estimator, prefix, skip_on_error=False):
        self.estimator = estimator
        self.prefix = prefix
        self.skip_on_error = skip_on_error

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        if X.shape[1] == 0:
            return X.iloc[:, :0]

        # The pruner determines this width from training data.
        n_components = min(10, max(2, X.shape[1] - 1))
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            values = estimator.fit_transform(X.to_numpy())
            frame = pd.DataFrame(
                values,
                index=X.index,
                columns=[f"{self.prefix}_{i}" for i in range(n_components)],
            )
        except Exception:
            if not self.skip_on_error:
                raise
            # Decide whether to omit ICA using training rows only.
            return X.iloc[:, :0]

        self.estimator_ = estimator
        self.columns_ = frame.columns
        return frame

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return pd.DataFrame(
            self.estimator_.transform(X.to_numpy()),
            index=X.index,
            columns=self.columns_,
        )


class FrequencyCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.counts_ = (
            X.apply(
                lambda column: column.value_counts().to_dict(),
                result_type="reduce",
            )
            if X.shape[1]
            else {}
        )
        return self

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda column: column.map(self.counts_[column.name]).fillna(0)
        ).add_prefix("freq_")


class TrainOnlyLabelCodes(TransformerMixin, BaseEstimator):
    """Sorted codes from the outer training rows plus the test vocabulary.

    Hold-out strings that are in neither source stay unknown and get -1.
    """

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        if not X.shape[1]:
            return self
        for name, column in X.items():
            # Same set-then-sort as LabelEncoder.fit(list(set(...))).
            levels = set(column.astype(str).unique())
            if name in test_values.columns:
                levels.update(test_values[name].astype(str).unique())
            self.encoders_[name] = LabelEncoder().fit(list(levels))
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X

        def encode(column):
            classes = self.encoders_[column.name].classes_
            values = column.to_numpy()
            if classes.dtype.kind == "U":
                values = values.astype(str)
            # Preserve the sorted label codes; unseen values get -1.
            codes = pd.Index(classes).get_indexer(values)
            return pd.Series(codes, index=column.index)

        return X.apply(encode)


class OptionalOneHot(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.encoder_ = (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X)
            if X.shape[1]
            else None
        )
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X.iloc[:, :0]
        # Name the originally unnamed block without changing its column order.
        return pd.DataFrame(
            self.encoder_.transform(X), index=X.index
        ).add_prefix("onehot_")


def make_fold_models(seed):
    return (
        xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.015,
            max_depth=3,
            colsample_bytree=0.6,
            subsample=0.8,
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
            n_estimators=350,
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


class OOFBlendRegressor(RegressorMixin, BaseEstimator):
    """Learn blend weights from five inner splits of the outer training rows."""

    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y, *, X_linear):
        linear_values = X_linear.to_numpy()
        n_models = 6
        oof = np.zeros((len(y), n_models))
        self.fold_models_ = []

        # This inner loop trains the blend; it does not score the outer hold-out.
        # As in the original, the feature representations have already been
        # fitted on the outer training rows before generating OOF predictions.
        inner_cv = KFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        for fold, (inner_train, inner_oof) in enumerate(inner_cv.split(X)):
            models = make_fold_models(self.random_state + fold)
            tree_train, tree_oof = X.iloc[inner_train], X.iloc[inner_oof]
            linear_train = linear_values[inner_train]
            linear_oof = linear_values[inner_oof]
            # Select the raw target by position without changing its values.
            inner_target = y.iloc[inner_train] if isinstance(y, pd.Series) else y[inner_train]
            for j, model in enumerate(models):
                features_train, features_oof = (
                    (tree_train, tree_oof) if j < 3 else (linear_train, linear_oof)
                )
                model.fit(features_train, inner_target)
                oof[inner_oof, j] = model.predict(features_oof)
            self.fold_models_.append(models)

        def loss(weights):
            return np.mean((y - np.dot(oof, np.array(weights))) ** 2)

        result = minimize(
            loss,
            np.ones(n_models) / n_models,
            method="SLSQP",
            bounds=[(0, 1)] * n_models,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        return self

    def predict(self, X, *, X_linear):
        linear_values = X_linear.to_numpy()
        predictions = np.zeros((len(X), 6))
        for models in self.fold_models_:
            for j, model in enumerate(models):
                features = X if j < 3 else linear_values
                predictions[:, j] += model.predict(features) / self.n_splits

        meta = np.dot(predictions, self.weights_)
        simple = 0.5 * predictions[:, 0] + 0.5 * predictions[:, 1]
        return 0.75 * meta + 0.25 * simple


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. test.csv contributes category levels
    # to the label vocabulary. Test prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )
    raw = X.reset_index(drop=True)

    # 3. Record the shared features, then build the tree and linear paths.
    numeric = s.filter(lambda column: pd.api.types.is_numeric_dtype(column.dtype))
    raw_num = raw.skb.select(numeric)
    cats = raw.skb.select(~numeric).astype(str)
    kept_num = raw_num.skb.apply(NumericColumnPruner(), no_wrap=True)
    filled_num = kept_num.fillna(0)
    values = filled_num.to_numpy()

    empty = raw[[]]
    row_stats = empty.assign(
        row_active_sum=values.sum(axis=1),
        row_active_mean=values.mean(axis=1),
        row_active_std=values.std(axis=1, ddof=0),
    )
    row_stats = (kept_num.shape[1] > 0).skb.if_else(row_stats, empty)

    pca = filled_num.skb.apply(
        AdaptiveDecomposition(PCA(random_state=42), "pca"), no_wrap=True
    )
    svd = filled_num.skb.apply(
        AdaptiveDecomposition(TruncatedSVD(random_state=42), "svd"), no_wrap=True
    )
    ica = filled_num.skb.apply(
        AdaptiveDecomposition(
            FastICA(random_state=42, max_iter=1000, tol=1e-3),
            "ica",
            skip_on_error=True,
        ),
        no_wrap=True,
    )
    grp = filled_num.skb.apply(
        AdaptiveDecomposition(
            GaussianRandomProjection(eps=0.1, random_state=42), "grp"
        ),
        no_wrap=True,
    )
    srp = filled_num.skb.apply(
        AdaptiveDecomposition(
            SparseRandomProjection(dense_output=True, random_state=42), "srp"
        ),
        no_wrap=True,
    )
    frequencies = cats.skb.apply(FrequencyCounts(), no_wrap=True)

    # Frequency counts stay on the outer training rows. Label codes also
    # include test levels, so a test-only string shifts the sorted codes the
    # way the original LabelEncoder did. Hold-out-only strings get -1.
    shared_columns = test_data.columns.intersection(cats.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    labels = cats.skb.apply(
        TrainOnlyLabelCodes(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    removed = raw_num.columns.difference(kept_num.columns)
    original_order = raw.columns.drop(removed)
    tree_base = kept_num.skb.concat([labels], axis=1)[original_order]
    tree = (
        tree_base.skb.concat([row_stats, pca, svd, ica, grp, srp, frequencies], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    one_hot = cats.skb.apply(OptionalOneHot(), no_wrap=True)
    scaled_tree = tree.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )
    linear = one_hot.skb.concat([scaled_tree], axis=1).astype(np.float32)

    # Fit and score in the same raw target domain; no inverse is needed.
    pred = tree.skb.apply(
        OOFBlendRegressor(n_splits=5, random_state=42),
        y=y,
        fit_kwargs={"X_linear": linear},
        predict_kwargs={"X_linear": linear},
    )

    # 4. Score the final blend once, on the outer hold-out, using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
