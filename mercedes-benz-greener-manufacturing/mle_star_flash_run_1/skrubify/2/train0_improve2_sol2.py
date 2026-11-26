import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MODEL_COLUMNS = ["CB", "XGB", "Lasso", "Ridge", "ENet"]


class OrdinalCodes(TransformerMixin, BaseEstimator):
    """Use sorted per-column label codes, with a sentinel for unseen labels."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.int64,
            ).fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return pd.DataFrame(
            self.encoder_.transform(X), index=X.index, columns=X.columns
        )


class BinaryComponents(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, max_components=10):
        self.estimator = estimator
        self.prefix = prefix
        self.max_components = max_components

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        n_components = min(self.max_components, X.shape[1])
        self.estimator_ = None
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        if not n_components:
            return pd.DataFrame(index=X.index)
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        values = self.estimator_.fit_transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return pd.DataFrame(
            self.estimator_.transform(X), index=X.index, columns=self.columns_
        )


class SmoothedTargetEncoding(TransformerMixin, BaseEstimator):
    def __init__(self, smooth_weight=10.0):
        self.smooth_weight = smooth_weight

    @staticmethod
    def _long(X):
        return X.reset_index(drop=True).melt(
            var_name="feature", value_name="code", ignore_index=False
        )

    def fit(self, X, y):
        target = np.asarray(y).reshape(-1)
        self.mean_ = np.mean(target)
        self.encodings_ = None
        if X.shape[1]:
            long = self._long(X)
            stats = (
                long.assign(target=target[long.index.to_numpy()])
                .groupby(["feature", "code"])["target"]
                .agg(["count", "mean"])
            )
            self.encodings_ = (
                stats["count"] * stats["mean"] + self.smooth_weight * self.mean_
            ) / (stats["count"] + self.smooth_weight)
        return self

    def transform(self, X):
        if self.encodings_ is None:
            return pd.DataFrame(index=X.index)
        keys = pd.MultiIndex.from_frame(self._long(X)[["feature", "code"]])
        values = self.encodings_.reindex(keys).fillna(self.mean_).to_numpy()
        return pd.DataFrame(
            values.reshape(X.shape[1], len(X)).T,
            index=X.index,
            columns=X.columns + "_te",
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an eval set from the current training rows, not the scored fold."""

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


class FoldSeedCatBoost(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y=None, *, fold_seed=42, **kwargs):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(X, y, **kwargs)


class FoldSeedXGBoost(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed=42, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)

    def predict(self, X, **kwargs):
        # The original Booster.predict uses all trained trees, not best_iteration.
        kwargs.setdefault("iteration_range", (0, self.get_booster().num_boosted_rounds()))
        return super().predict(X, **kwargs)


class FoldSeedLinear(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, *, fold_seed=42):
        self.estimator_ = clone(self.estimator).set_params(random_state=int(fold_seed))
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def prediction_frame(index, mode, cb, xgb_pred, lasso, ridge, enet):
    # In fit mode the nodes hold estimators, not predictions. The blender
    # learns from inner OOF predictions rather than this placeholder.
    if mode == "fit":
        return pd.DataFrame(index=index)
    return pd.DataFrame(
        {
            "CB": np.asarray(cb).reshape(-1),
            "XGB": np.asarray(xgb_pred).reshape(-1),
            "Lasso": np.asarray(lasso).reshape(-1),
            "Ridge": np.asarray(ridge).reshape(-1),
            "ENet": np.asarray(enet).reshape(-1),
        },
        index=index,
    )


def fold_seed_plan(X, n_rows):
    # KFold slices its permutation into consecutive blocks, larger blocks first.
    rng = skrub.as_data_op(BASE_SEED).skb.apply_func(np.random.RandomState)
    shuffled_rows = rng.permutation(n_rows).skb.apply_func(pd.Series)
    held_out_rows = shuffled_rows[~shuffled_rows.isin(X.index)]
    first_held_out = held_out_rows.index.to_series().min()
    block_size = n_rows // N_SPLITS
    extra_rows = n_rows % N_SPLITS
    boundaries = skrub.as_data_op(np.arange(1, N_SPLITS))
    block_ends = boundaries * block_size + boundaries.skb.apply_func(
        np.minimum, extra_rows
    )
    return BASE_SEED + (block_ends <= first_held_out).sum()


def base_prediction_plan(X, y, seed):
    """Record the same feature and model graph for the outer and inner fits."""
    categorical = X.select_dtypes(exclude=["number", "bool"]).astype(str).fillna("nan")
    numeric_raw = X.select_dtypes(include=["number", "bool"])

    # Keep native string categories and the original column order for CatBoost.
    cb_features = numeric_raw.skb.concat([categorical], axis=1)[X.columns]

    # Fit vocabularies on training rows only, without using the test file.
    # Unknown categories take the target encoder's training-mean fallback.
    codes = categorical.skb.apply(OrdinalCodes(), no_wrap=True)
    numeric = numeric_raw.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Select binary columns and fit each decomposition on training rows only.
    # Each block uses min(10, number of selected columns), including zero.
    binary = numeric.skb.select(s.cardinality_below(3))
    pca = binary.skb.apply(
        BinaryComponents(PCA(random_state=42), "pca"), no_wrap=True
    )
    ica = binary.skb.apply(
        BinaryComponents(FastICA(random_state=42, max_iter=1000), "ica"),
        no_wrap=True,
    )
    tsvd = binary.skb.apply(
        BinaryComponents(TruncatedSVD(random_state=42), "tsvd"), no_wrap=True
    )
    grp = binary.skb.apply(
        BinaryComponents(GaussianRandomProjection(random_state=42), "grp"),
        no_wrap=True,
    )
    srp = binary.skb.apply(
        BinaryComponents(
            SparseRandomProjection(random_state=42, dense_output=True), "srp"
        ),
        no_wrap=True,
    )

    # Learn the smoothing prior from training y, not the full target. As in the
    # original, a training row contributes to its own category's encoding.
    te = codes.skb.apply(SmoothedTargetEncoding(smooth_weight=10.0), y=y, no_wrap=True)
    tree_features = numeric.skb.concat([pca, ica, tsvd, grp, srp, te], axis=1)
    linear_features = tree_features.fillna(0).skb.apply(StandardScaler(), no_wrap=True)

    # Both original boosters early-stopped on the fold being scored. Preserve
    # patience and iteration limits, but reserve 20% of the training rows
    # for early stopping instead.
    cb_parts = cb_features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    cb_pred = cb_parts["X"].skb.apply(
        FoldSeedCatBoost(
            iterations=1500,
            learning_rate=0.015,
            depth=3,
            l2_leaf_reg=6.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": categorical.columns.to_list(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "fold_seed": seed,
            "verbose": False,
        },
    )

    xgb_parts = tree_features.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_fit_X = xgb_parts["X"]
    xgb_fit_y = xgb_parts.get("y", y)
    xgb_pred = xgb_fit_X.skb.apply(
        FoldSeedXGBoost(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.01,
            max_depth=2,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=3.0,
            reg_lambda=8.0,
            random_state=42,
            tree_method="hist",
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=xgb_fit_y,
        fit_kwargs={
            "eval_set": [
                (xgb_fit_X, xgb_fit_y),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "fold_seed": seed,
            "verbose": False,
        },
    )

    lasso = linear_features.skb.apply(
        FoldSeedLinear(Lasso(alpha=0.05, max_iter=2000, random_state=42)),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    ridge = linear_features.skb.apply(
        FoldSeedLinear(Ridge(alpha=10.0, random_state=42)),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    enet = linear_features.skb.apply(
        FoldSeedLinear(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=42)
        ),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    return X.index.skb.apply_func(
        prediction_frame, skrub.eval_mode(), cb_pred, xgb_pred, lasso, ridge, enet
    )


class OOFBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y, *, raw_X):
        # Learn weights from inner OOF predictions restricted to the outer
        # training rows. The outer validation targets never enter this fit.
        inner_features = raw_X.reset_index(drop=True)
        inner_target = pd.Series(np.asarray(y).reshape(-1), index=inner_features.index)
        prediction_blocks = []
        target_blocks = []

        def collect_oof(estimator, X_val, y_val):
            prediction_blocks.append(np.asarray(estimator.predict(X_val), dtype=float))
            target_blocks.append(np.asarray(y_val).reshape(-1))
            # This one-candidate search collects predictions; it ranks no variants.
            return 0.0

        with skrub.config_context(eager_data_ops=False):
            inner_X = skrub.var("inner_X", inner_features).skb.mark_as_X(
                cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
                split_kwargs={},
            )
            inner_y = skrub.var("inner_y", inner_target).skb.mark_as_y()
            inner_seed = fold_seed_plan(inner_X, len(inner_features))
            inner_predictions = base_prediction_plan(inner_X, inner_y, inner_seed)
            inner_predictions.skb.make_grid_search(
                n_jobs=1, fitted=True, refit=False, scoring=collect_oof
            )

        if len(prediction_blocks) != N_SPLITS:
            raise RuntimeError(
                f"Expected {N_SPLITS} inner OOF blocks, got {len(prediction_blocks)}."
            )
        oof = np.concatenate(prediction_blocks, axis=0)
        target = np.concatenate(target_blocks)

        result = minimize(
            lambda weights: -r2_score(target, oof @ weights),
            np.ones(len(MODEL_COLUMNS)) / len(MODEL_COLUMNS),
            method="SLSQP",
            bounds=[(0, 1)] * len(MODEL_COLUMNS),
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        self.weights_ = result.x
        return self

    def predict(self, X):
        return np.asarray(X) @ self.weights_


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. Omit test prediction and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features and keep the original outer fold rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )

    # 3. Record preprocessing and model fits, keeping the 42 + fold seed schedule.
    seed = fold_seed_plan(X, data.shape[0])
    outer_predictions = base_prediction_plan(X, y, seed)
    pred = outer_predictions.skb.apply(
        OOFBlend(), y=y, fit_kwargs={"raw_X": X}, no_wrap=True
    )

    # 4. Report mean outer-fold R². Unlike the original pooled OOF R², this
    # scores each fold separately using weights trained without that fold.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
