import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MODEL_COLUMNS = ["CB", "XGB", "Lasso", "Ridge", "ENet"]


class OrdinalCodes(TransformerMixin, BaseEstimator):
    """Use sorted, per-column label codes, with a sentinel for unseen labels."""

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
        target = np.asarray(y)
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

    def fit_transform(self, X, y):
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
        self.set_params(random_seed=fold_seed)
        return super().fit(X, y, **kwargs)


class FoldSeedXGBoost(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed=42, **kwargs):
        self.set_params(random_state=fold_seed)
        return super().fit(X, y, **kwargs)

    def predict(self, X, **kwargs):
        # Booster.predict in the original uses every tree trained, not just
        # the trees through best_iteration as XGBRegressor.predict does by default.
        kwargs.setdefault("iteration_range", (0, self.get_booster().num_boosted_rounds()))
        return super().predict(X, **kwargs)


class FoldSeedLinear(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, *, fold_seed=42):
        self.estimator_ = clone(self.estimator).set_params(random_state=fold_seed)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def outer_fold_seed(training_index, n_rows):
    """Recover the shuffled KFold fold number from the held-out row positions."""
    shuffled = np.random.RandomState(BASE_SEED).permutation(n_rows)
    held_out = np.flatnonzero(~np.isin(shuffled, training_index))
    if not held_out.size:
        return BASE_SEED
    size, remainder = divmod(n_rows, N_SPLITS)
    fold_numbers = np.arange(1, N_SPLITS + 1)
    fold_ends = size * fold_numbers + np.minimum(fold_numbers, remainder)
    return BASE_SEED + int(np.searchsorted(fold_ends, held_out[0], side="right"))


def prediction_frame(index, mode, cb, xgb_pred, lasso, ridge, enet):
    # During fit, the prediction nodes supply fitted estimators, not numbers.
    # The blender learns from its inner OOF predictions, not this placeholder.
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


def base_prediction_plan(X, y, seed):
    """Build the same recorded preprocessing and models for outer and inner fits."""
    categorical = X.select_dtypes(exclude=["number", "bool"]).astype(str)
    numeric = X.select_dtypes(include=["number", "bool"])

    # CatBoost gets native string categories in the original feature order.
    cb_features = numeric.skb.concat([categorical], axis=1)[X.columns]

    # Do not learn label vocabularies from held-out rows or from the test file.
    # Unseen codes get the same mean fallback as any unseen category.
    codes = categorical.skb.apply(OrdinalCodes(), no_wrap=True)
    numeric = numeric.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Binary selection, decomposition, and the smoothing prior are learned on
    # training rows only. The original learned them before the outer split.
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
    # As in the original, training-row encodings include their own targets.
    te = codes.skb.apply(SmoothedTargetEncoding(smooth_weight=10.0), y=y, no_wrap=True)
    tree_features = numeric.skb.concat([pca, ica, tsvd, grp, srp, te], axis=1)
    linear_features = tree_features.fillna(0).skb.apply(StandardScaler(), no_wrap=True)

    # Both boosters originally early-stopped on the scored fold. Keep 50 rounds
    # of patience, but give them a separate 20% split of the training rows.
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
        # Learn weights on five inner OOF folds. Optimizing the weights on the
        # outer OOF predictions and reporting R² on those same rows would leak.
        target = np.asarray(y)
        oof = np.empty((len(target), len(MODEL_COLUMNS)), dtype=float)
        inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
        for fold, (train, val) in enumerate(inner_cv.split(raw_X, target)):
            estimator = inner_predictions.skb.make_estimator()
            seed = BASE_SEED + fold
            estimator.fit(
                {
                    "inner_X": raw_X.iloc[train],
                    "inner_y": target[train],
                    "inner_seed": seed,
                }
            )
            val_predictions = estimator.predict(
                {"inner_X": raw_X.iloc[val], "inner_seed": seed}
            )
            oof[val] = np.asarray(val_predictions)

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
    # 1. Load Data. Test prediction and submission output are not part of scoring.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and features; preserve the original outer fold rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )
    seed = X.index.skb.apply_func(outer_fold_seed, data.shape[0])

    # 3. Record preprocessing and model fits. Reuse the base graph for the
    #    inner OOF weight fit, rebuilding its learned state on each inner fold.
    inner_X = skrub.var("inner_X", None).skb.mark_as_X()
    inner_y = skrub.var("inner_y", None).skb.mark_as_y()
    inner_seed = skrub.var("inner_seed", BASE_SEED)
    inner_predictions = base_prediction_plan(inner_X, inner_y, inner_seed)

    outer_predictions = base_prediction_plan(X, y, seed)
    pred = outer_predictions.skb.apply(
        OOFBlend(), y=y, fit_kwargs={"raw_X": X}, no_wrap=True
    )

    # 4. Report mean outer-fold R². Unlike the original pooled OOF R², this
    #    scores each fold separately with weights learned without that fold.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
