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
from sklearn.decomposition import FastICA, NMF, PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNetCV,
    HuberRegressor,
    LinearRegression,
    RidgeCV,
)
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


class PruneNumericColumns(TransformerMixin, BaseEstimator):
    """Drop duplicate columns after the separate numeric constant selector."""

    def fit(self, X, y=None):
        # Match the original tuple comparison and keep the first column in order.
        keys = X.apply(lambda col: tuple(col.values), result_type="reduce")
        self.columns_ = keys.index[~keys.duplicated()]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class CategoryFrequencies(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        def counts(col):
            values = col
            if col.name in test_values.columns:
                values = pd.concat(
                    [col, test_values[col.name].astype(str)], ignore_index=True
                )
            return values.value_counts()

        self.counts_ = X.apply(counts, result_type="reduce")
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(
            lambda col: col.map(self.counts_[col.name]).fillna(0)
        ).add_prefix("freq_")


class CategoryLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        def vocabulary(col):
            values = col.to_numpy()
            if col.name in test_values.columns:
                extra = test_values[col.name].astype(str).to_numpy()
                values = np.concatenate([values, extra])
            return pd.Index(LabelEncoder().fit(values).classes_)

        self.labels_ = X.apply(vocabulary, result_type="reduce")
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        # Keep LabelEncoder's sorted codes; categories unseen during fit get -1.
        return X.apply(
            lambda col: pd.Series(
                self.labels_[col.name].get_indexer(col), index=col.index
            )
        )


class NamedProjection(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, resolution, name):
        self.estimator = estimator
        self.resolution = resolution
        self.name = name

    def _initialize(self, X):
        self.projection_ = None
        if X.shape[1]:
            # The actual width depends on which columns survive pruning in fit.
            n_components = min(self.resolution, max(2, X.shape[1] - 1))
            self.projection_ = clone(self.estimator).set_params(
                n_components=n_components
            )
        return self

    def _frame(self, values, index):
        if issparse(values):
            values = values.toarray()
        return pd.DataFrame(
            values,
            index=index,
            columns=[
                f"{self.name}_{self.resolution}_{i}"
                for i in range(values.shape[1])
            ],
        )

    def fit(self, X, y=None):
        self._initialize(X)
        if self.projection_ is not None:
            self.projection_.fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        if self.projection_ is None:
            return X
        return self._frame(self.projection_.fit_transform(X.to_numpy()), X.index)

    def transform(self, X):
        if self.projection_ is None:
            return X
        return self._frame(self.projection_.transform(X.to_numpy()), X.index)


class GetXY(TransformerMixin, BaseEstimator):
    """Supply OOF splits and early-stopping sets from the outer training rows."""

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
        values, target = X.to_numpy(), np.asarray(y)
        return {
            "X": X,
            "folds": folds,
            "eval_set": [(values[val], target[val]) for _, val in folds],
        }

    def transform(self, X):
        return {"X": X, "folds": None, "eval_set": None}


class TriStreamRegressor(RegressorMixin, BaseEstimator):
    """Fit the original ten-model OOF stack and its calibrated three-stream blend."""

    @staticmethod
    def _base_estimators(seed):
        return (
            lgb.LGBMRegressor(
                n_estimators=500,
                learning_rate=0.015,
                max_depth=3,
                num_leaves=7,
                colsample_bytree=0.65,
                subsample=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=seed,
                verbose=-1,
            ),
            CatBoostRegressor(
                iterations=700,
                learning_rate=0.02,
                depth=3,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=seed,
                verbose=False,
            ),
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=4,
                max_features=0.6,
                random_state=seed,
                n_jobs=-1,
            ),
            RandomForestRegressor(
                n_estimators=250,
                max_depth=5,
                min_samples_leaf=4,
                max_features=0.6,
                random_state=seed,
                n_jobs=-1,
            ),
            HuberRegressor(epsilon=1.35, alpha=15.0, max_iter=1000),
            BayesianRidge(
                max_iter=1000,
                alpha_1=1e-4,
                alpha_2=1e-4,
                lambda_1=1e-4,
                lambda_2=1e-4,
            ),
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9], cv=3, random_state=seed, max_iter=2000
            ),
            KernelRidge(alpha=1.0, kernel="polynomial", degree=2, coef0=1.0),
            SVR(kernel="rbf", C=10.0, epsilon=0.1),
        )

    def fit(self, X, y, *, scaled, folds, eval_set):
        X, y, scaled = np.asarray(X), np.asarray(y), np.asarray(scaled)
        oof = np.zeros((len(y), 10), dtype=np.float64)
        self.fold_models_ = []

        for fold, ((tr, va), (X_va, y_va)) in enumerate(zip(folds, eval_set)):
            seed = 42 + fold
            X_tr, y_tr = X[tr], y[tr]
            dtr = xgb.DMatrix(X_tr, label=y_tr)
            dva = xgb.DMatrix(X_va, label=y_va)
            booster = xgb.train(
                {
                    "objective": "reg:squarederror",
                    "eval_metric": "rmse",
                    "learning_rate": 0.015,
                    "max_depth": 3,
                    "subsample": 0.8,
                    "colsample_bytree": 0.65,
                    "alpha": 1.5,
                    "lambda": 3.0,
                    "random_state": seed,
                    "tree_method": "hist",
                },
                dtr,
                num_boost_round=600,
                evals=[(dva, "val")],
                early_stopping_rounds=50,
                verbose_eval=False,
            )
            # Native Booster.predict uses all retained rounds, as in the original.
            oof[va, 0] = booster.predict(dva)

            models = self._base_estimators(seed)
            for j, model in enumerate(models, start=1):
                if j == 2:
                    model.fit(
                        X_tr,
                        y_tr,
                        eval_set=(X_va, y_va),
                        early_stopping_rounds=50,
                        verbose=False,
                    )
                    oof[va, j] = model.predict(X_va)
                elif j < 5:
                    model.fit(X_tr, y_tr)
                    oof[va, j] = model.predict(X_va)
                else:
                    model.fit(scaled[tr], y_tr)
                    oof[va, j] = model.predict(scaled[va])
            self.fold_models_.append((booster, models))

        self._fit_meta(oof, y)
        self.y_min_, self.y_max_ = np.min(y), np.max(y)
        return self

    def _fit_meta(self, oof, y):
        uniform = np.ones(10) / 10

        def objective(weights):
            residual = y - oof @ weights
            absolute = np.abs(residual)
            loss = np.where(
                absolute <= 3.0, 0.5 * residual**2, 3.0 * (absolute - 1.5)
            )
            return np.mean(loss) + 0.05 * np.sum((weights - uniform) ** 2)

        result = minimize(
            objective,
            uniform.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 10,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.convex_weights_ = result.x if result.success else uniform

        self.meta_scaler_ = StandardScaler()
        oof_std = self.meta_scaler_.fit_transform(oof)
        self.ridge_meta_ = RidgeCV(alphas=np.logspace(0, 5, 50), cv=5)
        self.ridge_meta_.fit(oof_std, y)
        self.enet_meta_ = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9],
            positive=True,
            cv=5,
            random_state=42,
            max_iter=2000,
        )
        self.enet_meta_.fit(oof, y)
        self.calibrator_ = LinearRegression().fit(self._blend(oof, oof_std), y)

    def _blend(self, raw, standardized):
        blended = (
            0.50 * (raw @ self.convex_weights_)
            + 0.30 * self.ridge_meta_.predict(standardized)
            + 0.20 * self.enet_meta_.predict(raw)
        )
        return blended.reshape(-1, 1)

    def predict(self, X, *, scaled):
        X, scaled = np.asarray(X), np.asarray(scaled)
        dmatrix = xgb.DMatrix(X)
        fold_average = np.zeros((len(X), 10), dtype=np.float64)
        for booster, models in self.fold_models_:
            fold_average[:, 0] += booster.predict(dmatrix) / 5.0
            for j, model in enumerate(models, start=1):
                fold_average[:, j] += model.predict(X if j < 5 else scaled) / 5.0

        standardized = self.meta_scaler_.transform(fold_average)
        calibrated = self.calibrator_.predict(self._blend(fold_average, standardized))
        return np.clip(calibrated, self.y_min_, self.y_max_)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. test.csv is concatenated into frequency maps and label
    # codes. Test predictions and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — preserve the raw target and the exact 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Projections refit on the outer training rows.
    # Frequency maps and label codes also include test rows. The scored
    # hold-out stays out of both. The inner OOF split is unchanged.
    numeric_selector = s.filter(lambda col: pd.api.types.is_numeric_dtype(col.dtype))
    numeric = (
        X.skb.select(numeric_selector)
        .skb.select(s.filter(lambda col: col.nunique() > 1))
        .skb.apply(PruneNumericColumns(), no_wrap=True)
    )
    categoricals = X.skb.select(~numeric_selector).astype(str)
    shared_columns = test_data.columns.intersection(categoricals.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    frequencies = categoricals.skb.apply(
        CategoryFrequencies(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    labels = categoricals.skb.apply(
        CategoryLabels(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )

    base_columns = X.columns[
        X.columns.isin(numeric.columns) | X.columns.isin(categoricals.columns)
    ]
    concat_frames = skrub.deferred(pd.concat)
    base = concat_frames([numeric, labels], axis=1)[base_columns]

    numeric_clean = numeric.fillna(0).astype(np.float32)
    row_stats = numeric_clean[[]].assign(
        row_active_sum=numeric_clean.sum(axis=1),
        row_active_mean=numeric_clean.mean(axis=1),
        row_active_std=numeric_clean.std(axis=1),
    )
    row_stats = (numeric_clean.shape[1] > 0).skb.if_else(row_stats, numeric_clean)
    nonnegative = numeric_clean.clip(lower=0)

    projections = []
    for resolution in (5, 10):
        for name, estimator, source in (
            ("pca", PCA(random_state=42), numeric_clean),
            ("svd", TruncatedSVD(random_state=42), numeric_clean),
            ("ica", FastICA(random_state=42, max_iter=500, tol=1e-3), numeric_clean),
            ("grp", GaussianRandomProjection(eps=0.1, random_state=42), numeric_clean),
            ("srp", SparseRandomProjection(random_state=42), numeric_clean),
            ("nmf", NMF(random_state=42, max_iter=500, init="nndsvda"), nonnegative),
        ):
            projections.append(
                source.skb.apply(
                    NamedProjection(estimator, resolution, name), no_wrap=True
                )
            )

    features = (
        concat_frames([base, row_stats, *projections, frequencies], axis=1)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )
    # As in the original, the scaler fits once on all outer training rows
    # before the five inner OOF fits.
    scaled = features.skb.apply(
        RobustScaler().set_output(transform="pandas"), no_wrap=True
    )

    # The inner validation rows supply both OOF predictions and early stopping,
    # as before. They are disjoint from the outer hold-out that is scored.
    inner = features.skb.apply(GetXY(), y=y, no_wrap=True)
    pred = inner["X"].skb.apply(
        TriStreamRegressor(),
        y=y,
        no_wrap=True,
        fit_kwargs={
            "scaled": scaled,
            "folds": inner["folds"],
            "eval_set": inner["eval_set"],
        },
        predict_kwargs={"scaled": scaled},
    )

    # 4. Score the one outer hold-out with R²; the inner folds build the stack.
    if __name__ == "__main__":
        warnings.filterwarnings("ignore")
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
