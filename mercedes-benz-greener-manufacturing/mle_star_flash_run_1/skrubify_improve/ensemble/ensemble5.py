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
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from sklearn.svm import SVR
from skrub import selectors as s


class PruneNumericColumns(TransformerMixin, BaseEstimator):
    """Drop duplicate numeric columns after the separate constant selector."""

    def fit(self, X, y=None):
        numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
        candidates = numeric
        duplicates = candidates.columns[:0]
        if candidates.shape[1]:
            # Use the original's tuple comparison, not an NA-equal comparison.
            keys = candidates.apply(
                lambda col: tuple(col.values), result_type="reduce"
            )
            duplicates = keys.index[keys.duplicated(keep="first")]
        self.columns_ = X.columns[~X.columns.isin(duplicates)]
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class NamedProjection(TransformerMixin, BaseEstimator):
    """Fit one projection and return its components in the original order."""

    def __init__(self, estimator, cap, prefix, optional=False):
        self.estimator = estimator
        self.cap = cap
        self.prefix = prefix
        self.optional = optional

    def _frame(self, values, index):
        if issparse(values):
            values = values.toarray()
        return pd.DataFrame(values, index=index).add_prefix(f"{self.prefix}_")

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = None
        if X.shape[1] == 0:
            return X.iloc[:, :0]

        # The caps are fixed; the actual width depends on fold-local pruning.
        n_components = min(self.cap, max(2, X.shape[1] - 1))
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            result = self._frame(estimator.fit_transform(X), X.index)
        except Exception:
            if not self.optional:
                raise
            return X.iloc[:, :0]
        self.estimator_ = estimator
        return result

    def transform(self, X):
        if self.estimator_ is None:
            return X.iloc[:, :0]
        return self._frame(self.estimator_.transform(X), X.index)


def category_keys(X):
    """Make one (column, value) lookup key per cell, in row-major order."""
    return pd.MultiIndex.from_arrays(
        [np.tile(X.columns.to_numpy(), len(X)), X.to_numpy().ravel()],
        names=["column", "value"],
    )


def _with_test(X, test_values):
    """Append test rows for columns of X. Used by counts and label codes only."""
    extra = test_values.loc[:, X.columns].astype(str)
    return pd.concat([X, extra], ignore_index=True)


class CategoryCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        keys = category_keys(_with_test(X, test_values))
        self.counts_ = keys.to_frame(index=False).value_counts(sort=False)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        counts = self.counts_.reindex(category_keys(X), fill_value=0)
        return pd.DataFrame(
            counts.to_numpy().reshape(X.shape), index=X.index, columns=X.columns
        ).add_prefix("freq_")


class CategoryLabelCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_values):
        # LabelEncoder assigns codes in sorted label order within each column.
        # Test levels are part of that order; hold-out-only strings are not.
        labels = category_keys(_with_test(X, test_values)).unique().to_frame(index=False)
        labels = labels.sort_values("value", kind="stable", na_position="last")
        codes = labels.groupby("column", sort=False).cumcount()
        self.codes_ = pd.Series(
            codes.to_numpy(), index=pd.MultiIndex.from_frame(labels)
        )
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        # A fold-local vocabulary can encounter unseen validation labels.
        codes = self.codes_.reindex(category_keys(X), fill_value=-1)
        return pd.DataFrame(
            codes.to_numpy().reshape(X.shape), index=X.index, columns=X.columns
        )


class GetXY(TransformerMixin, BaseEstimator):
    """Expose the stack's five inner splits and booster eval sets to the plan."""

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        # Use positional indices without changing the target values or dtype.
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))
        return {
            "splits": splits,
            "eval_set": [(X[valid], y.iloc[valid]) for _, valid in splits],
        }

    def transform(self, X):
        return {"splits": None, "eval_set": None}


class OOFMetaEnsemble(RegressorMixin, BaseEstimator):
    """Fit the ten OOF learners, three meta-streams, and final calibrator."""

    def fit(self, X, y, *, X_scaled, splits, eval_set):
        oof = np.zeros((len(y), 10), dtype=np.float64)
        self.fold_models_ = []

        for fold, ((train, valid), (X_valid, y_valid)) in enumerate(
            zip(splits, eval_set)
        ):
            seed = 42 + fold
            X_train, y_train = X[train], y.iloc[train]
            scaled_train, scaled_valid = X_scaled[train], X_scaled[valid]

            # The native Booster's predict() uses every retained tree, not
            # just the trees through best_iteration.
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dvalid = xgb.DMatrix(X_valid, label=y_valid)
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
                dtrain,
                num_boost_round=600,
                evals=[(dvalid, "val")],
                early_stopping_rounds=50,
                verbose_eval=False,
            )
            oof[valid, 0] = booster.predict(dvalid)

            lightgbm = lgb.LGBMRegressor(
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
            )
            catboost = CatBoostRegressor(
                iterations=700,
                learning_rate=0.02,
                depth=3,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=seed,
                verbose=False,
            )
            extra_trees = ExtraTreesRegressor(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=4,
                max_features=0.6,
                random_state=seed,
                n_jobs=-1,
            )
            random_forest = RandomForestRegressor(
                n_estimators=250,
                max_depth=5,
                min_samples_leaf=4,
                max_features=0.6,
                random_state=seed,
                n_jobs=-1,
            )
            tree_models = (lightgbm, catboost, extra_trees, random_forest)

            lightgbm.fit(X_train, y_train)
            catboost.fit(
                X_train,
                y_train,
                eval_set=(X_valid, y_valid),
                early_stopping_rounds=50,
                verbose=False,
            )
            extra_trees.fit(X_train, y_train)
            random_forest.fit(X_train, y_train)
            for column, model in enumerate(tree_models, start=1):
                oof[valid, column] = model.predict(X_valid)

            scaled_models = (
                HuberRegressor(epsilon=1.35, alpha=15.0, max_iter=1000),
                BayesianRidge(
                    max_iter=1000,
                    alpha_1=1e-4,
                    alpha_2=1e-4,
                    lambda_1=1e-4,
                    lambda_2=1e-4,
                ),
                ElasticNetCV(
                    l1_ratio=[0.1, 0.5, 0.9],
                    cv=3,
                    random_state=seed,
                    max_iter=2000,
                ),
                KernelRidge(alpha=1.0, kernel="polynomial", degree=2, coef0=1.0),
                SVR(kernel="rbf", C=10.0, epsilon=0.1),
            )
            for column, model in enumerate(scaled_models, start=5):
                model.fit(scaled_train, y_train)
                oof[valid, column] = model.predict(scaled_valid)

            self.fold_models_.append((booster, tree_models, scaled_models))

        prior = np.ones(10) / 10

        def objective(weights):
            residual = y - oof @ weights
            absolute = np.abs(residual)
            huber = np.where(
                absolute <= 3.0,
                0.5 * residual**2,
                3.0 * (absolute - 1.5),
            )
            return np.mean(huber) + 0.05 * np.sum((weights - prior) ** 2)

        result = minimize(
            objective,
            np.ones(10) / 10,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 10,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.convex_weights_ = result.x if result.success else prior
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
        ).fit(oof, y)

        blended = self._blend(oof, oof_std)
        self.calibrator_ = LinearRegression().fit(blended.reshape(-1, 1), y)
        self.y_min_, self.y_max_ = np.min(y), np.max(y)
        return self

    def _blend(self, predictions, standardized):
        return (
            0.50 * (predictions @ self.convex_weights_)
            + 0.30 * self.ridge_meta_.predict(standardized)
            + 0.20 * self.enet_meta_.predict(predictions)
        )

    def predict(self, X, *, X_scaled):
        predictions = np.zeros((len(X), 10), dtype=np.float64)
        dmatrix = xgb.DMatrix(X)
        for booster, tree_models, scaled_models in self.fold_models_:
            predictions[:, 0] += booster.predict(dmatrix) / 5.0
            for column, model in enumerate(tree_models, start=1):
                predictions[:, column] += model.predict(X) / 5.0
            for column, model in enumerate(scaled_models, start=5):
                predictions[:, column] += model.predict(X_scaled) / 5.0

        blended = self._blend(predictions, self.meta_scaler_.transform(predictions))
        calibrated = self.calibrator_.predict(blended.reshape(-1, 1))
        return np.clip(calibrated, self.y_min_, self.y_max_)


def projection_nodes(numeric, nonnegative, cap):
    """Build six recorded estimator nodes in the original block order."""
    return [
        numeric.skb.apply(
            NamedProjection(PCA(random_state=42), cap, f"pca_{cap}"), no_wrap=True
        ),
        numeric.skb.apply(
            NamedProjection(TruncatedSVD(random_state=42), cap, f"svd_{cap}"),
            no_wrap=True,
        ),
        numeric.skb.apply(
            NamedProjection(
                FastICA(random_state=42, max_iter=500, tol=1e-3),
                cap,
                f"ica_{cap}",
                optional=True,
            ),
            no_wrap=True,
        ),
        numeric.skb.apply(
            NamedProjection(
                GaussianRandomProjection(eps=0.1, random_state=42), cap, f"grp_{cap}"
            ),
            no_wrap=True,
        ),
        numeric.skb.apply(
            NamedProjection(SparseRandomProjection(random_state=42), cap, f"srp_{cap}"),
            no_wrap=True,
        ),
        nonnegative.skb.apply(
            NamedProjection(
                NMF(random_state=42, max_iter=500, init="nndsvda"),
                cap,
                f"nmf_{cap}",
                optional=True,
            ),
            no_wrap=True,
        ),
    ]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. test.csv feeds counts and label codes only.
    # Test prediction and submission output are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original single 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record preprocessing and fit the stack. Projections refit on the
    # outer training rows. Counts and label codes also include test rows.
    # The scored hold-out stays out of both. The inner OOF split is unchanged.
    nonconstant = X.skb.select(s.filter(
        lambda col: not pd.api.types.is_numeric_dtype(col.dtype) or col.nunique() > 1
    ))
    base = nonconstant.skb.apply(PruneNumericColumns(), no_wrap=True)
    is_numeric = base.dtypes.map(pd.api.types.is_numeric_dtype)
    raw_numeric = base.loc[:, is_numeric]
    categories = base.loc[:, ~is_numeric].astype(str)

    numeric = raw_numeric.fillna(0).astype(np.float32)
    empty_numeric = numeric.iloc[:, :0]
    row_stats = empty_numeric.assign(
        row_active_sum=numeric.sum(axis=1),
        row_active_mean=numeric.mean(axis=1),
        row_active_std=numeric.std(axis=1),
    )
    row_stats = (numeric.shape[1] > 0).skb.if_else(row_stats, empty_numeric)

    nonnegative = numeric.clip(lower=0)
    projections_5 = projection_nodes(numeric, nonnegative, 5)
    projections_10 = projection_nodes(numeric, nonnegative, 10)
    shared_columns = test_data.columns.intersection(categories.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    frequencies = categories.skb.apply(
        CategoryCounts(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    category_codes = categories.skb.apply(
        CategoryLabelCodes(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )

    encoded_base = raw_numeric.skb.concat([category_codes], axis=1).reindex(
        columns=base.columns
    )
    features = (
        encoded_base.skb.concat(
            [row_stats, *projections_5, *projections_10, frequencies], axis=1
        )
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )
    raw_array = features.to_numpy()
    scaled = raw_array.skb.apply(RobustScaler(), no_wrap=True)

    # Keep the original inner OOF folds and early-stopping rows, drawn only
    # from outer training rows. RobustScaler is fitted before those inner splits,
    # as in the original. The marked target is passed unchanged to the predictor.
    inner = raw_array.skb.apply(GetXY(), y=y, no_wrap=True)
    pred = raw_array.skb.apply(
        OOFMetaEnsemble(),
        y=y,
        fit_kwargs={
            "X_scaled": scaled,
            "splits": inner["splits"],
            "eval_set": inner["eval_set"],
        },
        predict_kwargs={"X_scaled": scaled},
    )

    # 4. Score the calibrated, clamped predictions on the single outer hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
