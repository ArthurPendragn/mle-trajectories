import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder


N_SPLITS = 5
SEED = 42
FOLD_COLUMN = "__skrub_validation_fold__"
NAMED_CATEGORICALS = [
    "X0", "X1", "X2", "X3", "X4", "X5", "X6", "X8", "cat_features"
]


class LabelCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.codes_ = {}
        for col in X.columns:
            classes = LabelEncoder().fit(X[col]).classes_
            self.codes_[col] = pd.Series(np.arange(len(classes)), index=classes)
        return self

    def transform(self, X):
        # The original vocabulary included validation and optional test values.
        # Fit it on training rows only; unseen values get code -1.
        return pd.DataFrame(
            {
                f"{col}_le": X[col].map(codes).fillna(-1).astype(np.int64)
                for col, codes in self.codes_.items()
            },
            index=X.index,
        )


class FrequencyCodes(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.frequencies_ = {
            col: X[col].value_counts(normalize=True) for col in X.columns
        }
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                f"{col}_freq": X[col].map(freq).fillna(0).astype(float)
                for col, freq in self.frequencies_.items()
            },
            index=X.index,
        )


class DropNearConstant(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        std = X.std()
        self.columns_ = std[std > 1e-7].index
        return self

    def transform(self, X):
        return X[self.columns_]


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.T.drop_duplicates().index
        return self

    def transform(self, X):
        return X[self.columns_]


class NamedDecomposition(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, max_components=10):
        self.estimator = estimator
        self.prefix = prefix
        self.max_components = max_components

    def _initialize(self, X):
        # Keep the cap of 10 and the original runtime width rule.
        n_components = min(self.max_components, X.shape[1])
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]

    def fit(self, X, y=None):
        self._initialize(X)
        self.estimator_.fit(X)
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        return pd.DataFrame(
            self.estimator_.fit_transform(X), columns=self.columns_, index=X.index
        )

    def transform(self, X):
        return pd.DataFrame(
            self.estimator_.transform(X), columns=self.columns_, index=X.index
        )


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


class FoldXGBRegressor(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)

    def _create_dmatrix(self, ref=None, **kwargs):
        # Match native xgb.train: use DMatrix rather than QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X, **kwargs):
        # Native Booster.predict used all retained trees, not best_iteration.
        kwargs.setdefault(
            "iteration_range", (0, self.get_booster().num_boosted_rounds())
        )
        return super().predict(X, **kwargs)


class FoldLGBMRegressor(LGBMRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)


class FoldCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(X, y, **kwargs)


class FoldExtraTreesRegressor(ExtraTreesRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)


def record_features(X):
    nonnumeric = ~X.dtypes.map(pd.api.types.is_numeric_dtype)
    df = X.astype(X.dtypes.where(~nonnumeric, "str").to_dict())

    # Preserve the original dtype tests and append fallback categorical
    # columns in their input order.
    dtypes = df.dtypes
    names = df.columns
    starts_with_x = names.astype(str).str.startswith("X")
    excluded_dtypes = dtypes.eq(np.number) | dtypes.eq(int) | dtypes.eq(float)
    primary = (
        dtypes.eq(object)
        | (starts_with_x & ~excluded_dtypes)
        | names.isin(NAMED_CATEGORICALS)
    )
    cat_cols = names[primary.to_numpy()].append(
        names[(nonnumeric & ~primary).to_numpy()]
    )
    num_cols = names[~(primary | nonnumeric).to_numpy()]

    cat = df[cat_cols].astype(str)
    labels = cat.skb.apply(LabelCodes(), no_wrap=True)
    frequencies = cat.skb.apply(FrequencyCodes(), no_wrap=True)
    numeric = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # Restore the original interleaved label/frequency column order.
    n_cat = cat_cols.size
    slots = (2 * n_cat).skb.apply_func(np.arange)
    encoded_names = (cat_cols + "_le").append(cat_cols + "_freq")
    encoded_order = encoded_names.take(slots // 2 + (slots % 2) * n_cat)
    encoded = labels.skb.concat([frequencies, numeric], axis=1)[
        encoded_order.append(num_cols)
    ]

    # Learn each column filter and decomposition on the current fit rows,
    # rather than on the complete training table.
    nonconstant = encoded.skb.apply(DropNearConstant(), no_wrap=True)
    unique = nonconstant.skb.apply(DropDuplicateColumns(), no_wrap=True)
    pca = unique.skb.apply(
        NamedDecomposition(PCA(random_state=42), "pca"), no_wrap=True
    )
    ica = unique.skb.apply(
        NamedDecomposition(
            FastICA(random_state=42, max_iter=500, tol=1e-3), "ica"
        ),
        no_wrap=True,
    )
    tsvd = unique.skb.apply(
        NamedDecomposition(TruncatedSVD(random_state=42), "tsvd"), no_wrap=True
    )
    return unique.skb.concat([pca, ica, tsvd], axis=1)


def stack_predictions(p_xgb, p_lgb, p_cb, p_et, mode):
    if mode == "fit":
        return None
    return np.column_stack((p_xgb, p_lgb, p_cb, p_et))


def record_base_predictions(X, y, fold_seed):
    features = record_features(X)

    # XGBoost and CatBoost originally stopped on the scored fold. Keep their
    # patience and round limits, but carve an 80/20 split out of the fit rows.
    parts = features.skb.apply(GetXY(), y=y, no_wrap=True)
    X_fit = parts["X"]
    y_fit = parts.get("y", y)
    X_val, y_val = parts["X_val"], parts["y_val"]

    p_xgb = X_fit.skb.apply(
        FoldXGBRegressor(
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
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "verbose": False,
            "fold_seed": fold_seed,
        },
    )

    # The empty callback list did not enable LightGBM early stopping. Train
    # on all fit rows; the eval set is only for monitoring and excludes the
    # scored fold.
    p_lgb = features.skb.apply(
        FoldLGBMRegressor(
            n_estimators=1500,
            learning_rate=0.008,
            max_depth=3,
            num_leaves=7,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        ),
        y=y,
        fit_kwargs={
            "eval_set": [(X_val, y_val)],
            "callbacks": [],
            "fold_seed": fold_seed,
        },
    )

    p_cb = X_fit.skb.apply(
        FoldCatBoostRegressor(
            iterations=1500,
            learning_rate=0.01,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_fit,
        fit_kwargs={
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
            "fold_seed": fold_seed,
        },
    )

    p_et = features.skb.apply(
        FoldExtraTreesRegressor(
            n_estimators=300,
            max_depth=6,
            max_features=0.6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        y=y,
        fit_kwargs={"fold_seed": fold_seed},
    )

    return p_xgb.skb.apply_func(
        stack_predictions, p_lgb, p_cb, p_et, skrub.eval_mode()
    )


class OOFBlendCalibration(TransformerMixin, BaseEstimator):
    """Fit the original SLSQP blend on OOF predictions within the fit rows."""

    def fit(self, X, y):
        target = np.asarray(y).ravel()
        oof = np.empty((len(target), 4))
        inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

        # These splits are internal to fitting the blend, not the scored CV.
        # The blend needs predictions on fit rows from models that did not
        # train on those rows.
        for fold, (fit_rows, blend_rows) in enumerate(inner_cv.split(X, target)):
            fit_data = {"features": X.iloc[fit_rows], "target": y.iloc[fit_rows]}
            blend_data = {"features": X.iloc[blend_rows]}

            with skrub.config_context(eager_data_ops=False):
                inner_X = skrub.var("features", fit_data["features"]).skb.mark_as_X(
                    cv=inner_cv,
                    split_kwargs={},
                )
                inner_y = skrub.var("target", fit_data["target"]).skb.mark_as_y()
                inner_pred = record_base_predictions(inner_X, inner_y, SEED + fold)
                learner = inner_pred.skb.make_learner()

            # Use the DataOp learner directly: calibration needs the row-level
            # predictions, not the fold scores from a grid search.
            learner.fit(fit_data)
            oof[blend_rows] = learner.predict(blend_data)

        def loss(weights):
            weights = np.maximum(0, np.asarray(weights))
            total = weights.sum()
            if total > 0:
                weights = weights / total
            return -r2_score(target, oof @ weights)

        result = minimize(
            loss,
            np.ones(4) / 4.0,
            method="SLSQP",
            bounds=[(0, 1)] * 4,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        weights = result.x
        if weights.sum() > 0:
            weights = weights / weights.sum()

        # The original learned both from the scored targets. Here the blend
        # weights and clipping bounds never see the outer scored fold.
        self.weights_ = weights
        self.lower_, self.upper_ = np.percentile(target, [0.05, 99.95])
        return self

    def transform(self, X):
        return {
            "weights": self.weights_,
            "lower": self.lower_,
            "upper": self.upper_,
        }


def blend_and_clip(predictions, calibration, mode):
    if mode == "fit":
        return None
    return np.clip(
        predictions @ calibration["weights"],
        calibration["lower"],
        calibration["upper"],
    )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Drop the optional test read,
    #    the unused X_xgb preprocessing branch, and submission generation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and the design matrix with the original KFold.
    #    Reproduce the shuffled fold bins to recover the original 42 + fold
    #    seeds. The bin tag is metadata only and is dropped before preprocessing.
    y = data["y"].skb.mark_as_y()
    n_rows = data.shape[0]
    fold_numbers = skrub.as_data_op(np.arange(N_SPLITS))
    fold_ordinals = fold_numbers + 1
    fold_ends = (n_rows // N_SPLITS) * fold_ordinals + fold_ordinals.skb.apply_func(
        np.minimum, n_rows % N_SPLITS
    )
    rng = skrub.as_data_op(SEED).skb.apply_func(np.random.RandomState)
    shuffled_ranks = rng.permutation(n_rows).argsort()
    fold_ids = fold_ends.skb.apply_func(np.searchsorted, shuffled_ranks, side="right")
    X = (
        data.drop(columns=["ID", "y"])
        .assign(**{FOLD_COLUMN: fold_ids})
        .skb.mark_as_X(
            cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
            split_kwargs={},
        )
    )

    # 3. Record preprocessing, the four base models, and the calibrated blend.
    missing_fold = fold_numbers.skb.apply_func(np.setdiff1d, X[FOLD_COLUMN].unique())
    fold_seed = SEED + missing_fold.min(initial=N_SPLITS)
    raw_features = X.drop(columns=[FOLD_COLUMN])
    base_predictions = record_base_predictions(raw_features, y, fold_seed)
    calibration = raw_features.skb.apply(OOFBlendCalibration(), y=y, no_wrap=True)
    pred = base_predictions.skb.apply_func(
        blend_and_clip, calibration, skrub.eval_mode()
    )

    # 4. Score with the splitter on mark_as_X. Grid search reports mean fold R²
    #    rather than the original pooled R² on the OOF rows used to tune the blend.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
