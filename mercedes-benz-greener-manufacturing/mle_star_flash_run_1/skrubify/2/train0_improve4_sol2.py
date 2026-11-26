import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from skrub import selectors as s


N_SPLITS = 5
RANDOM_STATE = 42
MODEL_COLS = ["catboost", "xgboost", "lightgbm", "ridge"]

NON_NUMERIC = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
BINARY = s.filter(lambda col: col.isin([0, 1]).all())
NON_CONSTANT = s.filter(lambda col: col.nunique() > 1)


class TargetMinimum(TransformerMixin, BaseEstimator):
    """Retain the training target minimum for the shifted log and its inverse."""

    def fit(self, X, y):
        self.minimum_ = np.min(np.asarray(y))
        return self

    def transform(self, X):
        return {"minimum": self.minimum_}


class GetXY(TransformerMixin, BaseEstimator):
    """Split only the current fit's training rows for early stopping."""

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


class FoldCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(X, y, **kwargs)


class FoldXGBRegressor(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)

    def _create_dmatrix(self, ref=None, **kwargs):
        # Match the original xgb.train inputs rather than using QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict used all the trained trees, including those after
        # best_iteration; the default XGBRegressor.predict would omit them.
        matrix = xgb.DMatrix(X, missing=self.missing, nthread=self.n_jobs)
        return self.get_booster().predict(matrix)


class FoldLGBMRegressor(lgb.LGBMRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)


class NNLSBlend(RegressorMixin, BaseEstimator):
    def fit(self, X, y, *, oof, lower, upper):
        weights, _ = nnls(oof[MODEL_COLS].to_numpy(), np.asarray(y))
        total = weights.sum()
        self.weights_ = weights / total if total > 0 else np.ones(4) / 4
        self.lower_ = lower
        self.upper_ = upper
        return self

    def predict(self, X):
        blend = np.dot(X[MODEL_COLS].to_numpy(), self.weights_)
        return np.clip(blend, self.lower_, self.upper_)


def inverse_log_prediction(prediction, shift, mode):
    # In fit mode a prediction node holds an estimator, not an array.
    if mode == "fit":
        return None
    return np.exp(prediction) - shift


def base_predictions(X, y, fold_seed):
    """Record the four base models and return their raw-scale predictions."""
    categorical = X.skb.select(NON_NUMERIC)
    numeric = X.skb.drop(NON_NUMERIC)
    categorical = categorical.astype(str).fillna("nan")
    X_cb = numeric.skb.concat([categorical], axis=1)[X.columns]
    cat_features = categorical.columns.tolist()

    # Use the same sorted codes as LabelEncoder, but learn the vocabulary on
    # training rows only. Categories unseen during fitting receive -1.
    ordinal = OrdinalEncoder(
        handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
    ).set_output(transform="pandas")
    encoded = X_cb.skb.apply(ordinal, cols=NON_NUMERIC)[X.columns]
    encoded = encoded.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Fit the binary and nonconstant column selections on training rows only.
    # Sparsity includes the binary sum column if and only if that column exists.
    binary = encoded.skb.select(BINARY)
    has_binary = (binary.shape[1] > 0).skb.apply_func(int)
    binary_sum = (binary == 1).sum(axis=1).to_frame("row_binary_sum")
    with_binary_sum = encoded.skb.concat(
        [binary_sum.iloc[:, :has_binary]], axis=1
    )
    sparsity = (with_binary_sum == 0).sum(axis=1) / with_binary_sum.shape[1]
    X_num = with_binary_sum.assign(row_sparsity=sparsity).skb.select(NON_CONSTANT)

    # Keep the shifted-log formula, fitting the shift on training labels only.
    minimum = X.skb.apply(TargetMinimum(), y=y, no_wrap=True)["minimum"]
    shift = (minimum > 0).skb.if_else(
        0.0, minimum.skb.apply_func(np.abs) + 1.0
    )
    y_log = (y + shift).skb.apply_func(np.log)

    # The original early-stopped on the scored rows. Keep the patience and
    # 20% validation fraction, but carve the eval sets out of training rows.
    cb_parts = X_cb.skb.apply(GetXY(), y=y_log, no_wrap=True)
    num_parts = X_num.skb.apply(GetXY(), y=y_log, no_wrap=True)

    cb = cb_parts["X"].skb.apply(
        FoldCatBoostRegressor(
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=cb_parts.get("y", y_log),
        fit_kwargs={
            "fold_seed": fold_seed,
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = num_parts["X"].skb.apply(
        FoldXGBRegressor(
            n_estimators=1800,
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.01,
            max_depth=3,
            subsample=0.75,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            early_stopping_rounds=50,
        ),
        y=num_parts.get("y", y_log),
        fit_kwargs={
            "fold_seed": fold_seed,
            "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
            "verbose": False,
        },
    )
    lgb_pred = num_parts["X"].skb.apply(
        FoldLGBMRegressor(
            n_estimators=1800,
            objective="regression",
            metric="rmse",
            learning_rate=0.015,
            num_leaves=15,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42,
            verbose=-1,
        ),
        y=num_parts.get("y", y_log),
        fit_kwargs={
            "fold_seed": fold_seed,
            "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        },
    )
    scaled = X_num.fillna(0).skb.apply(StandardScaler())
    ridge = scaled.skb.apply(
        RidgeCV(alphas=np.logspace(-2, 4, 20)), y=y_log
    )

    mode = skrub.eval_mode()
    return X[[]].assign(
        catboost=cb.skb.apply_func(inverse_log_prediction, shift, mode),
        xgboost=xgb_pred.skb.apply_func(inverse_log_prediction, shift, mode),
        lightgbm=lgb_pred.skb.apply_func(inverse_log_prediction, shift, mode),
        ridge=ridge.skb.apply_func(inverse_log_prediction, shift, mode),
    )


def cross_fitted_predictions(X_train, y_train):
    """Generate NNLS training predictions without seeing outer validation rows."""
    inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    # Build this separate, unscored learner graph only when fitting the blend.
    # Its marks are local to this callback, never part of the outer score graph.
    with skrub.config_context(eager_data_ops=False):
        inner_X = skrub.var("inner_X", None).skb.mark_as_X(
            cv=inner_cv, split_kwargs={}
        )
        inner_y = skrub.var("inner_y", None).skb.mark_as_y()
        inner_seed = skrub.var("inner_seed", RANDOM_STATE)
        inner_pred = base_predictions(inner_X, inner_y, inner_seed)

        # The inner splits generate an aligned OOF matrix, not scores. Each
        # fit reruns the same recorded preprocessing and four model branches.
        blocks = []
        for fold, (fit_rows, held_out_rows) in enumerate(inner_cv.split(X_train)):
            learner = inner_pred.skb.make_learner(fitted=False)
            learner.fit(
                {
                    "inner_X": X_train.iloc[fit_rows],
                    "inner_y": y_train.iloc[fit_rows],
                    "inner_seed": RANDOM_STATE + fold,
                }
            )
            blocks.append(
                learner.predict({"inner_X": X_train.iloc[held_out_rows]})
            )
    return pd.concat(blocks, axis=0).reindex(X_train.index)[MODEL_COLS]


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training CSV read. The test-file check, test predictions,
    # and submission output are not needed for scoring.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and design matrix. This is the outer plan's only
    # X mark; the original shuffled five-fold KFold determines the scored rows.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        split_kwargs={},
    )

    # Recover KFold's fold IDs from row positions, without using target values.
    # The fold absent from the training rows gives the original 42 + fold seed.
    n_rows = data.shape[0]
    row_positions = n_rows.skb.apply_func(np.arange)
    rng = skrub.as_data_op(RANDOM_STATE).skb.apply_func(np.random.RandomState)
    shuffled_ranks = rng.permutation(row_positions).skb.apply_func(np.argsort)
    boundary_numbers = np.arange(1, N_SPLITS)
    extras = (n_rows % N_SPLITS).skb.apply_func(np.minimum, boundary_numbers)
    boundaries = (n_rows // N_SPLITS) * boundary_numbers + extras
    fold_ids = boundaries.skb.apply_func(
        np.searchsorted, shuffled_ranks, side="right"
    )
    training_fold_counts = fold_ids[X.index].skb.apply_func(
        np.bincount, minlength=N_SPLITS
    )
    outer_seed = training_fold_counts.skb.apply_func(np.argmin) + RANDOM_STATE

    # 3. Record preprocessing, the four base models, and the NNLS blend.
    # The original learned blend weights and clipping bounds on the same
    # labels it scored. Here both come only from outer training rows.
    outer_predictions = base_predictions(X, y, outer_seed)
    oof = X.skb.apply_func(cross_fitted_predictions, y)
    raw_values = y.to_numpy()
    pred = outer_predictions.skb.apply(
        NNLSBlend(),
        y=y,
        fit_kwargs={
            "oof": oof,
            "lower": raw_values.skb.apply_func(np.min),
            "upper": raw_values.skb.apply_func(np.max),
        },
    )

    # 4. Score R² on the five outer folds. Grid search reports mean fold R²,
    # rather than the original pooled R² on the blend's own fitting rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
