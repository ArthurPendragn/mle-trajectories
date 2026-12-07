import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from skrubify.scoring import PooledR2Scoring
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils import check_random_state
from skrub import selectors as s


N_SPLITS = 5
SEED = 42
FOLD_COLUMN = "__skrub_original_fold__"
MODEL_COLS = ["catboost", "xgboost", "lightgbm", "ridge"]
ES_FRACTION = 0.2
PATIENCE = 50
RIDGE_ALPHAS = np.logspace(-2, 4, 20)

NON_NUMERIC = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
BINARY = s.filter(
    lambda col: set(pd.Series(col).dropna().unique()).issubset({0, 1})
)
NON_CONSTANT = s.filter(lambda col: col.nunique() > 1)

# Shared with the inner weight fit so the four scored models and the models
# that only exist to learn blend weights use the same hyperparameters.
CB_PARAMS = dict(
    iterations=1500,
    learning_rate=0.03,
    depth=4,
    l2_leaf_reg=5.0,
    subsample=0.8,
    eval_metric="RMSE",
    verbose=False,
    allow_writing_files=False,
)
XGB_PARAMS = dict(
    n_estimators=1800,
    objective="reg:squarederror",
    eval_metric="rmse",
    learning_rate=0.01,
    max_depth=3,
    subsample=0.75,
    colsample_bytree=0.7,
    reg_alpha=2.0,
    reg_lambda=5.0,
    tree_method="hist",
    early_stopping_rounds=PATIENCE,
    verbosity=0,
)
LGB_PARAMS = dict(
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
    verbose=-1,
)


class GetXY(TransformerMixin, BaseEstimator):
    """Carve an early-stopping eval set out of this fold's training rows."""

    def __init__(self, test_size=ES_FRACTION, random_state=SEED):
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
        # Same keys as fit_transform. Fit-only values are unused at predict time;
        # stratum still looks the keys up.
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class TargetBounds(TransformerMixin, BaseEstimator):
    """Min and max of the fold's raw training target, reused at predict time."""

    def fit(self, X, y):
        values = np.asarray(y, dtype=np.float64).reshape(-1)
        self.minimum_ = float(np.min(values))
        self.maximum_ = float(np.max(values))
        return self

    def transform(self, X):
        return {"minimum": self.minimum_, "maximum": self.maximum_}


class FoldCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_seed=int(np.asarray(fold_seed).reshape(-1)[0]))
        return super().fit(X, y, **kwargs)


class FoldXGBRegressor(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(np.asarray(fold_seed).reshape(-1)[0]))
        return super().fit(X, y, **kwargs)

    def _create_dmatrix(self, ref=None, **kwargs):
        # The original called xgb.train on a DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict keeps every tree grown before stopping.
        # XGBRegressor.predict would truncate at best_iteration.
        matrix = xgb.DMatrix(X, missing=self.missing, nthread=self.n_jobs)
        return self.get_booster().predict(matrix)


class FoldLGBMRegressor(lgb.LGBMRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(np.asarray(fold_seed).reshape(-1)[0]))
        return super().fit(X, y, **kwargs)


def training_fold_seed(fold_values):
    """Recover the original ``42 + fold`` from the fold id absent in training."""
    counts = np.bincount(
        np.asarray(fold_values, dtype=np.int64), minlength=N_SPLITS
    )
    return SEED + int(np.argmin(counts))


def kfold_ids(n_rows):
    """Fold id of every row under KFold(5, shuffle=True, random_state=42)."""
    ranks = check_random_state(SEED).permutation(n_rows).argsort()
    fold_size = n_rows // N_SPLITS
    larger = n_rows % N_SPLITS
    boundary = larger * (fold_size + 1)
    ids = np.empty(n_rows, dtype=np.int64)
    head = ranks < boundary
    ids[head] = ranks[head] // (fold_size + 1)
    ids[~head] = larger + (ranks[~head] - boundary) // fold_size
    return ids


def _categorical_names(frame):
    return [
        col
        for col in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[col])
    ]


def _fit_views(frame, use_feature_eng):
    """Label-encode and, when requested, add the original row aggregates.

    The encoder vocabulary, binary columns, and non-constant columns are fit
    on ``frame`` only. Callers pass one inner-training slice.
    """
    cat_features = _categorical_names(frame)
    X_cb = frame.copy()
    for col in cat_features:
        X_cb[col] = X_cb[col].astype(str)
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    )
    X_num = frame.copy()
    if cat_features:
        X_num[cat_features] = encoder.fit_transform(X_cb[cat_features].astype(str))
    X_num = X_num.apply(pd.to_numeric, errors="coerce").fillna(0)
    binary_cols = []
    if use_feature_eng:
        binary_cols = [
            col
            for col in X_num.columns
            if set(X_num[col].dropna().unique()).issubset({0, 1})
        ]
        if binary_cols:
            X_num = X_num.copy()
            X_num["row_binary_sum"] = (X_num[binary_cols] == 1).sum(axis=1)
        X_num = X_num.copy()
        X_num["row_sparsity"] = (X_num == 0).sum(axis=1) / X_num.shape[1]
        kept = [col for col in X_num.columns if X_num[col].nunique() > 1]
        X_num = X_num[kept].copy()
    return X_cb, X_num, {
        "cat_features": cat_features,
        "encoder": encoder,
        "binary_cols": binary_cols,
        "columns": list(X_num.columns),
        "use_feature_eng": use_feature_eng,
    }


def _apply_views(frame, state):
    cat_features = state["cat_features"]
    X_cb = frame.copy()
    for col in cat_features:
        X_cb[col] = X_cb[col].astype(str)
    X_num = frame.copy()
    if cat_features:
        X_num[cat_features] = state["encoder"].transform(X_cb[cat_features].astype(str))
    X_num = X_num.apply(pd.to_numeric, errors="coerce").fillna(0)
    if state["use_feature_eng"]:
        binary_cols = state["binary_cols"]
        if binary_cols:
            X_num = X_num.copy()
            X_num["row_binary_sum"] = (X_num[binary_cols] == 1).sum(axis=1)
        X_num = X_num.copy()
        X_num["row_sparsity"] = (X_num == 0).sum(axis=1) / X_num.shape[1]
    return X_cb, X_num[state["columns"]]


def _split_early_stopping(X_cb, X_num, y):
    """Same 20% carve-out GetXY uses, shared by the cat and numeric views."""
    fit_idx, stop_idx = train_test_split(
        np.arange(len(X_cb)), test_size=ES_FRACTION, random_state=SEED
    )
    return (
        X_cb.iloc[fit_idx],
        X_cb.iloc[stop_idx],
        X_num.iloc[fit_idx],
        X_num.iloc[stop_idx],
        y[fit_idx],
        y[stop_idx],
    )


def _member_predictions(X_train, y_raw, X_score, *, use_feature_eng, use_log, seed):
    """Train the four members on ``X_train`` and predict ``X_score`` in raw y."""
    y_raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    minimum = float(np.min(y_raw))
    shift = 0.0 if minimum > 0.0 else float(np.abs(minimum) + 1.0)
    y_model = np.log(y_raw + shift) if use_log else y_raw
    X_cb, X_num, state = _fit_views(X_train, use_feature_eng)
    X_cb_score, X_num_score = _apply_views(X_score, state)
    cb_fit, cb_stop, num_fit, num_stop, y_fit, y_stop = _split_early_stopping(
        X_cb, X_num, y_model
    )

    catboost = FoldCatBoostRegressor(random_seed=SEED, **CB_PARAMS)
    catboost.fit(
        cb_fit,
        y_fit,
        fold_seed=seed,
        cat_features=state["cat_features"],
        eval_set=(cb_stop, y_stop),
        early_stopping_rounds=PATIENCE,
        verbose=False,
    )
    xgb_model = FoldXGBRegressor(random_state=SEED, **XGB_PARAMS)
    xgb_model.fit(
        num_fit,
        y_fit,
        fold_seed=seed,
        eval_set=[(num_stop, y_stop)],
        verbose=False,
    )
    lgb_model = FoldLGBMRegressor(random_state=SEED, **LGB_PARAMS)
    lgb_model.fit(
        num_fit,
        y_fit,
        fold_seed=seed,
        eval_set=[(num_stop, y_stop)],
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
    )
    scaler = StandardScaler()
    ridge = RidgeCV(alphas=RIDGE_ALPHAS)
    ridge.fit(scaler.fit_transform(X_num.fillna(0)), y_model)
    columns = np.column_stack(
        [
            catboost.predict(X_cb_score),
            xgb_model.predict(X_num_score),
            lgb_model.predict(X_num_score),
            ridge.predict(scaler.transform(X_num_score.fillna(0))),
        ]
    )
    if use_log:
        columns = np.exp(columns) - shift
    return columns


class NNLSBlend(RegressorMixin, BaseEstimator):
    """Learn blend weights on an inner KFold, then weight the outer models.

    ``X`` at predict time is the four outer models' raw-y predictions. Those
    models are plan nodes; this estimator only fits the weights. The inner
    folds never see the rows the outer plan is scoring.
    """

    def __init__(self, use_nnls=True, use_feature_eng=True, use_log=True):
        self.use_nnls = use_nnls
        self.use_feature_eng = use_feature_eng
        self.use_log = use_log

    def fit(self, X, y, *, features, lower, upper):
        self.lower_ = float(np.asarray(lower).reshape(-1)[0])
        self.upper_ = float(np.asarray(upper).reshape(-1)[0])
        if not self.use_nnls:
            self.weights_ = np.ones(4) / 4.0
            return self

        target = np.asarray(y, dtype=np.float64).reshape(-1)
        frame = features.reset_index(drop=True)
        oof = np.zeros((len(target), 4), dtype=np.float64)
        inner = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for fold, (train_idx, held_idx) in enumerate(inner.split(frame)):
            # Inner member seed follows that inner fold. The scored models use
            # the outer 42 + fold seed recovered on the plan, not this one.
            oof[held_idx] = _member_predictions(
                frame.iloc[train_idx],
                target[train_idx],
                frame.iloc[held_idx],
                use_feature_eng=self.use_feature_eng,
                use_log=self.use_log,
                seed=SEED + fold,
            )
        weights, _ = nnls(oof, target)
        total = float(weights.sum())
        self.weights_ = weights / total if total > 0.0 else np.ones(4) / 4.0
        return self

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            values = X[MODEL_COLS].to_numpy(dtype=np.float64)
        else:
            values = np.asarray(X, dtype=np.float64)
            if values.ndim == 1:
                values = values.reshape(-1, 4)
        blend = values @ self.weights_
        return np.clip(blend, self.lower_, self.upper_)


def invert_log(prediction, shift, mode):
    """Map a log-domain member prediction back to raw y. Fit mode has no array."""
    if mode in ("fit", "fit_transform", "preview") or prediction is None:
        return None
    if not isinstance(prediction, (np.ndarray, pd.Series, pd.DataFrame, list)):
        return None
    return np.exp(np.asarray(prediction, dtype=float).reshape(-1)) - shift


def _row_index(frame):
    if isinstance(frame, pd.DataFrame):
        return frame.index
    return pd.RangeIndex(len(frame))


def assemble_predictions(frame, cb, xgb_pred, lgb_pred, ridge, mode):
    """Stack the four raw-y member predictions on the rows being scored.

    In fit mode the member nodes are estimators (or a shorter early-stopping
    subset). The blend does not read those values: it learns weights from the
    inner out-of-fold matrix.
    """
    index = _row_index(frame)
    if mode in ("fit", "fit_transform", "preview"):
        # Zeros, not NaNs: the blend ignores this frame and learns weights from
        # the inner out-of-fold matrix. An all-NaN frame fails input checks.
        return pd.DataFrame(0.0, index=index, columns=list(MODEL_COLS))
    data = {}
    for name, values in zip(MODEL_COLS, (cb, xgb_pred, lgb_pred, ridge)):
        if values is None:
            raise RuntimeError(f"{name} produced no prediction in {mode} mode")
        array = np.asarray(values, dtype=float).reshape(-1)
        if len(array) != len(index):
            raise RuntimeError(
                f"{name} prediction length {len(array)} != {len(index)} rows"
            )
        data[name] = array
    return pd.DataFrame(data, index=index)


def add_row_aggregates(encoded):
    """Row binary sum, sparsity, then drop columns constant on the training fold.

    The binary-sum column is omitted when the fold has no binary columns, and
    sparsity's denominator includes that column only in that case. Both the
    column choice and the constant-column drop are frozen from the training
    rows by the selectors.
    """
    binary = encoded.skb.select(BINARY)
    has_binary = (binary.shape[1] > 0).skb.apply_func(int)
    binary_sum = (binary == 1).sum(axis=1).to_frame("row_binary_sum")
    with_sum = encoded.skb.concat([binary_sum.iloc[:, :has_binary]], axis=1)
    sparsity = (with_sum == 0).sum(axis=1) / with_sum.shape[1]
    return with_sum.assign(row_sparsity=sparsity).skb.select(NON_CONSTANT)


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training read. The original does not score test.csv, and
    # its encoder is not fit on test levels.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target. The outer split is the original shuffled KFold.
    # Fold ids are a function of row position and the splitter seed, so the
    # booster seed 42 + fold can be recovered from the id missing in training.
    n_rows = data.shape[0]
    fold_ids = n_rows.skb.apply_func(kfold_ids)
    y = data["y"].skb.mark_as_y()
    X_marked = (
        data.drop(columns=["ID", "y"])
        .assign(**{FOLD_COLUMN: fold_ids})
        .skb.mark_as_X(
            cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
            split_kwargs={},
        )
    )
    fold_seed = X_marked[FOLD_COLUMN].skb.apply_func(training_fold_seed)
    X = X_marked.drop(columns=[FOLD_COLUMN])

    # 3. Two feature views. Ordinal codes replace the original full-table
    # LabelEncoder and are refit on each fold's training rows. Unknown
    # categories become -1; test.csv is not consulted.
    categorical = X.skb.select(NON_NUMERIC).astype(str).fillna("nan")
    X_cb = X.skb.drop(NON_NUMERIC).skb.concat([categorical], axis=1)[X.columns]
    cat_features = categorical.columns.tolist()
    ordinal = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    ).set_output(transform="pandas")
    encoded = (
        X_cb.skb.apply(ordinal, cols=NON_NUMERIC)[X.columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    engineered = add_row_aggregates(encoded)

    # Shift and clip bounds come from the fold's raw y. Every training y is
    # positive here, so the shift is 0; the inverse still uses the fitted min
    # rather than the scored rows.
    bounds = X.skb.apply(TargetBounds(), y=y, no_wrap=True)
    minimum = bounds["minimum"]
    shift = (minimum > 0).skb.if_else(
        0.0, minimum.skb.apply_func(np.abs) + 1.0
    )
    y_log = (y + shift).skb.apply_func(np.log)

    def member_frame(numeric, use_log):
        """Four outer models. Early stopping is carved from the training rows.

        The original stopped on the fold it then scored. Patience stays 50 and
        the round caps stay 1500 / 1800; the eval rows are 20% of the training
        fold. Ridge does not stop early and sees the whole training fold.
        """
        model_y = y_log if use_log else y
        cb_parts = X_cb.skb.apply(
            GetXY(test_size=ES_FRACTION, random_state=SEED),
            y=model_y,
            no_wrap=True,
        )
        num_parts = numeric.skb.apply(
            GetXY(test_size=ES_FRACTION, random_state=SEED),
            y=model_y,
            no_wrap=True,
        )
        cb = cb_parts["X"].skb.apply(
            FoldCatBoostRegressor(random_seed=SEED, **CB_PARAMS),
            y=cb_parts.get("y", model_y),
            fit_kwargs={
                "fold_seed": fold_seed,
                "cat_features": cat_features,
                "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
                "early_stopping_rounds": PATIENCE,
                "verbose": False,
            },
        )
        xgb_pred = num_parts["X"].skb.apply(
            FoldXGBRegressor(random_state=SEED, **XGB_PARAMS),
            y=num_parts.get("y", model_y),
            fit_kwargs={
                "fold_seed": fold_seed,
                "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
                "verbose": False,
            },
        )
        lgb_pred = num_parts["X"].skb.apply(
            FoldLGBMRegressor(random_state=SEED, **LGB_PARAMS),
            y=num_parts.get("y", model_y),
            fit_kwargs={
                "fold_seed": fold_seed,
                "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
                "callbacks": [lgb.early_stopping(PATIENCE, verbose=False)],
            },
        )
        scaled = numeric.fillna(0).skb.apply(StandardScaler())
        ridge = scaled.skb.apply(RidgeCV(alphas=RIDGE_ALPHAS), y=model_y)

        mode = skrub.eval_mode()
        cb_raw = (
            cb.skb.apply_func(invert_log, shift, mode) if use_log else cb
        )
        xgb_raw = (
            xgb_pred.skb.apply_func(invert_log, shift, mode) if use_log else xgb_pred
        )
        lgb_raw = (
            lgb_pred.skb.apply_func(invert_log, shift, mode) if use_log else lgb_pred
        )
        ridge_raw = (
            ridge.skb.apply_func(invert_log, shift, mode) if use_log else ridge
        )
        return X.skb.apply_func(
            assemble_predictions, cb_raw, xgb_raw, lgb_raw, ridge_raw, mode
        )

    def blended(numeric, use_log, use_nnls, use_feature_eng):
        """Outer-model predictions, weighted and clipped back to the fold's y.

        NNLS weights are fit on inner out-of-fold predictions from the outer
        training rows only, then applied to these outer models. Uniform
        weights skip that fit. The original instead fit one NNLS on the same
        outer out-of-fold rows it scored.
        """
        return member_frame(numeric, use_log).skb.apply(
            NNLSBlend(
                use_nnls=use_nnls,
                use_feature_eng=use_feature_eng,
                use_log=use_log,
            ),
            y=y,
            fit_kwargs={
                "features": X,
                "lower": bounds["minimum"],
                "upper": bounds["maximum"],
            },
        )

    # The original scores these four configurations and no others.
    variants = {
        "Baseline (Full Pipeline with Log Transform, Feature Eng, NNLS)": blended(
            engineered, use_log=True, use_nnls=True, use_feature_eng=True
        ),
        "Ablation 1 (Without Log Target Transform)": blended(
            engineered, use_log=False, use_nnls=True, use_feature_eng=True
        ),
        "Ablation 2 (Without Row Aggregations & Zero-Variance Filtering)": blended(
            encoded, use_log=True, use_nnls=True, use_feature_eng=False
        ),
        "Ablation 3 (Without NNLS Optimization / Uniform Average Blend)": blended(
            engineered, use_log=True, use_nnls=False, use_feature_eng=True
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. R² on the raw target. One row per variant; the splitter is on mark_as_X.
    if __name__ == "__main__":
        # Score the corrected held-out predictions once, as in the original.
        scoring = PooledR2Scoring()
        search = scoring.finalize(pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring=scoring, error_score="raise"
        ), environment=pred.skb.get_data())
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            "Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
