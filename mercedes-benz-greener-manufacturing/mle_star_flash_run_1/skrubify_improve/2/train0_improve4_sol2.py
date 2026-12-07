import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from skrubify.scoring import PooledR2Scoring
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MEMBER_ORDER = ["catboost", "xgboost", "lightgbm", "ridge"]


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder branches; learn from fold plus test only."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # A Python list makes sklearn coerce missing values to the
                # string "nan". The source's test-present branch does this too.
                encoder.fit(list(set(X[col]).union(set(test_values[col]))))
            else:
                # Fitting the Series keeps genuine missing values distinct
                # from a literal "nan", with the missing label sorted last.
                encoder.fit(X[col])
            self.encoders_[col] = encoder
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        encoded = pd.DataFrame(index=X.index, columns=X.columns)
        for col, encoder in self.encoders_.items():
            # Preserve the source Unicode coercion without truncating unseen
            # fold-only strings to the fitted vocabulary's fixed character width.
            dtype = str if encoder.classes_.dtype.kind == "U" else encoder.classes_.dtype
            values = np.asarray(X[col], dtype=dtype)
            ranks = pd.Series(np.arange(len(encoder.classes_)), index=encoder.classes_)
            encoded[col] = (
                pd.Series(values, index=X.index).map(ranks).fillna(-1).astype(np.int64)
            )
        return encoded


class TargetMinimum(TransformerMixin, BaseEstimator):
    """Training-fold minimum. y > 0, so the log shift stays 0."""

    def fit(self, X, y):
        self.minimum_ = float(np.min(np.asarray(y, dtype=float)))
        return self

    def transform(self, X):
        return {"minimum": self.minimum_}


class GetXY(TransformerMixin, BaseEstimator):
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


class CloneableCatBoost(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y=None, *, fold_seed=42, **kwargs):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(X, y, **kwargs)


class AllTreesXGB(xgb.XGBRegressor):
    """Booster.predict keeps every fitted round, not only best_iteration."""

    def _create_dmatrix(self, ref=None, **kwargs):
        # The source trained and evaluated with ordinary native DMatrix objects.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def fit(self, X, y, *, fold_seed=42, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)

    def predict(self, X, **kwargs):
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


class FoldSeedLGBM(lgb.LGBMRegressor):
    """Fresh early-stopping callback each fit. predict uses best_iteration."""

    def fit(self, X, y, *, fold_seed=42, eval_set=None, **kwargs):
        self.set_params(random_state=int(fold_seed))
        if eval_set is not None:
            kwargs["eval_set"] = eval_set
        kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
        return super().fit(X, y, **kwargs)


def is_binary_column(col):
    return set(pd.Series(col).dropna().unique()).issubset({0, 1})


def is_varying(col):
    return col.nunique() > 1


class InnerFold(TransformerMixin, BaseEstimator):
    """One inner split; empty frames keep this fit-only branch safe at predict."""

    def __init__(self, fold):
        self.fold = fold

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        splits = KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
        tr, va = list(splits.split(X))[self.fold]
        target = pd.Series(np.asarray(y, dtype=float).reshape(-1), index=X.index)
        return {
            "X": X.iloc[tr],
            "X_val": X.iloc[va],
            "y": target.iloc[tr],
            "y_val": target.iloc[va],
        }

    def transform(self, X):
        empty = X.iloc[:0]
        target = pd.Series(index=empty.index, dtype=float)
        return {"X": empty, "X_val": empty, "y": target, "y_val": target}


class SplitTransformer(TransformerMixin, BaseEstimator):
    """Fit one learned operation on inner train, then transform inner validation."""

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None, **kwargs):
        self.fit_transform(X, y, **kwargs)
        return self

    def fit_transform(self, X, y=None, **kwargs):
        self.transformer_ = clone(self.transformer)
        train = self.transformer_.fit_transform(X["X"], X["y"], **kwargs)
        val = self.transformer_.transform(X["X_val"])
        if not isinstance(train, pd.DataFrame):
            train = pd.DataFrame(train, index=X["X"].index)
            val = pd.DataFrame(val, index=X["X_val"].index, columns=train.columns)
        self.empty_ = train.iloc[:0]
        return {**X, "X": train, "X_val": val}

    def transform(self, X):
        # Inner models only supply training OOF values for the blend weights.
        # No inner-model inference is needed on the scored outer rows.
        empty = self.empty_.reindex(index=X["X_val"].index)
        return {**X, "X": empty, "X_val": empty}


class FitOOF(TransformerMixin, BaseEstimator):
    """Fit one model on supplied train rows and emit indexed validation values."""

    def __init__(self, estimator, name):
        self.estimator = estimator
        self.name = name

    def fit(self, X, y=None, **kwargs):
        self.fit_transform(X, y, **kwargs)
        return self

    def fit_transform(self, X, y=None, *, X_fit, y_fit, row_index, **kwargs):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_fit, y_fit, **kwargs)
        values = np.asarray(self.estimator_.predict(X), dtype=float).reshape(-1)
        return pd.DataFrame({self.name: values}, index=row_index)

    def transform(self, X):
        return pd.DataFrame({self.name: np.zeros(len(X))})


def split_pair(train, val, parts):
    return skrub.deferred(dict)(
        X=train, X_val=val, y=parts["y"], y_val=parts["y_val"]
    )


def fit_oof(estimator, name, pair, *, train=None, row_index=None, **kwargs):
    """Build a single model node; fitting parameters stay graph dependencies."""
    if train is None:
        train = pair
    if row_index is None:
        row_index = pair["X_val"].index
    return pair["X_val"].skb.apply(
        FitOOF(estimator, name),
        no_wrap=True,
        fit_transform_kwargs={
            "X_fit": train["X"],
            "y_fit": train["y"],
            "row_index": row_index,
            **kwargs,
        },
    )


def assemble_oof(frames, X):
    # Each training row occurs in exactly one validation fold. Reindex before
    # fitting weights; the empty predict branch becomes an unused zero frame.
    return (
        skrub.deferred(pd.concat)(frames, axis=0)
        .groupby(level=0).mean().reindex(X.index).fillna(0)[list(MEMBER_ORDER)]
    )


def inner_features(parts, test_X):
    train, val = parts["X"], parts["X_val"]
    categorical = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = train.skb.select(categorical).columns
    string_dtypes = train.dtypes.where(~train.columns.isin(cat_columns), "str").to_dict()
    cb_train, cb_val = train.astype(string_dtypes), val.astype(string_dtypes)
    cb = split_pair(cb_train, cb_val, parts)
    cats = split_pair(cb_train[cat_columns], cb_val[cat_columns], parts)
    shared_columns = test_X.columns.intersection(cat_columns, sort=False)
    test_values = test_X[shared_columns].astype(str)
    codes = cats.skb.apply(
        SplitTransformer(FoldLabelEncoder()), no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    numeric_tr = train.drop(columns=cat_columns).apply(pd.to_numeric, errors="coerce")
    numeric_va = val.drop(columns=cat_columns).apply(pd.to_numeric, errors="coerce")
    encoded_tr = (
        numeric_tr
        .skb.concat([codes["X"]], axis=1)
        .reindex(columns=train.columns)
        .fillna(0)
    )
    encoded_va = (
        numeric_va
        .skb.concat([codes["X_val"]], axis=1)
        .reindex(columns=train.columns)
        .fillna(0)
    )
    binary_tr = encoded_tr.skb.select(s.filter(is_binary_column))
    binary_va = encoded_va[binary_tr.columns]
    has_binary = (binary_tr.shape[1] > 0).skb.apply_func(int)
    sum_tr = (binary_tr == 1).sum(axis=1).to_frame("row_binary_sum")
    sum_va = (binary_va == 1).sum(axis=1).to_frame("row_binary_sum")
    with_sum_tr = encoded_tr.skb.concat([sum_tr.iloc[:, :has_binary]], axis=1)
    with_sum_va = encoded_va.skb.concat([sum_va.iloc[:, :has_binary]], axis=1)
    sparse_tr = (with_sum_tr == 0).sum(axis=1) / with_sum_tr.shape[1]
    sparse_va = (with_sum_va == 0).sum(axis=1) / with_sum_va.shape[1]
    matrix_tr = (
        with_sum_tr.assign(row_sparsity=sparse_tr)
        .skb.select(s.filter(is_varying))
    )
    matrix_va = with_sum_va.assign(row_sparsity=sparse_va)[matrix_tr.columns]
    matrix = split_pair(matrix_tr, matrix_va, parts)
    scaled = split_pair(matrix_tr.fillna(0), matrix_va.fillna(0), parts).skb.apply(
        SplitTransformer(StandardScaler()), no_wrap=True
    )
    linear = split_pair(scaled["X"].to_numpy(), scaled["X_val"].to_numpy(), parts)
    return cb, matrix, linear


def inner_oof(X, y, test_X):
    frames = []
    for fold in range(N_SPLITS):
        seed = BASE_SEED + fold
        parts = X.skb.apply(InnerFold(fold), y=y, no_wrap=True)
        cb, matrix, linear = inner_features(parts, test_X)
        minimum = (
            parts["X"].skb.apply(TargetMinimum(), y=parts["y"], no_wrap=True)["minimum"]
        )
        shift = (minimum > 0).skb.if_else(0.0, abs(minimum) + 1.0)
        log_y = (parts["y"] + shift).skb.apply_func(np.log)
        cb_stop = cb["X"].skb.apply(GetXY(), y=log_y, no_wrap=True)
        stop = matrix["X"].skb.apply(GetXY(), y=log_y, no_wrap=True)
        cb_pred = fit_oof(
            CloneableCatBoost(
                iterations=1500,
                learning_rate=0.03,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=seed,
                eval_metric="RMSE",
                early_stopping_rounds=50,
                verbose=False,
            ),
            "catboost",
            cb,
            train=cb_stop,
            fold_seed=seed,
            cat_features=cb["X"].skb.select(
                s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
            ).columns.tolist(),
            eval_set=(cb_stop["X_val"], cb_stop["y_val"]),
            verbose=False,
        )
        xgb_pred = fit_oof(
            AllTreesXGB(
                n_estimators=1800,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.01,
                max_depth=3,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=seed,
                tree_method="hist",
                early_stopping_rounds=50,
            ),
            "xgboost",
            matrix,
            train=stop,
            fold_seed=seed,
            eval_set=[(stop["X_val"], stop["y_val"])],
            verbose=False,
        )
        lgb_pred = fit_oof(
            lgb.LGBMRegressor(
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
                random_state=seed,
                verbose=-1,
            ),
            "lightgbm",
            matrix,
            train=stop,
            eval_set=[(stop["X_val"], stop["y_val"])],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        log_linear = split_pair(
            linear["X"], linear["X_val"],
            {"y": log_y, "y_val": parts["y_val"]},
        )
        ridge = fit_oof(
            RidgeCV(alphas=np.logspace(-2, 4, 20)),
            "ridge",
            log_linear,
            row_index=parts["X_val"].index,
        )
        raw = [
            (frame[name].skb.apply_func(np.exp) - shift).to_frame(name)
            for frame, name in [
                (cb_pred, "catboost"), (xgb_pred, "xgboost"),
                (lgb_pred, "lightgbm"), (ridge, "ridge"),
            ]
        ]
        frames.append(raw[0].skb.concat(raw[1:], axis=1))
    return assemble_oof(frames, X)


class NNLSWeights(TransformerMixin, BaseEstimator):
    """Non-negative weights that sum to one, plus the training target range."""

    def fit(self, X, y):
        target = np.asarray(y, dtype=float).reshape(-1)
        coef, _ = nnls(np.asarray(X, dtype=float), target)
        total = float(coef.sum())
        self.weights_ = coef / total if total > 0 else np.full(coef.shape, 1.0 / len(coef))
        self.columns_ = list(X.columns)
        self.lo_ = float(np.min(target))
        self.hi_ = float(np.max(target))
        return self

    def transform(self, X):
        frame = pd.DataFrame(
            np.tile(self.weights_, (len(X), 1)),
            index=X.index,
            columns=self.columns_,
        )
        frame["lo"] = self.lo_
        frame["hi"] = self.hi_
        return frame


def inverse_log(prediction, shift, mode):
    if mode in ("fit", "fit_transform", "preview"):
        return None
    offset = float(np.asarray(shift, dtype=float).reshape(-1)[0])
    return np.exp(np.asarray(prediction, dtype=float).reshape(-1)) - offset


def blend_members(catboost, xgboost, lightgbm, ridge, weights, mode):
    if mode in ("fit", "fit_transform", "preview"):
        return np.zeros(len(weights), dtype=float)
    matrix = np.column_stack(
        [
            np.asarray(column, dtype=float).reshape(-1)
            for column in (catboost, xgboost, lightgbm, ridge)
        ]
    )
    value_columns = [col for col in weights.columns if col not in ("lo", "hi")]
    blended = matrix @ np.asarray(weights[value_columns], dtype=float)[0]
    return np.clip(
        blended, float(weights["lo"].iloc[0]), float(weights["hi"].iloc[0])
    )


def fold_seed_plan(X, n_rows):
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


with skrub.config_context(eager_data_ops=False):
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # Raw y is the scored target. The log and its inverse live inside the plan.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )
    test_X = test_data.drop(columns=["ID"])

    categorical = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = X.skb.select(categorical).columns
    cat_names = cat_columns.tolist()
    string_dtypes = X.dtypes.where(~X.columns.isin(cat_columns), "str").to_dict()
    X_cb = X.astype(string_dtypes)
    cat_frame = X_cb.skb.select(categorical).astype(str)
    shared_columns = test_X.columns.intersection(cat_frame.columns, sort=False)
    test_values = test_X[shared_columns].astype(str)
    encoded_cats = cat_frame.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    encoded = (
        X.drop(columns=cat_columns)
        .skb.concat([encoded_cats], axis=1)
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    binary = encoded.skb.select(s.filter(is_binary_column))
    has_binary = (binary.shape[1] > 0).skb.apply_func(int)
    binary_sum = (binary == 1).sum(axis=1).to_frame("row_binary_sum")
    with_sum = encoded.skb.concat([binary_sum.iloc[:, :has_binary]], axis=1)
    sparsity = (with_sum == 0).sum(axis=1) / with_sum.shape[1]
    X_num = with_sum.assign(row_sparsity=sparsity).skb.select(s.filter(is_varying))

    minimum = X.skb.apply(TargetMinimum(), y=y, no_wrap=True)["minimum"]
    shift = (minimum > 0).skb.if_else(0.0, minimum.skb.apply_func(np.abs) + 1.0)
    y_log = (y + shift).skb.apply_func(np.log)

    # Both boosters early-stopped on the scored fold. Patience stays 50 and
    # the round limit stays 1800; the eval rows come from the outer train.
    seed = fold_seed_plan(X, data.shape[0])
    cb_parts = X_cb.skb.apply(GetXY(), y=y_log, no_wrap=True)
    num_parts = X_num.skb.apply(GetXY(), y=y_log, no_wrap=True)
    cb_pred = cb_parts["X"].skb.apply(
        CloneableCatBoost(
            iterations=1500,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            early_stopping_rounds=50,
            verbose=False,
        ),
        y=cb_parts.get("y", y_log),
        fit_kwargs={
            "fold_seed": seed,
            "cat_features": cat_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "verbose": False,
        },
    )
    xgb_pred = num_parts["X"].skb.apply(
        AllTreesXGB(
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
            "fold_seed": seed,
            "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
            "verbose": False,
        },
    )
    lgb_pred = num_parts["X"].skb.apply(
        FoldSeedLGBM(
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
            "fold_seed": seed,
            "eval_set": [(num_parts["X_val"], num_parts["y_val"])],
            "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
        },
    )
    ridge_pred = X_num.fillna(0).skb.apply(StandardScaler(), no_wrap=True).skb.apply(
        RidgeCV(alphas=np.logspace(-2, 4, 20)), y=y_log
    )

    mode = skrub.eval_mode()
    cb_raw = cb_pred.skb.apply_func(inverse_log, shift, mode)
    xgb_raw = xgb_pred.skb.apply_func(inverse_log, shift, mode)
    lgb_raw = lgb_pred.skb.apply_func(inverse_log, shift, mode)
    ridge_raw = ridge_pred.skb.apply_func(inverse_log, shift, mode)

    oof = inner_oof(X, y, test_X)
    weights = oof.skb.apply(NNLSWeights(), y=y, no_wrap=True)
    pred = cb_raw.skb.apply_func(
        blend_members, xgb_raw, lgb_raw, ridge_raw, weights, mode
    )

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
