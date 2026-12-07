import numpy as np
import pandas as pd
import skrub
from skrubify.scoring import PooledR2Scoring
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
NAMED_CATS = ["X0", "X1", "X2", "X3", "X4", "X5", "X6", "X8", "cat_features"]
MEMBER_ORDER = ["XGB", "LGB", "CB", "ET"]


def is_improve3_categorical(col):
    """Original predicate. ``and`` binds tighter than ``or``.

    On NumPy 2, ``dtype('int64') == int``, so integer columns whose names
    start with ``X`` stay numeric. The string columns are the categorical set.
    """
    return bool(
        col.dtype == "object"
        or str(col.name).startswith("X")
        and col.dtype not in [np.number, int, float]
        or (isinstance(col.name, str) and col.name in NAMED_CATS)
    )


def improve3_cat_columns(X):
    """Keep the source predicate order, then append its initial nonnumeric set."""
    nonnumeric = X.skb.select(
        s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    ).columns
    # The source evaluates its second predicate on X_cb, after this cast.
    string_dtypes = X.dtypes.where(~X.columns.isin(nonnumeric), "str").to_dict()
    initial = (
        X.astype(string_dtypes).skb.select(s.filter(is_improve3_categorical)).columns
    )
    return initial.append(nonnumeric.difference(initial, sort=False))


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source LabelEncoder branches; learn from fold plus test only."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # A Python list makes sklearn coerce missing values to the
                # string "nan". The source's test-present branch does this too.
                encoder.fit(list(X[col]) + list(test_values[col]))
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


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Normalized frequency of each training level. Unseen levels map to 0."""

    def fit(self, X, y=None):
        self.maps_ = {
            col: X[col].astype(str).value_counts(normalize=True) for col in X.columns
        }
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        return pd.DataFrame(
            {
                col: X[col].astype(str).map(self.maps_[col]).fillna(0.0).astype(float)
                for col in self.columns_
            },
            index=X.index,
        )


def _assemble(codes, freq, numeric):
    data = {}
    for col in codes.columns:
        data[f"{col}_le"] = codes[col].to_numpy()
        data[f"{col}_freq"] = freq[col].to_numpy()
    for col in numeric.columns:
        data[col] = numeric[col].to_numpy()
    index = codes.index if len(codes.columns) else numeric.index
    return pd.DataFrame(data, index=index)


class InterleaveEncodings(TransformerMixin, BaseEstimator):
    """Label code then frequency, one pair per categorical column, then numerics."""

    def fit(self, X, y=None, *, freq, numeric):
        return self

    def fit_transform(self, X, y=None, *, freq, numeric):
        return _assemble(X, freq, numeric)

    def transform(self, X, *, freq, numeric):
        return _assemble(X, freq, numeric)


class DropConstantDuplicates(TransformerMixin, BaseEstimator):
    """Drop columns with std <= 1e-7, then exact duplicate columns."""

    def fit(self, X, y=None):
        varying = [col for col in X.columns if float(X[col].std()) > 1e-7]
        self.columns_ = X[varying].T.drop_duplicates().T.columns.tolist()
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


class DecompositionBlock(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, max_components=10):
        self.estimator = estimator
        self.prefix = prefix
        self.max_components = max_components

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        n_components = min(self.max_components, X.shape[1])
        self.columns_ = [f"{self.prefix}_{i}" for i in range(n_components)]
        self.estimator_ = clone(self.estimator).set_params(n_components=n_components)
        values = self.estimator_.fit_transform(X)
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def transform(self, X):
        return pd.DataFrame(
            self.estimator_.transform(X), index=X.index, columns=self.columns_
        )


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


class FoldSeedEstimator(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, *, fold_seed=42, **kwargs):
        self.estimator_ = clone(self.estimator).set_params(random_state=int(fold_seed))
        self.estimator_.fit(X, y, **kwargs)
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(X), dtype=float).reshape(-1)


def _decomposition_makers():
    return (
        lambda: DecompositionBlock(PCA(random_state=42), "pca"),
        lambda: DecompositionBlock(
            FastICA(random_state=42, max_iter=500, tol=1e-3), "ica"
        ),
        lambda: DecompositionBlock(TruncatedSVD(random_state=42), "tsvd"),
    )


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
    cat_columns = improve3_cat_columns(train)
    cats_tr = train[cat_columns].astype(str)
    cats_va = val[cats_tr.columns].astype(str)
    numeric_tr = (
        train.drop(columns=cats_tr.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    numeric_va = (
        val.drop(columns=cats_tr.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    cats = split_pair(cats_tr, cats_va, parts)
    # The second source encoding indexes every selected test column directly.
    test_values = test_X[cats_tr.columns].astype(str)
    codes = cats.skb.apply(
        SplitTransformer(FoldLabelEncoder()), no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    freq = cats.skb.apply(SplitTransformer(FrequencyEncoder()), no_wrap=True)
    # Preserve the original label/frequency interleaving before numeric columns.
    # Explicit tuple nodes preserve NumPy's grouped argument on both engines.
    label_pairs = skrub.deferred(tuple)(
        [cats_tr.columns + "_le", cats_tr.columns + "_freq"]
    )
    interleaved = label_pairs.skb.apply_func(np.column_stack).ravel()
    column_blocks = skrub.deferred(tuple)([interleaved, numeric_tr.columns])
    order = column_blocks.skb.apply_func(np.concatenate).tolist()
    assembled_tr = codes["X"].add_suffix("_le").skb.concat(
        [freq["X"].add_suffix("_freq"), numeric_tr], axis=1
    ).reindex(columns=order)
    assembled_va = codes["X_val"].add_suffix("_le").skb.concat(
        [freq["X_val"].add_suffix("_freq"), numeric_va], axis=1
    ).reindex(columns=order)
    pruned = split_pair(assembled_tr, assembled_va, parts).skb.apply(
        SplitTransformer(DropConstantDuplicates()), no_wrap=True
    )
    blocks = [pruned.skb.apply(SplitTransformer(maker()), no_wrap=True)
              for maker in _decomposition_makers()]
    matrix_tr = pruned["X"].skb.concat([block["X"] for block in blocks], axis=1)
    matrix_va = pruned["X_val"].skb.concat([block["X_val"] for block in blocks], axis=1)
    return split_pair(matrix_tr, matrix_va, parts)


def inner_oof(X, y, test_X):
    frames = []
    for fold in range(N_SPLITS):
        seed = BASE_SEED + fold
        parts = X.skb.apply(InnerFold(fold), y=y, no_wrap=True)
        matrix = inner_features(parts, test_X)
        stop = matrix["X"].skb.apply(GetXY(), y=parts["y"], no_wrap=True)
        xgb = fit_oof(
            AllTreesXGB(
                n_estimators=1500,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.008,
                max_depth=3,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=seed,
                tree_method="hist",
                early_stopping_rounds=50,
            ),
            "XGB",
            matrix,
            train=stop,
            fold_seed=seed,
            eval_set=[(stop["X_val"], stop["y_val"])],
            verbose=False,
        )
        lgb = fit_oof(
            LGBMRegressor(
                n_estimators=1500,
                learning_rate=0.008,
                max_depth=3,
                num_leaves=7,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=seed,
                verbose=-1,
            ),
            "LGB",
            matrix,
        )
        cb = fit_oof(
            CloneableCatBoost(
                iterations=1500,
                learning_rate=0.01,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=seed,
                eval_metric="RMSE",
                early_stopping_rounds=50,
                verbose=False,
            ),
            "CB",
            matrix,
            train=stop,
            fold_seed=seed,
            eval_set=(stop["X_val"], stop["y_val"]),
            verbose=False,
        )
        et = fit_oof(
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=6,
                max_features=0.6,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=-1,
            ),
            "ET",
            matrix,
        )
        frames.append(xgb.skb.concat([lgb, cb, et], axis=1))
    return assemble_oof(frames, X)


class SimplexWeights(TransformerMixin, BaseEstimator):
    """SLSQP weights and percentile clip, both from the outer training rows."""

    def fit(self, X, y):
        target = np.asarray(y, dtype=float).reshape(-1)
        matrix = np.asarray(X, dtype=float)
        width = matrix.shape[1]

        def loss(weights):
            weights = np.maximum(0, np.asarray(weights, dtype=float))
            if weights.sum() > 0:
                weights = weights / weights.sum()
            return -r2_score(target, matrix @ weights)

        result = minimize(
            loss,
            np.ones(width) / width,
            method="SLSQP",
            bounds=[(0, 1)] * width,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        weights = np.asarray(result.x, dtype=float)
        if weights.sum() > 0:
            weights = weights / weights.sum()
        self.weights_ = weights
        self.columns_ = list(X.columns)
        self.lo_ = float(np.percentile(target, 0.05))
        self.hi_ = float(np.percentile(target, 99.95))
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


def blend_members(xgboost, lightgbm, catboost, extratrees, weights, mode):
    if mode in ("fit", "fit_transform", "preview"):
        return np.zeros(len(weights), dtype=float)
    matrix = np.column_stack(
        [
            np.asarray(column, dtype=float).reshape(-1)
            for column in (xgboost, lightgbm, catboost, extratrees)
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

    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )
    test_X = test_data.drop(columns=["ID"])

    # Keep the precedence-sensitive predicate and its appended initial
    # nonnumeric categories, in the exact source order.
    cat_columns = improve3_cat_columns(X)
    cats = X[cat_columns].astype(str)
    numeric = X.drop(columns=cat_columns).apply(pd.to_numeric, errors="coerce").fillna(0)
    # The second source encoding requires these test columns to exist.
    test_values = test_X[cat_columns].astype(str)
    codes = cats.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    freq = cats.skb.apply(FrequencyEncoder(), no_wrap=True)
    assembled = codes.skb.apply(
        InterleaveEncodings(),
        no_wrap=True,
        fit_transform_kwargs={"freq": freq, "numeric": numeric},
        transform_kwargs={"freq": freq, "numeric": numeric},
    )
    proc = assembled.skb.apply(DropConstantDuplicates(), no_wrap=True)
    pca = proc.skb.apply(DecompositionBlock(PCA(random_state=42), "pca"), no_wrap=True)
    ica = proc.skb.apply(
        DecompositionBlock(FastICA(random_state=42, max_iter=500, tol=1e-3), "ica"),
        no_wrap=True,
    )
    tsvd = proc.skb.apply(
        DecompositionBlock(TruncatedSVD(random_state=42), "tsvd"), no_wrap=True
    )
    X_all = proc.skb.concat([pca, ica, tsvd], axis=1)

    # XGBoost and CatBoost early-stopped on the scored fold. LightGBM passed
    # an empty callback list, so it trains on every outer training row.
    seed = fold_seed_plan(X, data.shape[0])
    parts = X_all.skb.apply(GetXY(), y=y, no_wrap=True)
    fit_y = parts.get("y", y)
    xgb_pred = parts["X"].skb.apply(
        AllTreesXGB(
            n_estimators=1500,
            objective="reg:squarederror",
            eval_metric="rmse",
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
        y=fit_y,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": [(parts["X_val"], parts["y_val"])],
            "verbose": False,
        },
    )
    lgb_pred = X_all.skb.apply(
        FoldSeedEstimator(
            LGBMRegressor(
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
            )
        ),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    cb_pred = parts["X"].skb.apply(
        CloneableCatBoost(
            iterations=1500,
            learning_rate=0.01,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            early_stopping_rounds=50,
            verbose=False,
        ),
        y=fit_y,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": (parts["X_val"], parts["y_val"]),
            "verbose": False,
        },
    )
    et_pred = X_all.skb.apply(
        FoldSeedEstimator(
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=6,
                max_features=0.6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            )
        ),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )

    oof = inner_oof(X, y, test_X)
    weights = oof.skb.apply(SimplexWeights(), y=y, no_wrap=True)
    pred = xgb_pred.skb.apply_func(
        blend_members, lgb_pred, cb_pred, et_pred, weights, skrub.eval_mode()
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
