import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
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


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Learn sorted string-label codes from the fold and the test vocabulary."""

    def fit(self, X, y=None, *, test_values):
        self.encoder_ = None
        if X.shape[1] == 0:
            return self
        extra = test_values.reindex(columns=X.columns)
        combined = pd.concat([X, extra], ignore_index=True)
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        ).fit(combined.to_numpy(dtype=object, na_value=np.nan))
        seen_missing = X.isna().any() | test_values.isna().any().reindex(
            X.columns, fill_value=False
        )
        last_codes = pd.Series(self.encoder_.categories_, index=X.columns).str.len() - 1
        self.missing_codes_ = last_codes.where(seen_missing, -1)
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        if self.encoder_ is None:
            return X
        codes = self.encoder_.transform(X.to_numpy(dtype=object, na_value=np.nan))
        return (
            pd.DataFrame(codes, index=X.index, columns=X.columns)
            .fillna(self.missing_codes_)
            .astype(np.int64)
        )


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


def build_matrix(train_X, val_X, test_X):
    cat_names = [col for col in train_X.columns if is_improve3_categorical(train_X[col])]
    num_names = [col for col in train_X.columns if col not in cat_names]
    train_cats = train_X[cat_names].astype(str)
    val_cats = val_X[cat_names].astype(str)
    test_cats = test_X.reindex(columns=cat_names).astype(str)
    encoder = FoldLabelEncoder().fit(train_cats, test_values=test_cats)
    freq = FrequencyEncoder().fit(train_cats)
    numeric_tr = train_X[num_names].apply(pd.to_numeric, errors="coerce").fillna(0)
    numeric_va = val_X[num_names].apply(pd.to_numeric, errors="coerce").fillna(0)
    assembled_tr = _assemble(
        encoder.transform(train_cats), freq.transform(train_cats), numeric_tr
    )
    assembled_va = _assemble(
        encoder.transform(val_cats), freq.transform(val_cats), numeric_va
    )
    pruner = DropConstantDuplicates().fit(assembled_tr)
    pruned_tr = pruner.transform(assembled_tr)
    pruned_va = pruner.transform(assembled_va)
    blocks_tr = [pruned_tr]
    blocks_va = [pruned_va]
    for maker in _decomposition_makers():
        block = maker()
        blocks_tr.append(block.fit_transform(pruned_tr))
        blocks_va.append(block.transform(pruned_va))
    return pd.concat(blocks_tr, axis=1), pd.concat(blocks_va, axis=1)


class InnerFoldBundle(TransformerMixin, BaseEstimator):
    """Inner 5-fold matrices. LightGBM and ExtraTrees see the full inner train."""

    def fit(self, X, y=None, *, test_X):
        return self

    def fit_transform(self, X, y=None, *, test_X):
        target = np.asarray(y, dtype=float).reshape(-1)
        early_folds = []
        full_folds = []
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
        for fold_id, (tr, va) in enumerate(splitter.split(X)):
            matrix_tr, matrix_va = build_matrix(X.iloc[tr], X.iloc[va], test_X)
            y_tr = target[tr]
            fit_pos, es_pos = train_test_split(
                np.arange(len(tr)), test_size=0.2, random_state=42
            )
            early_folds.append(
                {
                    "X_fit": matrix_tr.iloc[fit_pos],
                    "y_fit": y_tr[fit_pos],
                    "X_es": matrix_tr.iloc[es_pos],
                    "y_es": y_tr[es_pos],
                    "X_va": matrix_va,
                    "pos": np.asarray(va),
                    "seed": BASE_SEED + fold_id,
                }
            )
            full_folds.append(
                {
                    "X_tr": matrix_tr,
                    "y_tr": y_tr,
                    "X_va": matrix_va,
                    "pos": np.asarray(va),
                    "seed": BASE_SEED + fold_id,
                }
            )
        return {"early_folds": early_folds, "full_folds": full_folds}

    def transform(self, X):
        return {"early_folds": [], "full_folds": []}


def _oof_frame(X, name, folds, predict_fold):
    oof = np.zeros(len(X), dtype=float)
    for fold in folds:
        oof[fold["pos"]] = np.asarray(predict_fold(fold), dtype=float).reshape(-1)
    return pd.DataFrame({name: oof}, index=X.index)


class XGBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = AllTreesXGB(
                n_estimators=1500,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.008,
                max_depth=3,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=int(fold["seed"]),
                tree_method="hist",
                early_stopping_rounds=50,
            )
            model.fit(
                fold["X_fit"],
                fold["y_fit"],
                fold_seed=int(fold["seed"]),
                eval_set=[(fold["X_es"], fold["y_es"])],
                verbose=False,
            )
            return model.predict(fold["X_va"])

        return _oof_frame(X, "XGB", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"XGB": np.zeros(len(X))}, index=X.index)


class LightGBMOOF(TransformerMixin, BaseEstimator):
    """Empty callbacks in the original: no early stopping, full inner train."""

    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = LGBMRegressor(
                n_estimators=1500,
                learning_rate=0.008,
                max_depth=3,
                num_leaves=7,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=int(fold["seed"]),
                verbose=-1,
            )
            model.fit(fold["X_tr"], fold["y_tr"])
            return model.predict(fold["X_va"])

        return _oof_frame(X, "LGB", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"LGB": np.zeros(len(X))}, index=X.index)


class CatBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = CloneableCatBoost(
                iterations=1500,
                learning_rate=0.01,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=int(fold["seed"]),
                eval_metric="RMSE",
                early_stopping_rounds=50,
                verbose=False,
            )
            model.fit(
                fold["X_fit"],
                fold["y_fit"],
                fold_seed=int(fold["seed"]),
                eval_set=(fold["X_es"], fold["y_es"]),
                verbose=False,
            )
            return model.predict(fold["X_va"])

        return _oof_frame(X, "CB", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"CB": np.zeros(len(X))}, index=X.index)


class ExtraTreesOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = ExtraTreesRegressor(
                n_estimators=300,
                max_depth=6,
                max_features=0.6,
                min_samples_leaf=3,
                random_state=int(fold["seed"]),
                n_jobs=-1,
            )
            model.fit(fold["X_tr"], fold["y_tr"])
            return model.predict(fold["X_va"])

        return _oof_frame(X, "ET", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"ET": np.zeros(len(X))}, index=X.index)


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

    # The original's precedence bug, evaluated as written. Integer X columns
    # remain numeric; each selected column contributes code then frequency.
    cat_sel = s.filter(is_improve3_categorical)
    cats = X.skb.select(cat_sel).astype(str)
    numeric = X.skb.drop(cat_sel).apply(pd.to_numeric, errors="coerce").fillna(0)
    shared_columns = test_X.columns.intersection(cats.columns, sort=False)
    test_values = test_X[shared_columns].astype(str)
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

    bundle = X.skb.apply(
        InnerFoldBundle(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"test_X": test_X},
    )
    oof_xgb = X.skb.apply(
        XGBoostOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["early_folds"]},
    )
    oof_lgb = X.skb.apply(
        LightGBMOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["full_folds"]},
    )
    oof_cb = X.skb.apply(
        CatBoostOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["early_folds"]},
    )
    oof_et = X.skb.apply(
        ExtraTreesOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["full_folds"]},
    )
    oof = oof_xgb.skb.concat([oof_lgb, oof_cb, oof_et], axis=1)[MEMBER_ORDER]
    weights = oof.skb.apply(SimplexWeights(), y=y, no_wrap=True)
    pred = xgb_pred.skb.apply_func(
        blend_members, lgb_pred, cb_pred, et_pred, weights, skrub.eval_mode()
    )

    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            "Final Validation Performance: "
            f"{search.results_['mean_test_score'].iloc[0]}"
        )
