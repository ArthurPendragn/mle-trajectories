import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MEMBER_ORDER = ("CB", "XGB", "Lasso", "Ridge", "ENet")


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

        # A genuine missing value sorts last, as in LabelEncoder. NaNs added
        # only to align absent test columns must not become learned labels.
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


class GetXY(TransformerMixin, BaseEstimator):
    """Carve an early-stopping eval set out of the current training rows."""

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


class BinaryComponents(TransformerMixin, BaseEstimator):
    """One decomposition of the binary block, width min(10, n_binary)."""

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
    """Per-category smoothed mean. The prior is this fit's own y, not all y."""

    def __init__(self, smooth_weight=10.0):
        self.smooth_weight = smooth_weight

    @staticmethod
    def _long(X):
        return X.reset_index(drop=True).melt(
            var_name="feature", value_name="code", ignore_index=False
        )

    def fit(self, X, y):
        target = np.asarray(y, dtype=float).reshape(-1)
        self.mean_ = float(np.mean(target))
        self.encodings_ = None
        if X.shape[1]:
            long = self._long(X)
            stats = long.assign(target=target[long.index.to_numpy()]).groupby(
                ["feature", "code"]
            )["target"].agg(["count", "mean"])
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


class CloneableCatBoost(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(self, X, y=None, *, fold_seed=42, **kwargs):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(X, y, **kwargs)


class AllTreesXGB(xgb.XGBRegressor):
    """xgb.train's Booster.predict keeps every round, including those after best."""

    def fit(self, X, y, *, fold_seed=42, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)

    def predict(self, X, **kwargs):
        matrix = xgb.DMatrix(X, nthread=self.n_jobs)
        return self.get_booster().predict(matrix)


class FoldSeedEstimator(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, *, fold_seed=42):
        self.estimator_ = clone(self.estimator).set_params(random_state=int(fold_seed))
        self.estimator_.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(X), dtype=float).reshape(-1)


def _decomposition_makers():
    return (
        lambda: BinaryComponents(PCA(random_state=42), "pca"),
        lambda: BinaryComponents(FastICA(random_state=42, max_iter=1000), "ica"),
        lambda: BinaryComponents(TruncatedSVD(random_state=42), "tsvd"),
        lambda: BinaryComponents(GaussianRandomProjection(random_state=42), "grp"),
        lambda: BinaryComponents(
            SparseRandomProjection(random_state=42, dense_output=True), "srp"
        ),
    )


def _early_split(n_rows):
    positions = np.arange(n_rows)
    return train_test_split(positions, test_size=0.2, random_state=42)


class InnerFoldBundle(TransformerMixin, BaseEstimator):
    """Inner 5-fold feature matrices on the outer training rows only.

    Decompositions, the smoothed mean, and the label vocabulary are refit on
    each inner training block. The scored outer rows are not in ``X``.
    """

    def fit(self, X, y=None, *, test_X):
        return self

    def fit_transform(self, X, y=None, *, test_X):
        target = np.asarray(y, dtype=float).reshape(-1)
        cat_names = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        strings = X.astype({c: str for c in cat_names}) if cat_names else X
        test_cats = test_X.reindex(columns=cat_names).astype(str)
        cb_folds, xgb_folds, linear_folds = [], [], []
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
        for fold_id, (tr, va) in enumerate(splitter.split(X)):
            seed = BASE_SEED + fold_id
            y_tr = target[tr]
            cb_tr = strings.iloc[tr]
            cb_va = strings.iloc[va]
            encoder = FoldLabelEncoder().fit(cb_tr[cat_names], test_values=test_cats)
            codes_tr = encoder.transform(cb_tr[cat_names])
            codes_va = encoder.transform(cb_va[cat_names])
            num_tr = (
                X.iloc[tr]
                .drop(columns=cat_names)
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0)
            )
            num_va = (
                X.iloc[va]
                .drop(columns=cat_names)
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0)
            )
            binary_cols = [c for c in num_tr.columns if num_tr[c].nunique() <= 2]
            blocks_tr = [num_tr]
            blocks_va = [num_va]
            for maker in _decomposition_makers():
                block = maker()
                blocks_tr.append(block.fit_transform(num_tr[binary_cols]))
                blocks_va.append(block.transform(num_va[binary_cols]))
            encoder_te = SmoothedTargetEncoding(smooth_weight=10.0)
            blocks_tr.append(encoder_te.fit_transform(codes_tr, y_tr))
            blocks_va.append(encoder_te.transform(codes_va))
            tree_tr = pd.concat(blocks_tr, axis=1)
            tree_va = pd.concat(blocks_va, axis=1)
            scaler = StandardScaler()
            dense_tr = scaler.fit_transform(tree_tr.fillna(0))
            dense_va = scaler.transform(tree_va.fillna(0))
            fit_pos, es_pos = _early_split(len(tr))
            cb_folds.append(
                {
                    "X_fit": cb_tr.iloc[fit_pos],
                    "y_fit": y_tr[fit_pos],
                    "X_es": cb_tr.iloc[es_pos],
                    "y_es": y_tr[es_pos],
                    "X_va": cb_va,
                    "pos": np.asarray(va),
                    "seed": seed,
                    "cat_features": list(cat_names),
                }
            )
            xgb_folds.append(
                {
                    "X_fit": tree_tr.iloc[fit_pos],
                    "y_fit": y_tr[fit_pos],
                    "X_es": tree_tr.iloc[es_pos],
                    "y_es": y_tr[es_pos],
                    "X_va": tree_va,
                    "pos": np.asarray(va),
                    "seed": seed,
                }
            )
            linear_folds.append(
                {
                    "X_tr": dense_tr,
                    "y_tr": y_tr,
                    "X_va": dense_va,
                    "pos": np.asarray(va),
                    "seed": seed,
                }
            )
        return {
            "cb_folds": cb_folds,
            "xgb_folds": xgb_folds,
            "linear_folds": linear_folds,
        }

    def transform(self, X):
        return {"cb_folds": [], "xgb_folds": [], "linear_folds": []}


def _oof_frame(X, name, folds, predict_fold):
    oof = np.zeros(len(X), dtype=float)
    for fold in folds:
        oof[fold["pos"]] = np.asarray(predict_fold(fold), dtype=float).reshape(-1)
    return pd.DataFrame({name: oof}, index=X.index)


class CatBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = CloneableCatBoost(
                iterations=1500,
                learning_rate=0.015,
                depth=3,
                l2_leaf_reg=6.0,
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
                cat_features=fold["cat_features"],
                eval_set=(fold["X_es"], fold["y_es"]),
                verbose=False,
            )
            return model.predict(fold["X_va"])

        return _oof_frame(X, "CB", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"CB": np.zeros(len(X))}, index=X.index)


class XGBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = AllTreesXGB(
                n_estimators=1500,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.01,
                max_depth=2,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=int(fold["seed"]),
                tree_method="hist",
                early_stopping_rounds=50,
            )
            model.fit(
                fold["X_fit"],
                fold["y_fit"],
                fold_seed=int(fold["seed"]),
                eval_set=[
                    (fold["X_fit"], fold["y_fit"]),
                    (fold["X_es"], fold["y_es"]),
                ],
                verbose=False,
            )
            return model.predict(fold["X_va"])

        return _oof_frame(X, "XGB", folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({"XGB": np.zeros(len(X))}, index=X.index)


class LinearOOF(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, name):
        self.estimator = estimator
        self.name = name

    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_fold(fold):
            model = clone(self.estimator).set_params(random_state=int(fold["seed"]))
            model.fit(fold["X_tr"], fold["y_tr"])
            return model.predict(fold["X_va"])

        return _oof_frame(X, self.name, folds, predict_fold)

    def transform(self, X):
        return pd.DataFrame({self.name: np.zeros(len(X))}, index=X.index)


class SimplexWeights(TransformerMixin, BaseEstimator):
    """One SLSQP weight vector, fit on inner OOF rows only."""

    def __init__(self, renormalize=False):
        self.renormalize = renormalize

    def fit(self, X, y):
        target = np.asarray(y, dtype=float).reshape(-1)
        matrix = np.asarray(X, dtype=float)
        width = matrix.shape[1]

        def loss(weights):
            weights = np.asarray(weights, dtype=float)
            if self.renormalize:
                weights = np.maximum(0, weights)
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
        if self.renormalize and weights.sum() > 0:
            weights = weights / weights.sum()
        self.weights_ = weights
        self.columns_ = list(getattr(X, "columns", range(width)))
        return self

    def transform(self, X):
        return pd.DataFrame(
            np.tile(self.weights_, (len(X), 1)),
            index=X.index,
            columns=self.columns_,
        )


def blend_members(catboost, xgboost, lasso, ridge, enet, weights, mode):
    if mode in ("fit", "fit_transform", "preview"):
        return np.zeros(len(weights), dtype=float)
    matrix = np.column_stack(
        [
            np.asarray(column, dtype=float).reshape(-1)
            for column in (catboost, xgboost, lasso, ridge, enet)
        ]
    )
    vector = np.asarray(weights, dtype=float)
    if vector.ndim == 2:
        vector = vector[0]
    return matrix @ vector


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


with skrub.config_context(eager_data_ops=False):
    # 1. Record the training read. test.csv only supplies category levels the
    #    original LabelEncoder saw. Test predictions and the submission are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target. The original KFold is the splitter.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED),
        split_kwargs={},
    )
    test_X = test_data.drop(columns=["ID"])

    # 3. Outer features. Decompositions and the smoothing prior refit per fold.
    #    Label codes use this fold's training rows plus the test vocabulary.
    #    A level that appears only in the scored rows becomes -1.
    categorical = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cat_columns = X.skb.select(categorical).columns
    cat_names = cat_columns.tolist()
    string_dtypes = X.dtypes.where(~X.columns.isin(cat_columns), "str").to_dict()
    X_cb = X.astype(string_dtypes)
    cat_frame = X_cb.skb.select(categorical).astype(str)
    shared_columns = test_X.columns.intersection(cat_frame.columns, sort=False)
    test_values = test_X[shared_columns].astype(str)
    encoded = cat_frame.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    numeric = (
        X.skb.select(~categorical).apply(pd.to_numeric, errors="coerce").fillna(0)
    )
    binary = numeric.skb.select(s.cardinality_below(3))
    pca = binary.skb.apply(BinaryComponents(PCA(random_state=42), "pca"), no_wrap=True)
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
    te = encoded.skb.apply(
        SmoothedTargetEncoding(smooth_weight=10.0), y=y, no_wrap=True
    )
    tree = numeric.skb.concat([pca, ica, tsvd, grp, srp, te], axis=1)
    linear = tree.fillna(0).skb.apply(StandardScaler(), no_wrap=True)

    # The original early-stopped on the scored fold. Keep the patience and the
    # round limit, and carve the eval set from the outer training rows.
    seed = fold_seed_plan(X, data.shape[0])
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    cb_pred = cb_parts["X"].skb.apply(
        CloneableCatBoost(
            iterations=1500,
            learning_rate=0.015,
            depth=3,
            l2_leaf_reg=6.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            early_stopping_rounds=50,
            verbose=False,
        ),
        y=cb_parts.get("y", y),
        fit_kwargs={
            "fold_seed": seed,
            "cat_features": cat_names,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "verbose": False,
        },
    )
    xgb_parts = tree.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_fit_y = xgb_parts.get("y", y)
    xgb_pred = xgb_parts["X"].skb.apply(
        AllTreesXGB(
            n_estimators=1500,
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
            early_stopping_rounds=50,
        ),
        y=xgb_fit_y,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": [
                (xgb_parts["X"], xgb_fit_y),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    lasso_pred = linear.skb.apply(
        FoldSeedEstimator(Lasso(alpha=0.05, max_iter=2000, random_state=42)),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    ridge_pred = linear.skb.apply(
        FoldSeedEstimator(Ridge(alpha=10.0, random_state=42)),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )
    enet_pred = linear.skb.apply(
        FoldSeedEstimator(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=42)
        ),
        y=y,
        fit_kwargs={"fold_seed": seed},
    )

    # 4. Learn one weight vector from an inner 5-fold on the outer training
    #    rows, then apply it to the outer models' predictions. The inner
    #    predictions are not the score.
    bundle = X.skb.apply(
        InnerFoldBundle(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"test_X": test_X},
    )
    oof_cb = X.skb.apply(
        CatBoostOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["cb_folds"]},
    )
    oof_xgb = X.skb.apply(
        XGBoostOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["xgb_folds"]},
    )
    oof_lasso = X.skb.apply(
        LinearOOF(Lasso(alpha=0.05, max_iter=2000, random_state=42), "Lasso"),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["linear_folds"]},
    )
    oof_ridge = X.skb.apply(
        LinearOOF(Ridge(alpha=10.0, random_state=42), "Ridge"),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["linear_folds"]},
    )
    oof_enet = X.skb.apply(
        LinearOOF(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=42),
            "ENet",
        ),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["linear_folds"]},
    )
    oof = oof_cb.skb.concat(
        [oof_xgb, oof_lasso, oof_ridge, oof_enet], axis=1
    )[list(MEMBER_ORDER)]
    weights = oof.skb.apply(SimplexWeights(renormalize=False), y=y, no_wrap=True)
    pred = cb_pred.skb.apply_func(
        blend_members,
        xgb_pred,
        lasso_pred,
        ridge_pred,
        enet_pred,
        weights,
        skrub.eval_mode(),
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
