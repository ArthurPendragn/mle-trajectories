import numpy as np
import pandas as pd
import skrub
from skrubify.scoring import PooledR2Scoring
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.decomposition import PCA, FastICA, TruncatedSVD
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MEMBER_ORDER = ("CB", "XGB", "Lasso", "Ridge", "ENet")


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

    def _create_dmatrix(self, ref=None, **kwargs):
        # The source trained and evaluated with ordinary native DMatrix objects.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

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
    numeric_tr = (
        train.drop(columns=cat_columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    numeric_va = (
        val.drop(columns=cat_columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    binary_tr = numeric_tr.skb.select(s.cardinality_below(3))
    binary = split_pair(binary_tr, numeric_va[binary_tr.columns], parts)
    blocks = [binary.skb.apply(SplitTransformer(maker()), no_wrap=True)
              for maker in _decomposition_makers()]
    te = codes.skb.apply(SplitTransformer(SmoothedTargetEncoding(10.0)), no_wrap=True)
    tree_tr = (
        numeric_tr
        .skb.concat([block["X"] for block in blocks] + [te["X"]], axis=1)
    )
    tree_va = (
        numeric_va
        .skb.concat([block["X_val"] for block in blocks] + [te["X_val"]], axis=1)
    )
    tree = split_pair(tree_tr, tree_va, parts)
    scaled = split_pair(tree_tr.fillna(0), tree_va.fillna(0), parts).skb.apply(
        SplitTransformer(StandardScaler()), no_wrap=True
    )
    linear = split_pair(scaled["X"].to_numpy(), scaled["X_val"].to_numpy(), parts)
    return cb, tree, linear


def inner_oof(X, y, test_X):
    frames = []
    for fold in range(N_SPLITS):
        seed = BASE_SEED + fold
        parts = X.skb.apply(InnerFold(fold), y=y, no_wrap=True)
        cb, tree, linear = inner_features(parts, test_X)
        cb_stop = cb["X"].skb.apply(GetXY(), y=parts["y"], no_wrap=True)
        tree_stop = tree["X"].skb.apply(GetXY(), y=parts["y"], no_wrap=True)
        cb_pred = fit_oof(
            CloneableCatBoost(
                iterations=1500,
                learning_rate=0.015,
                depth=3,
                l2_leaf_reg=6.0,
                subsample=0.8,
                random_seed=seed,
                eval_metric="RMSE",
                early_stopping_rounds=50,
                verbose=False,
            ),
            "CB",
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
                n_estimators=1500,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.01,
                max_depth=2,
                subsample=0.75,
                colsample_bytree=0.7,
                reg_alpha=3.0,
                reg_lambda=8.0,
                random_state=seed,
                tree_method="hist",
                early_stopping_rounds=50,
            ),
            "XGB",
            tree,
            train=tree_stop,
            fold_seed=seed,
            eval_set=[(tree_stop["X"], tree_stop["y"]), (tree_stop["X_val"], tree_stop["y_val"])],
            verbose=False,
        )
        row_index = parts["X_val"].index
        lasso = fit_oof(
            Lasso(alpha=0.05, max_iter=2000, random_state=seed),
            "Lasso",
            linear,
            row_index=row_index,
        )
        ridge = fit_oof(
            Ridge(alpha=10.0, random_state=seed),
            "Ridge",
            linear,
            row_index=row_index,
        )
        enet = fit_oof(
            ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=seed),
            "ENet",
            linear,
            row_index=row_index,
        )
        frames.append(cb_pred.skb.concat([xgb_pred, lasso, ridge, enet], axis=1))
    return assemble_oof(frames, X)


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
    oof = inner_oof(X, y, test_X)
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
