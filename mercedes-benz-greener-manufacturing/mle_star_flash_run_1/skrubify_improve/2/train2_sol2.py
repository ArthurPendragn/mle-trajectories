# Faithfulness corrections: preserve source missing-value semantics and
# external test references; keep permitted preprocessing/early-stopping leak fixes.
import numpy as np
import pandas as pd
import skrub
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Reproduce the source's Series or list-union LabelEncoder call per column."""

    def __init__(self, unknown_value=-1):
        self.unknown_value = unknown_value

    def fit(self, X, y=None, *, reference=None):
        self.vocabularies_ = {}
        for col in X.columns:
            if reference is not None and col in reference.columns:
                # Match the source call literally. LabelEncoder coerces this
                # mixed string/NaN list to Unicode; do not replace it by concat.
                values = list(set(X[col]).union(set(reference[col])))
            else:
                # The source's no-reference fit_transform receives a Series;
                # under pandas 3 an observed missing label stays distinct/last.
                values = X[col]
            self.vocabularies_[col] = LabelEncoder().fit(values).classes_
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        output = {}
        for col in X.columns:
            classes = self.vocabularies_[col]
            # LabelEncoder.transform casts to its fitted classes dtype too.
            values = np.asarray(X[col], dtype=classes.dtype)
            codes = pd.Index(classes).get_indexer(values)
            if self.unknown_value != -1:
                codes = np.where(codes == -1, self.unknown_value, codes)
            output[col] = codes
        return pd.DataFrame(output, index=X.index)



class OptionalColumns(TransformerMixin, BaseEstimator):
    """Fit one preprocessing estimator, or pass through an empty column block."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None):
        self.estimator_ = clone(self.estimator).fit(X) if X.shape[1] else None
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = clone(self.estimator) if X.shape[1] else None
        return X if self.estimator_ is None else self.estimator_.fit_transform(X)

    def transform(self, X):
        return X if self.estimator_ is None else self.estimator_.transform(X)


class NamedProjection(TransformerMixin, BaseEstimator):
    """Preserve the projection's fit_transform and transform paths."""

    def fit(self, X, y=None):
        self.estimator_ = self._make_estimator(X).fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self.estimator_ = self._make_estimator(X)
        return self._as_frame(self.estimator_.fit_transform(X.to_numpy()), X.index)

    def transform(self, X):
        return self._as_frame(self.estimator_.transform(X.to_numpy()), X.index)

    def _as_frame(self, values, index):
        columns = self._prefix() + pd.RangeIndex(values.shape[1]).astype(str)
        return pd.DataFrame(values, index=index, columns=columns)


class SVDFeatures(NamedProjection):
    def _make_estimator(self, X):
        width = X.shape[1]
        n_components = min(6, max(2, width - 1)) if width > 1 else 1
        return TruncatedSVD(n_components=n_components, random_state=42)

    def _prefix(self):
        return "latent_svd_"


class NMFFeatures(NamedProjection):
    def _make_estimator(self, X):
        width = X.shape[1]
        n_components = min(4, max(2, width - 1)) if width > 1 else 1
        return NMF(
            n_components=n_components,
            init="nndsvda",
            max_iter=400,
            random_state=42,
        )

    def _prefix(self):
        return "latent_nmf_"


class ClusterDistances(NamedProjection):
    def __init__(self, k):
        self.k = k

    def _make_estimator(self, X):
        actual_k = min(self.k, len(X))
        return MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + actual_k,
            n_init="auto",
        )

    def _prefix(self):
        return f"dist_kmeans_k{self.estimator_.n_clusters}_c"


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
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
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class DMatrixXGBRegressor(xgb.XGBRegressor):
    def _create_dmatrix(self, ref, **kwargs):
        # The original trained with DMatrix, not the sklearn API's
        # default QuantileDMatrix for hist.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all retained rounds, including those after
        # best_iteration. XGBRegressor.predict would stop at best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def blend_predictions(cb_pred, xgb_pred, mode):
    if mode == "fit":
        return None
    return 0.5 * cb_pred + 0.5 * xgb_pred


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Drop the existence check and test prediction/
    #    submission path. Keep test.csv only as an external encoding reference.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data. Both original train_test_split calls selected the same
    #    rows; declare that single hold-out on the raw design matrix.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Fit imputation, encoders, scaling, and geometry
    #    within the fold instead of learning them from the full table.
    concat = skrub.deferred(pd.concat)
    make_frame = skrub.deferred(pd.DataFrame)

    numeric = X.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
    categorical = X.drop(columns=numeric.columns)
    category_strings = categorical.astype(str)

    numeric_clean = numeric.skb.apply(
        OptionalColumns(
            SimpleImputer(strategy="median", keep_empty_features=True).set_output(
                transform="pandas"
            )
        ),
        no_wrap=True,
        unsupervised=True,
    ).fillna(0)
    numeric_scaled = numeric_clean.skb.apply(
        OptionalColumns(
            MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas")
        ),
        no_wrap=True,
        unsupervised=True,
    )
    category_ohe = category_strings.skb.apply(
        OptionalColumns(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
                transform="pandas"
            )
        ),
        no_wrap=True,
        unsupervised=True,
    )
    Z = concat([numeric_scaled, category_ohe], axis=1)
    zero_block = make_frame(0.0, index=X.index, columns=["__zero__"])
    Z = (Z.shape[1] > 0).skb.if_else(Z, zero_block)

    # Component counts and cluster caps depend on the fold's encoded width
    # and row count, so each projection applies the original formula at fit.
    svd = Z.skb.apply(SVDFeatures(), no_wrap=True, unsupervised=True)
    nmf = Z.clip(lower=0).skb.apply(NMFFeatures(), no_wrap=True, unsupervised=True)

    dist4 = Z.skb.apply(ClusterDistances(4), no_wrap=True, unsupervised=True)
    dist8 = Z.skb.apply(ClusterDistances(8), no_wrap=True, unsupervised=True)
    dist16 = Z.skb.apply(ClusterDistances(16), no_wrap=True, unsupervised=True)
    min4 = dist4.min(axis=1).to_frame(
        name=dist4.columns[0].removesuffix("_c0") + "_min"
    )
    min8 = dist8.min(axis=1).to_frame(
        name=dist8.columns[0].removesuffix("_c0") + "_min"
    )
    min16 = dist16.min(axis=1).to_frame(
        name=dist16.columns[0].removesuffix("_c0") + "_min"
    )
    geometry = concat([svd, nmf, dist4, min4, dist8, min8, dist16, min16], axis=1)
    # If two cluster counts are capped at the same value, their names and
    # values coincide. The original feature dictionary kept one copy.
    # A source dict keeps first insertion order and the last value for
    # repeated capped-cluster names. All three KMeans fits remain in the graph.
    geometry_order = geometry.columns.drop_duplicates(keep="first")
    geometry = geometry.loc[:, ~geometry.columns.duplicated(keep="last")]
    geometry = geometry.reindex(columns=geometry_order)

    cb_base = concat([numeric, category_strings], axis=1).reindex(columns=X.columns)
    X_cb = concat([cb_base, geometry], axis=1)

    # Match the source sorted LabelEncoder calls; use -1 for unseen values rather than
    # leaking held-out categories; retain the legitimate external test vocabulary.
    reference_columns = category_strings.columns.intersection(test_data.columns, sort=False)
    test_categories = test_data[reference_columns].astype(str)
    category_codes = category_strings.skb.apply(
        FoldLabelEncoder(), no_wrap=True,
        fit_transform_kwargs={"reference": test_categories},
    )
    xgb_base = concat([numeric, category_codes], axis=1).reindex(columns=X.columns)
    X_xgb = concat([xgb_base, geometry], axis=1).apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0)

    # The original early-stopped on the scored hold-out. Keep the same round
    # limits and patience, but draw a shared 20% eval split from training rows
    # only. The outer hold-out is used exclusively for scoring.
    cb_split = X_cb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_split = X_xgb.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_fit_cb, y_fit_cb = cb_split["X"], cb_split.get("y", y)
    X_fit_xgb, y_fit_xgb = xgb_split["X"], xgb_split.get("y", y)

    cb_pred = X_fit_cb.skb.apply(
        CloneableCatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_fit_cb,
        fit_kwargs={
            "cat_features": category_strings.columns.tolist(),
            "eval_set": (cb_split["X_val"], cb_split["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_fit_xgb.skb.apply(
        DMatrixXGBRegressor(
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
        y=y_fit_xgb,
        fit_kwargs={
            "eval_set": [
                (X_fit_xgb, y_fit_xgb),
                (xgb_split["X_val"], xgb_split["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(
        blend_predictions, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the original 50/50 ensemble on the single hold-out using R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
