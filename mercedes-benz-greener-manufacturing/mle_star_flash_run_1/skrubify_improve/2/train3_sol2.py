import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.utils.validation import column_or_1d


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Keep the source's two label-fitting branches, excluding scored rows."""

    def fit(self, X, y=None, *, test_values):
        self.encoders_ = {}
        for col in X.columns:
            encoder = LabelEncoder()
            if col in test_values.columns:
                # Preserve the source's Python-list coercion of the union,
                # including its missing-label behavior, in this branch only.
                values = list(set(X[col]).union(set(test_values[col])))
                encoder.fit(values)
            else:
                encoder.fit(X[col])
            self.encoders_[col] = encoder
        return self

    def fit_transform(self, X, y=None, *, test_values):
        return self.fit(X, y, test_values=test_values).transform(X)

    def transform(self, X):
        result = {}
        for col, encoder in self.encoders_.items():
            # Keep source missing-label coercion, using unbounded strings so
            # an unknown long label cannot truncate to a known class prefix.
            dtype = str if encoder.classes_.dtype.kind in "US" else object
            values = column_or_1d(X[col], dtype=dtype)
            result[col] = pd.Index(encoder.classes_).get_indexer(values)
        return pd.DataFrame(result, index=X.index, columns=X.columns, dtype=np.int64)


class AdaptiveSVD(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y=None):
        width = X.shape[1]
        n_components = min(6, max(2, width - 1)) if width > 1 else 1
        self.svd_ = TruncatedSVD(n_components=n_components, random_state=42)
        self.columns_ = [f"latent_svd_{i}" for i in range(n_components)]
        values = self.svd_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        values = self.svd_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class AdaptiveNMF(TransformerMixin, BaseEstimator):
    def fit_transform(self, X, y=None):
        width = X.shape[1]
        n_components = min(4, max(2, width - 1)) if width > 1 else 1
        self.nmf_ = NMF(
            n_components=n_components, init="nndsvda", max_iter=400, random_state=42
        )
        self.columns_ = [f"latent_nmf_{i}" for i in range(n_components)]
        values = self.nmf_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        values = self.nmf_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


class ClusterDistances(TransformerMixin, BaseEstimator):
    def __init__(self, k):
        self.k = k

    def fit_transform(self, X, y=None):
        actual_k = min(self.k, len(X))
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=actual_k,
            batch_size=1024,
            max_iter=100,
            random_state=42 + actual_k,
            n_init="auto",
        )
        self.columns_ = [
            f"dist_kmeans_k{actual_k}_c{i}" for i in range(actual_k)
        ]
        values = self.kmeans_.fit_transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        values = self.kmeans_.transform(X.to_numpy())
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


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


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class DMatrixXGBRegressor(xgb.XGBRegressor):
    """Keep ordinary DMatrix training and all retained booster rounds."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X, **kwargs):
        # Booster.predict used all retained trees, not just the best iteration.
        kwargs["iteration_range"] = (0, self.get_booster().num_boosted_rounds())
        return super().predict(X, **kwargs)


def all_columns(frame):
    return frame.columns.tolist()


def one_hot_name(feature, category):
    return f"{len(feature)}:{feature}{category}"


def transform_block(block, name, transformer):
    # An empty column selection skips the estimator, as in the original.
    operation = ColumnTransformer(
        [(name, transformer, all_columns)], verbose_feature_names_out=False
    ).set_output(transform="pandas")
    return block.skb.apply(operation, no_wrap=True)


def cluster_block(Z, k):
    distances = Z.skb.apply(ClusterDistances(k), no_wrap=True)
    min_name = distances.columns[0].rsplit("_c", 1)[0] + "_min"
    minimum = distances.min(axis=1).to_frame(name=min_name)
    return skrub.deferred(pd.concat)([distances, minimum], axis=1)


def blend_predictions(catboost_prediction, xgboost_prediction, mode):
    if mode == "fit":
        return None
    return 0.5 * catboost_prediction + 0.5 * xgboost_prediction


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. Retain the test vocabulary used by the scored encoder;
    #    omit test predictions and the submission workflow.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 scored hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Build the geometric features and both model inputs. Learn the median,
    #    scaling, encodings, and geometry on the outer training rows only.
    numeric_mask = X.dtypes.map(pd.api.types.is_numeric_dtype)
    numeric_names = numeric_mask[numeric_mask].index
    categorical_names = numeric_mask[~numeric_mask].index

    numeric = X[numeric_names]
    # Preserve the original zero fill when a column's median is missing.
    imputed = transform_block(
        numeric, "median", SimpleImputer(strategy="median", keep_empty_features=True)
    )
    scaled = transform_block(imputed, "scale", MinMaxScaler(feature_range=(0, 1)))
    # Plain astype(str) preserves missing values under source pandas 3 semantics.
    categorical = X[categorical_names].astype(str)
    one_hot = transform_block(
        categorical,
        "one_hot",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            feature_name_combiner=one_hot_name,
        ),
    )
    representation = skrub.deferred(pd.concat)([scaled, one_hot], axis=1)
    # Keep the populated frame on the true branch. stratum took the first
    # branch of `shape == 0` and handed TruncatedSVD a one-column fallback.
    Z = (representation.shape[1] > 0).skb.if_else(
        representation, X.iloc[:, :0].assign(_zero=0.0)
    )

    # Infer latent widths and cluster counts at fit time, as the original did.
    svd_features = Z.skb.apply(AdaptiveSVD(), no_wrap=True)
    nmf_features = Z.clip(lower=0).skb.apply(AdaptiveNMF(), no_wrap=True)
    geom = skrub.deferred(pd.concat)(
        [svd_features, nmf_features, cluster_block(Z, 4),
         cluster_block(Z, 8), cluster_block(Z, 16)],
        axis=1,
    )
    # If two requested granularities cap to the same size, the original
    # dictionary keeps one column per name with the last assigned value.
    geom = geom.loc[:, ~geom.columns.duplicated(keep="last")]

    cb_raw = skrub.deferred(pd.concat)([numeric, categorical], axis=1)
    X_cb = skrub.deferred(pd.concat)([cb_raw[X.columns], geom], axis=1)

    # Preserve the source's external test vocabulary, while excluding the
    # outer scored rows. Keep both source missing-label branches; unknowns get -1.
    shared_columns = test_data.columns.intersection(categorical.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    ordinal = categorical.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    xgb_raw = skrub.deferred(pd.concat)([numeric, ordinal], axis=1)
    X_xgb = skrub.deferred(pd.concat)([xgb_raw[X.columns], geom], axis=1)
    X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)

    # 4. Fit both boosters. The original used the scored rows for early
    #    stopping; carve matching 80/20 eval splits out of the outer training
    #    rows instead, keeping the scored hold-out untouched.
    cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
    xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)

    cb_prediction = cb_parts["X"].skb.apply(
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
        y=cb_parts.get("y", y),
        fit_kwargs={
            "cat_features": categorical_names.tolist(),
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )

    xgb_y_fit = xgb_parts.get("y", y)
    xgb_prediction = xgb_parts["X"].skb.apply(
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
        y=xgb_y_fit,
        fit_kwargs={
            "eval_set": [
                (xgb_parts["X"], xgb_y_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )

    pred = cb_prediction.skb.apply_func(
        blend_predictions, xgb_prediction, skrub.eval_mode()
    )

    # 5. Score the original equal-weight blend with R² on the scored hold-out.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
