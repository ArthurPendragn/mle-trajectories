import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


N_SPLITS = 5
SEED = 42
FOLD_COL = "__validation_fold__"


class CappedDecomposition(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix):
        self.estimator = estimator
        self.prefix = prefix

    def _initialize(self, X):
        # Preserve the original width-dependent cap without inspecting the CSV
        # at import time.
        self.estimator_ = clone(self.estimator).set_params(
            n_components=min(10, X.shape[1])
        )

    def _frame(self, values, index):
        return pd.DataFrame(values, index=index).add_prefix(self.prefix)

    def fit(self, X, y=None):
        self._initialize(X)
        self.estimator_.fit(X.to_numpy())
        return self

    def fit_transform(self, X, y=None):
        self._initialize(X)
        return self._frame(self.estimator_.fit_transform(X.to_numpy()), X.index)

    def transform(self, X):
        return self._frame(self.estimator_.transform(X.to_numpy()), X.index)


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


class FoldCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))

    def fit(
        self,
        X,
        y,
        *,
        fold_seed,
        cat_features,
        eval_set,
        early_stopping_rounds,
        verbose,
    ):
        self.set_params(random_seed=int(fold_seed))
        return super().fit(
            X,
            y,
            cat_features=cat_features,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=verbose,
        )


class FoldXGBRegressor(xgb.XGBRegressor):
    def fit(self, X, y, *, fold_seed, eval_set, verbose):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, eval_set=eval_set, verbose=verbose)

    def _create_dmatrix(self, ref=None, **kwargs):
        # The original native xgb.train call used ordinary DMatrix inputs.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Native Booster.predict uses every stored tree, including the trees
        # built after best_iteration. XGBRegressor.predict normally does not.
        return self.get_booster().predict(xgb.DMatrix(X, nthread=self.n_jobs))


def pair_predictions(cb, xgb_pred, mode):
    if mode == "fit":
        return None
    return np.column_stack((cb, xgb_pred)).astype(np.float64, copy=False)


def collect_oof_predictions(y_true, predictions):
    # With n_jobs=1, the scorer can collect both held-out prediction columns
    # for the original pooled optimization after grid search.
    y_true = np.asarray(y_true)
    oof_parts.append((y_true, predictions))
    return r2_score(y_true, predictions @ np.array([0.5, 0.5]))


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read. The optional test read,
    #    test predictions, and submission are not part of validation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — use the original five shuffled KFold splits.
    #    Record fold membership as metadata solely to recover 42 + fold at
    #    fit time. This reproduces KFold's shuffled positions and fold sizes;
    #    the splitter on mark_as_X still controls which rows are scored.
    n_rows = data.shape[0]
    positions = n_rows.skb.apply_func(np.arange)
    rng = skrub.as_data_op(SEED).skb.apply_func(np.random.RandomState)
    shuffled = rng.permutation(positions)
    shuffled_rank = shuffled.skb.apply_func(np.argsort)
    fold_sizes = (
        (skrub.as_data_op(np.arange(N_SPLITS)) < (n_rows % N_SPLITS)).astype(int)
        + n_rows // N_SPLITS
    )
    fold_ends = fold_sizes.skb.apply_func(np.cumsum)
    fold_ids = fold_ends.skb.apply_func(
        np.searchsorted, shuffled_rank, side="right"
    )

    y = data["y"].skb.mark_as_y()
    marked_X = data.drop(columns=["ID", "y"]).assign(
        **{FOLD_COL: fold_ids}
    ).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )
    fold_seed = (
        marked_X[FOLD_COL]
        .value_counts()
        .reindex(range(N_SPLITS), fill_value=0)
        .idxmin()
        + SEED
    )
    X = marked_X.drop(columns=[FOLD_COL])

    # 3. Preprocess and fit — learn the ordinal vocabulary and decompositions
    #    from each fold's training rows, not from all training or test rows.
    #    OrdinalEncoder gives the same sorted codes as LabelEncoder on the
    #    fitted vocabulary; unseen validation categories get -1.
    numeric = s.filter(lambda column: pd.api.types.is_numeric_dtype(column.dtype))
    X_num = X.skb.select(numeric)
    X_cat = X.skb.select(~numeric).astype(str)
    cat_features = X_cat.columns.tolist()

    X_cb = X_num.skb.concat([X_cat], axis=1)[X.columns]
    X_xgb_encoded = X_cb.skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        ),
        cols=~numeric,
    )
    X_xgb = X_xgb_encoded[X.columns].apply(pd.to_numeric, errors="coerce").fillna(0)

    pca = X_num.skb.apply(
        CappedDecomposition(PCA(random_state=42), "pca_"), no_wrap=True
    )
    ica = X_num.skb.apply(
        CappedDecomposition(FastICA(random_state=42, max_iter=1000), "ica_"),
        no_wrap=True,
    )
    tsvd = X_num.skb.apply(
        CappedDecomposition(TruncatedSVD(random_state=42), "tsvd_"), no_wrap=True
    )
    decomp = pca.skb.concat([ica, tsvd], axis=1)
    X_cb_enhanced = X_cb.skb.concat([decomp], axis=1)
    X_xgb_enhanced = X_xgb.skb.concat([decomp], axis=1)

    # The original early-stopped on the scored fold. Use the same 20% fraction
    # inside the outer training rows instead; both boosters use the same
    # inner split. The outer validation rows are never used for early stopping.
    cb_parts = X_cb_enhanced.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    xgb_parts = X_xgb_enhanced.skb.apply(
        GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
    )
    X_cb_fit, y_cb_fit = cb_parts["X"], cb_parts.get("y", y)
    X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)

    cb_pred = X_cb_fit.skb.apply(
        FoldCatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            eval_metric="RMSE",
            verbose=False,
        ),
        y=y_cb_fit,
        fit_kwargs={
            "fold_seed": fold_seed,
            "cat_features": cat_features,
            "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_xgb_fit.skb.apply(
        FoldXGBRegressor(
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
            n_estimators=1500,
            early_stopping_rounds=50,
        ),
        y=y_xgb_fit,
        fit_kwargs={
            "fold_seed": fold_seed,
            "eval_set": [
                (X_xgb_fit, y_xgb_fit),
                (xgb_parts["X_val"], xgb_parts["y_val"]),
            ],
            "verbose": False,
        },
    )
    pred = cb_pred.skb.apply_func(pair_predictions, xgb_pred, skrub.eval_mode())

    # 4. Score — grid search collects the held-out predictions. Its mean score
    #    is the fold-wise R² for the initial 50/50 blend, not the final metric.
    #    Keep the original pooled SLSQP optimization and pooled R² below.
    #    That final R² is optimistic because the weights are chosen and scored
    #    on the same OOF predictions, as in the original.
    if __name__ == "__main__":
        oof_parts = []
        search = pred.skb.make_grid_search(
            n_jobs=1,
            fitted=True,
            refit=False,
            scoring=make_scorer(collect_oof_predictions),
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score (initial 50/50 blend): {variant_score}")

        y_oof = np.concatenate([target for target, _ in oof_parts])
        cb_oof, xgb_oof = np.concatenate(
            [predictions for _, predictions in oof_parts], axis=0
        ).T

        def loss_func(weights):
            w_cb, w_xgb = weights
            return -r2_score(y_oof, w_cb * cb_oof + w_xgb * xgb_oof)

        opt_res = minimize(
            loss_func,
            [0.5, 0.5],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0)],
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        best_w_cb, best_w_xgb = opt_res.x
        ensemble_oof = best_w_cb * cb_oof + best_w_xgb * xgb_oof
        final_validation_score = r2_score(y_oof, ensemble_oof)
        print(f"Optimal Weights: CatBoost={best_w_cb:.4f}, XGBoost={best_w_xgb:.4f}")
        print(f"Final Validation Performance: {final_validation_score}")
