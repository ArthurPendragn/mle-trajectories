import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
from skrubify.scoring import PooledR2Scoring
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


N_SPLITS = 5
SEED = 42
PREDICTION_COLUMNS = ["cb", "xgb", "lgb", "ridge"]
CATEGORICAL = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))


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


class DropDuplicateFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.keep_columns_ = X.columns[~X.T.duplicated()]
        return self

    def transform(self, X):
        return X.loc[:, self.keep_columns_]


class GetXY(TransformerMixin, BaseEstimator):
    """Carve an early-stopping eval set out of this fit's training rows."""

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
        # xgb.train used an ordinary DMatrix, not QuantileDMatrix.
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict keeps every stored tree, including rounds after
        # best_iteration. XGBRegressor.predict would stop at the best round.
        return self.get_booster().predict(xgb.DMatrix(X))


class FoldLGBMRegressor(lgb.LGBMRegressor):
    def fit(self, X, y, *, fold_seed, **kwargs):
        self.set_params(random_state=int(fold_seed))
        return super().fit(X, y, **kwargs)


def held_out_seed(X, n_rows):
    """Recover the original ``42 + fold`` from the KFold block held out of X."""
    row_positions = n_rows.skb.apply_func(np.arange)
    rng = skrub.as_data_op(SEED).skb.apply_func(np.random.RandomState)
    shuffled_ranks = rng.permutation(row_positions).skb.apply_func(np.argsort)
    boundary_numbers = np.arange(1, N_SPLITS)
    extras = (n_rows % N_SPLITS).skb.apply_func(np.minimum, boundary_numbers)
    boundaries = (n_rows // N_SPLITS) * boundary_numbers + extras
    fold_ids = boundaries.skb.apply_func(
        np.searchsorted, shuffled_ranks, side="right"
    )
    training_counts = fold_ids[X.index].skb.apply_func(
        np.bincount, minlength=N_SPLITS
    )
    return training_counts.skb.apply_func(np.argmin) + SEED


def assemble_predictions(frame, cb, xgb_pred, lgb_pred, ridge, mode):
    """Stack the four base outputs. Fit mode has no scored predictions yet.

    stratum evaluates this node while fitting. The meta-learner does not read
    that placeholder: it is fit on the inner OOF matrix, and the scored
    output is the meta-learner applied to the outer models.
    """
    index = frame.index
    values_in = (cb, xgb_pred, lgb_pred, ridge)
    if mode != "predict":
        return pd.DataFrame(index=index, columns=PREDICTION_COLUMNS, dtype=float)
    columns = {}
    for name, values in zip(PREDICTION_COLUMNS, values_in):
        array = np.asarray(values, dtype=float).reshape(-1)
        if len(array) != len(index):
            raise RuntimeError(
                f"{name} prediction length {len(array)} != {len(index)} rows"
            )
        columns[name] = array
    return pd.DataFrame(columns, index=index)


def base_predictions(X, y, n_rows):
    """Four models on the label-encoded frame. None of them sees cat_features."""
    # test.csv supplies category levels the original LabelEncoder fit before
    # scoring. The exists() guard is an environment check and is dropped.
    test_data = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)
    seed = held_out_seed(X, n_rows)

    cat_frame = X.skb.select(CATEGORICAL).astype(str)
    shared_columns = test_data.columns.intersection(cat_frame.columns, sort=False)
    test_values = test_data[shared_columns].astype(str)
    encoded = cat_frame.skb.apply(
        FoldLabelEncoder(),
        no_wrap=True,
        fit_transform_kwargs={"test_values": test_values},
    )
    # Hold-out-only strings get -1. Every model then sees this numeric frame.
    X_encoded = (
        X.drop(columns=cat_frame.columns)
        .skb.concat([encoded], axis=1)
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    X_nonconstant = X_encoded.skb.drop(s.filter(lambda col: col.nunique() <= 1))
    X_distinct = X_nonconstant.skb.apply(DropDuplicateFeatures(), no_wrap=True)
    num_data = X_distinct.select_dtypes(include=[np.number])
    features = X_distinct.assign(
        row_sum=num_data.sum(axis=1),
        row_mean=num_data.mean(axis=1),
        row_std=num_data.std(axis=1).fillna(0.0),
    )

    # The original early-stopped on the scored fold. Keep each booster's
    # patience and round cap, and carve the eval rows from this fit's
    # training rows. RidgeCV has no eval set and sees every training row.
    parts = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
    X_fit, y_fit = parts["X"], parts.get("y", y)
    X_val, y_val = parts["X_val"], parts["y_val"]

    cb_pred = X_fit.skb.apply(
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
        y=y_fit,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": (X_val, y_val),
            "early_stopping_rounds": 50,
            "verbose": False,
        },
    )
    xgb_pred = X_fit.skb.apply(
        FoldXGBRegressor(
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
        y=y_fit,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "verbose": False,
        },
    )
    lgb_pred = X_fit.skb.apply(
        FoldLGBMRegressor(
            n_estimators=1500,
            objective="regression",
            metric="rmse",
            learning_rate=0.01,
            max_depth=4,
            num_leaves=15,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        ),
        y=y_fit,
        fit_kwargs={
            "fold_seed": seed,
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        },
    )
    ridge_pred = features.skb.apply(RidgeCV(alphas=np.logspace(-3, 3, 50)), y=y)
    return X[[]].skb.apply_func(
        assemble_predictions, cb_pred, xgb_pred, lgb_pred, ridge_pred, skrub.eval_mode()
    )


class InnerOOFStack(RegressorMixin, BaseEstimator):
    """Fit LinearRegression(positive=True) on inner OOF, apply it outside.

    The original fit the meta-learner on the same OOF matrix it scored, and
    each OOF entry was the single model trained on that fold's training rows.
    The five inner models are not averaged to produce the scored prediction.
    """

    def fit(self, X, y, *, raw_X):
        del X  # placeholder during fit; the meta-learner trains on inner OOF
        inner_features = raw_X.reset_index(drop=True)
        inner_target = pd.Series(np.asarray(y).reshape(-1), index=inner_features.index)
        blocks = []
        targets = []
        with skrub.config_context(eager_data_ops=False):
            inner_X = skrub.var("inner_X", None).skb.mark_as_X(
                cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
                split_kwargs={},
            )
            inner_y = skrub.var("inner_y", None).skb.mark_as_y()
            inner_n = skrub.var("inner_n", len(inner_features))
            inner_pred = base_predictions(inner_X, inner_y, inner_n)
        inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for fit_rows, oof_rows in inner_cv.split(inner_features):
            learner = inner_pred.skb.make_learner(fitted=False)
            learner.fit(
                {
                    "inner_X": inner_features.iloc[fit_rows],
                    "inner_y": inner_target.iloc[fit_rows],
                    "inner_n": len(inner_features),
                }
            )
            held_out = learner.predict(
                {
                    "inner_X": inner_features.iloc[oof_rows],
                    "inner_y": inner_target.iloc[oof_rows],
                    "inner_n": len(inner_features),
                }
            )
            blocks.append(np.asarray(held_out, dtype=float))
            targets.append(np.asarray(inner_target.iloc[oof_rows]).reshape(-1))
        oof = np.concatenate(blocks, axis=0)
        target = np.concatenate(targets)
        if oof.shape != (len(target), len(PREDICTION_COLUMNS)):
            raise RuntimeError(
                f"Expected inner OOF shape {(len(target), len(PREDICTION_COLUMNS))}, "
                f"got {oof.shape}."
            )
        self.meta_ = LinearRegression(positive=True)
        self.meta_.fit(oof, target)
        return self

    def predict(self, X):
        return np.asarray(self.meta_.predict(np.asarray(X, dtype=float))).reshape(-1)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data. Test prediction and the submission file are omitted.
    #    The first half's native-string CatBoost frame is unused: every model
    #    in the scored half trains on the label-encoded table.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target. The original shuffled 5-fold is the scored split.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )
    n_rows = data.shape[0]

    # 3. Each base model predicts from the outer training rows. The
    #    meta-learner is fit on an inner 5-fold OOF of those rows, so the
    #    scored rows never enter it, and is applied to the outer predictions.
    outer_predictions = base_predictions(X, y, n_rows)
    pred = outer_predictions.skb.apply(
        InnerOOFStack(),
        y=y,
        fit_kwargs={"raw_X": X},
        no_wrap=True,
    )

    # 4. Score pooled outer-OOF R² of the one-dimensional meta prediction.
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
