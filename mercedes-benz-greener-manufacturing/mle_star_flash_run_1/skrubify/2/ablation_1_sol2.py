import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.utils import check_random_state
from skrub import selectors as s


N_SPLITS = 5
SEED = 42
FOLD_COLUMN = "__skrub_original_fold__"


def nonnumeric_columns(frame):
    return frame.columns[~frame.dtypes.map(pd.api.types.is_numeric_dtype)]


class GetXY(TransformerMixin, BaseEstimator):
    """Route fold-training rows to booster fitting, early stopping, and NNLS."""

    def __init__(self, test_size=0.2, random_state=42, calibrate=False):
        self.test_size = test_size
        self.random_state = random_state
        self.calibrate = calibrate

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y):
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        calibration = None
        if self.calibrate:
            calibration = []
            inner_cv = KFold(
                n_splits=N_SPLITS, shuffle=True, random_state=self.random_state
            )
            for train, held_out in inner_cv.split(X):
                fit, stop = train_test_split(
                    train, test_size=self.test_size, random_state=self.random_state
                )
                calibration.append((train, fit, stop, held_out))
        return {
            "X": X_fit,
            "X_val": X_val,
            "y": y_fit,
            "y_val": y_val,
            "calibration": calibration,
        }

    def transform(self, X):
        return {
            "X": X,
            "X_val": None,
            "y": None,
            "y_val": None,
            "calibration": None,
        }


def booster_views(frame):
    cb = frame.filter(regex=r"^cb__").rename(
        columns=lambda name: name.removeprefix("cb__")
    )
    numeric = frame.filter(regex=r"^num__").rename(
        columns=lambda name: name.removeprefix("num__")
    )
    return cb, numeric


def fit_boosters(X, y, eval_set, seed, patience):
    X_val, y_val = eval_set
    cb_X, numeric_X = booster_views(X)
    cb_val, numeric_val = booster_views(X_val)

    cb = CatBoostRegressor(
        iterations=1500,
        learning_rate=0.03,
        depth=4,
        l2_leaf_reg=5.0,
        subsample=0.8,
        random_seed=seed,
        cat_features=nonnumeric_columns(cb_X).tolist(),
        eval_metric="RMSE",
        verbose=False,
    )
    cb.fit(
        cb_X,
        y,
        eval_set=(cb_val, y_val),
        early_stopping_rounds=patience,
        verbose=False,
    )

    dtrain = xgb.DMatrix(numeric_X, label=y)
    dval = xgb.DMatrix(numeric_val, label=y_val)
    xgb_model = xgb.train(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "learning_rate": 0.01,
            "max_depth": 3,
            "subsample": 0.75,
            "colsample_bytree": 0.7,
            "alpha": 2.0,
            "lambda": 5.0,
            "random_state": seed,
            "tree_method": "hist",
        },
        dtrain,
        num_boost_round=1800,
        evals=[(dval, "val")],
        early_stopping_rounds=patience,
        verbose_eval=False,
    )

    lgb_train = lgb.Dataset(numeric_X, label=y)
    lgb_val = lgb.Dataset(numeric_val, label=y_val, reference=lgb_train)
    lgb_model = lgb.train(
        {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.015,
            "num_leaves": 15,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 3.0,
            "random_state": seed,
            "verbose": -1,
        },
        lgb_train,
        num_boost_round=1800,
        valid_sets=[lgb_val],
        callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)],
    )
    return cb, xgb_model, lgb_model


def predict_components(boosters, ridge, X, ridge_X):
    cb, xgb_model, lgb_model = boosters
    cb_X, numeric_X = booster_views(X)
    return np.column_stack(
        [
            cb.predict(cb_X),
            # Native Booster.predict uses all trees grown before stopping,
            # as in the original, rather than truncating at best_iteration.
            xgb_model.predict(xgb.DMatrix(numeric_X)),
            lgb_model.predict(numeric_X),
            ridge.predict(ridge_X),
        ]
    )


def inverse(predictions, mode):
    """Invert each log-scale member before weighting and clipping."""
    if mode == "fit":
        return predictions
    if predictions.shape[0] == 0:
        return predictions[:, 0]
    weights = predictions[0, 4:8]
    shift, lower, upper = predictions[0, 8:11]
    components = np.exp(predictions[:, :4]) - shift
    return np.clip(np.dot(components, weights), lower, upper)


class AblationEnsemble(RegressorMixin, BaseEstimator):
    """Fit the original four models and learn the fold's blend weights."""

    def __init__(self, use_target_transform=True, use_nnls=True):
        self.use_target_transform = use_target_transform
        self.use_nnls = use_nnls

    def fit(
        self,
        X,
        y,
        *,
        eval_set,
        early_stopping_rounds,
        ridge_X,
        ridge_y,
        seed,
        shift,
        lower,
        upper,
        calibration_X=None,
        calibration_y=None,
        calibration_splits=None,
    ):
        self.shift_ = shift
        self.lower_ = lower
        self.upper_ = upper
        self.boosters_ = fit_boosters(
            X, y, eval_set, seed, early_stopping_rounds
        )
        # Ridge does not early-stop: it uses the entire outer training fold.
        self.ridge_ = RidgeCV(alphas=np.logspace(-2, 4, 20)).fit(ridge_X, ridge_y)
        self.weights_ = np.ones(4) / 4

        if self.use_nnls:
            # The original fitted NNLS on the same OOF rows it scored.
            # Fit it instead on inner OOF predictions from outer-training rows.
            # GetXY has already supplied the inner early-stopping splits.
            oof = np.zeros((len(calibration_X), 4), dtype=np.float64)
            numeric = booster_views(calibration_X)[1].fillna(0)
            for fold, (train, fit, stop, held_out) in enumerate(calibration_splits):
                boosters = fit_boosters(
                    calibration_X.iloc[fit],
                    ridge_y.iloc[fit],
                    (calibration_X.iloc[stop], ridge_y.iloc[stop]),
                    SEED + fold,
                    early_stopping_rounds,
                )
                scaler = StandardScaler()
                ridge = RidgeCV(alphas=np.logspace(-2, 4, 20)).fit(
                    scaler.fit_transform(numeric.iloc[train]), ridge_y.iloc[train]
                )
                oof[held_out] = predict_components(
                    boosters,
                    ridge,
                    calibration_X.iloc[held_out],
                    scaler.transform(numeric.iloc[held_out]),
                )

            if self.use_target_transform:
                oof = np.exp(oof) - self.shift_
            weights, _ = nnls(oof, np.asarray(calibration_y))
            total = weights.sum()
            if total > 0:
                self.weights_ = weights / total
        return self

    def predict(self, X, *, ridge_X):
        components = predict_components(self.boosters_, self.ridge_, X, ridge_X)
        if self.use_target_transform:
            # Carry the fitted blend parameters with the transformed member
            # predictions so the inverse node never needs scored targets.
            blend_parameters = np.r_[
                self.weights_, self.shift_, self.lower_, self.upper_
            ]
            return np.column_stack(
                [components, np.broadcast_to(blend_parameters, (len(X), 7))]
            )
        return np.clip(
            np.dot(components, self.weights_), self.lower_, self.upper_
        )


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and use the original five shuffled KFold splits.
    # Fold membership comes from row order alone and recovers the original
    # 42 + fold booster seed. It is not used as a model feature.
    n_rows = data.shape[0]
    fold_rng = skrub.as_data_op(SEED).skb.apply_func(check_random_state)
    positions = fold_rng.permutation(n_rows).argsort()
    fold_size = n_rows // N_SPLITS
    larger_folds = n_rows % N_SPLITS
    boundary = larger_folds * (fold_size + 1)
    fold_ids = (positions < boundary).skb.apply_func(
        np.where,
        positions // (fold_size + 1),
        larger_folds + (positions - boundary) // fold_size,
    )
    y = data["y"].skb.mark_as_y()
    X_marked = (
        data.drop(columns=["ID", "y"])
        .assign(**{FOLD_COLUMN: fold_ids})
        .skb.mark_as_X(
            cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
            split_kwargs={},
        )
    )
    seed = SEED + sum(range(N_SPLITS)) - X_marked[FOLD_COLUMN].unique().sum()
    X = X_marked.drop(columns=[FOLD_COLUMN])

    # 3. Build both feature views and the four original ablation variants.
    nonnumeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col.dtype))
    cb_strings = X.skb.select(nonnumeric).astype(str).fillna("nan")
    X_cb = X.skb.drop(nonnumeric).skb.concat([cb_strings], axis=1).reindex(
        columns=X.columns
    )

    # OrdinalEncoder uses the same sorted string codes as LabelEncoder on
    # fitted categories. Fit inside each fold instead of on the full table,
    # and use -1 for categories that were not seen in training.
    ordinal = ColumnTransformer(
        [
            (
                "category",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.int64,
                ),
                nonnumeric_columns,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    X_num = (
        X_cb.skb.apply(ordinal, no_wrap=True)
        .reindex(columns=X.columns)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    # Fit the binary and nonconstant column selections on training rows.
    # Sparsity includes the binary sum only when there are binary columns.
    binary = X_num.skb.select(s.filter(lambda col: col.dropna().isin([0, 1]).all()))
    with_binary_sum = X_num.assign(row_binary_sum=(binary == 1).sum(axis=1))
    row_features = (binary.shape[1] > 0).skb.if_else(with_binary_sum, X_num)
    with_sparsity = row_features.assign(
        row_sparsity=(row_features == 0).sum(axis=1) / row_features.shape[1]
    )
    X_engineered = with_sparsity.skb.select(s.filter(lambda col: col.nunique() > 1))

    # Learn the log shift and clipping bounds from training targets only.
    lower, upper = y.min(), y.max()
    shift = (lower > 0).skb.if_else(0.0, lower.skb.apply_func(np.abs) + 1.0)
    y_log = (y + shift).skb.apply_func(np.log)

    def make_variant(numeric, use_target_transform, use_nnls):
        model_y = y_log if use_target_transform else y
        ridge_X = numeric.fillna(0).skb.apply(
            StandardScaler().set_output(transform="pandas"), no_wrap=True
        )
        booster_X = X_cb.add_prefix("cb__").skb.concat(
            [numeric.add_prefix("num__")], axis=1
        )

        # The original early-stopped on the rows it scored. Keep the model
        # budgets and 50-round patience, but reserve 20% of each training fit
        # for early stopping so the scored rows never enter fitting.
        parts = booster_X.skb.apply(
            GetXY(test_size=0.2, random_state=SEED, calibrate=use_nnls),
            y=model_y,
            no_wrap=True,
        )
        fit_kwargs = {
            "eval_set": (parts["X_val"], parts["y_val"]),
            "early_stopping_rounds": 50,
            "ridge_X": ridge_X,
            "ridge_y": model_y,
            "seed": seed,
            "shift": shift if use_target_transform else 0.0,
            "lower": lower,
            "upper": upper,
        }
        if use_nnls:
            fit_kwargs.update(
                calibration_X=booster_X,
                calibration_y=y,
                calibration_splits=parts["calibration"],
            )

        prediction = parts["X"].skb.apply(
            AblationEnsemble(
                use_target_transform=use_target_transform, use_nnls=use_nnls
            ),
            y=parts.get("y", model_y),
            fit_kwargs=fit_kwargs,
            predict_kwargs={"ridge_X": ridge_X},
            no_wrap=True,
        )
        if use_target_transform:
            return prediction.skb.apply_func(inverse, skrub.eval_mode())
        return prediction

    variants = {
        "Baseline (Full Pipeline with Log Transform, Feature Eng, NNLS)": make_variant(
            X_engineered, use_target_transform=True, use_nnls=True
        ),
        "Ablation 1 (Without Log Target Transform)": make_variant(
            X_engineered, use_target_transform=False, use_nnls=True
        ),
        "Ablation 2 (Without Row Aggregations & Zero-Variance Filtering)": make_variant(
            X_num, use_target_transform=True, use_nnls=True
        ),
        "Ablation 3 (Without NNLS Optimization / Uniform Average Blend)": make_variant(
            X_engineered, use_target_transform=True, use_nnls=False
        ),
    }
    pred = skrub.choose_from(variants, name="variant").as_data_op()

    # 4. Score R² on the raw target. Grid search reports mean fold R² rather
    # than the original's single R² pooled over all out-of-fold predictions.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}"
        )
