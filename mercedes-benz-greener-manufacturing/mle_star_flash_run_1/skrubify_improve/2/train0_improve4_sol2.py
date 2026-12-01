import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from skrub import selectors as s


N_SPLITS = 5
BASE_SEED = 42
MEMBER_ORDER = ["catboost", "xgboost", "lightgbm", "ridge"]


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


def shift_of(y):
    minimum = float(np.min(np.asarray(y, dtype=float)))
    return 0.0 if minimum > 0 else abs(minimum) + 1.0


def is_binary_column(col):
    return set(pd.Series(col).dropna().unique()).issubset({0, 1})


def is_varying(col):
    return col.nunique() > 1


def add_row_features(train, val):
    binary_cols = [col for col in train.columns if is_binary_column(train[col])]
    train_out = train.copy()
    val_out = val.copy()
    if binary_cols:
        train_out["row_binary_sum"] = (train[binary_cols] == 1).sum(axis=1)
        val_out["row_binary_sum"] = (val[binary_cols] == 1).sum(axis=1)
    train_out["row_sparsity"] = (train_out == 0).sum(axis=1) / train_out.shape[1]
    val_out["row_sparsity"] = (val_out == 0).sum(axis=1) / val_out.shape[1]
    keep = [col for col in train_out.columns if train_out[col].nunique() > 1]
    return train_out[keep], val_out[keep]


def encode_pair(train_X, val_X, test_X):
    cat_names = [col for col in train_X.columns if not pd.api.types.is_numeric_dtype(train_X[col])]
    strings_tr = train_X.astype({col: str for col in cat_names})
    strings_va = val_X.astype({col: str for col in cat_names})
    test_cats = test_X.reindex(columns=cat_names).astype(str)
    encoder = FoldLabelEncoder().fit(strings_tr[cat_names], test_values=test_cats)
    codes_tr = encoder.transform(strings_tr[cat_names])
    codes_va = encoder.transform(strings_va[cat_names])

    def place(raw, strings, codes):
        numeric = raw.drop(columns=cat_names).apply(pd.to_numeric, errors="coerce")
        frame = pd.concat([numeric, codes], axis=1).reindex(columns=raw.columns)
        return frame.fillna(0), strings

    encoded_tr, strings_tr = place(train_X, strings_tr, codes_tr)
    encoded_va, strings_va = place(val_X, strings_va, codes_va)
    numeric_tr, numeric_va = add_row_features(encoded_tr, encoded_va)
    return strings_tr, strings_va, numeric_tr, numeric_va, cat_names


class InnerFoldBundle(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, test_X):
        return self

    def fit_transform(self, X, y=None, *, test_X):
        target = np.asarray(y, dtype=float).reshape(-1)
        cb_folds, num_folds, ridge_folds = [], [], []
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=BASE_SEED)
        for fold_id, (tr, va) in enumerate(splitter.split(X)):
            strings_tr, strings_va, numeric_tr, numeric_va, cat_names = encode_pair(
                X.iloc[tr], X.iloc[va], test_X
            )
            y_tr = target[tr]
            shift = shift_of(y_tr)
            y_log = np.log(y_tr + shift)
            fit_pos, es_pos = train_test_split(
                np.arange(len(tr)), test_size=0.2, random_state=42
            )
            scaler = StandardScaler()
            dense_tr = scaler.fit_transform(numeric_tr.fillna(0))
            dense_va = scaler.transform(numeric_va.fillna(0))
            shared = {"pos": np.asarray(va), "seed": BASE_SEED + fold_id, "shift": shift}
            cb_folds.append(
                {
                    **shared,
                    "X_fit": strings_tr.iloc[fit_pos],
                    "y_fit": y_log[fit_pos],
                    "X_es": strings_tr.iloc[es_pos],
                    "y_es": y_log[es_pos],
                    "X_va": strings_va,
                    "cat_features": cat_names,
                }
            )
            num_folds.append(
                {
                    **shared,
                    "X_fit": numeric_tr.iloc[fit_pos],
                    "y_fit": y_log[fit_pos],
                    "X_es": numeric_tr.iloc[es_pos],
                    "y_es": y_log[es_pos],
                    "X_va": numeric_va,
                }
            )
            ridge_folds.append(
                {
                    **shared,
                    "X_tr": dense_tr,
                    "y_tr": y_log,
                    "X_va": dense_va,
                }
            )
        return {"cb_folds": cb_folds, "num_folds": num_folds, "ridge_folds": ridge_folds}

    def transform(self, X):
        return {"cb_folds": [], "num_folds": [], "ridge_folds": []}


def _raw_oof(X, name, folds, predict_log):
    oof = np.zeros(len(X), dtype=float)
    for fold in folds:
        logged = np.asarray(predict_log(fold), dtype=float).reshape(-1)
        oof[fold["pos"]] = np.exp(logged) - fold["shift"]
    return pd.DataFrame({name: oof}, index=X.index)


class CatBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_log(fold):
            model = CloneableCatBoost(
                iterations=1500,
                learning_rate=0.03,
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
                cat_features=fold["cat_features"],
                eval_set=(fold["X_es"], fold["y_es"]),
                verbose=False,
            )
            return model.predict(fold["X_va"])

        return _raw_oof(X, "catboost", folds, predict_log)

    def transform(self, X):
        return pd.DataFrame({"catboost": np.zeros(len(X))}, index=X.index)


class XGBoostOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_log(fold):
            model = AllTreesXGB(
                n_estimators=1800,
                objective="reg:squarederror",
                eval_metric="rmse",
                learning_rate=0.01,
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

        return _raw_oof(X, "xgboost", folds, predict_log)

    def transform(self, X):
        return pd.DataFrame({"xgboost": np.zeros(len(X))}, index=X.index)


class LightGBMOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_log(fold):
            model = lgb.LGBMRegressor(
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
                random_state=int(fold["seed"]),
                verbose=-1,
            )
            model.fit(
                fold["X_fit"],
                fold["y_fit"],
                eval_set=[(fold["X_es"], fold["y_es"])],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            return model.predict(fold["X_va"])

        return _raw_oof(X, "lightgbm", folds, predict_log)

    def transform(self, X):
        return pd.DataFrame({"lightgbm": np.zeros(len(X))}, index=X.index)


class RidgeOOF(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, folds):
        return self

    def fit_transform(self, X, y=None, *, folds):
        def predict_log(fold):
            model = RidgeCV(alphas=np.logspace(-2, 4, 20))
            model.fit(fold["X_tr"], fold["y_tr"])
            return model.predict(fold["X_va"])

        return _raw_oof(X, "ridge", folds, predict_log)

    def transform(self, X):
        return pd.DataFrame({"ridge": np.zeros(len(X))}, index=X.index)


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
        fit_transform_kwargs={"folds": bundle["num_folds"]},
    )
    oof_lgb = X.skb.apply(
        LightGBMOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["num_folds"]},
    )
    oof_ridge = X.skb.apply(
        RidgeOOF(),
        y=y,
        no_wrap=True,
        fit_transform_kwargs={"folds": bundle["ridge_folds"]},
    )
    oof = oof_cb.skb.concat([oof_xgb, oof_lgb, oof_ridge], axis=1)[MEMBER_ORDER]
    weights = oof.skb.apply(NNLSWeights(), y=y, no_wrap=True)
    pred = cb_raw.skb.apply_func(
        blend_members, xgb_raw, lgb_raw, ridge_raw, weights, mode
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
