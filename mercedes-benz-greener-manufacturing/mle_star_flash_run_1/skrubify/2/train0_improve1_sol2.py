import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from skrub import selectors as s


N_SPLITS = 5
SEED = 42


class FoldLabelEncoder(TransformerMixin, BaseEstimator):
    """Learn sorted string codes independently for each selected column."""

    def fit(self, X, y=None):
        self.encoder_ = OrdinalEncoder(
            dtype=np.int64,
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-2,
        )
        codes = self.encoder_.fit_transform(X)
        # If astype(str) preserves missing values, assign them the next code
        # after the strings, as LabelEncoder would.
        self.missing_codes_ = np.maximum(codes.max(axis=0), -1) + 1
        return self

    def transform(self, X):
        codes = self.encoder_.transform(X)
        codes = np.where(codes == -2, self.missing_codes_, codes)
        return pd.DataFrame(codes, index=X.index, columns=X.columns)


class DropDuplicateFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.keep_columns_ = X.columns[~X.T.duplicated()]
        return self

    def transform(self, X):
        return X.loc[:, self.keep_columns_]


class GetXY(TransformerMixin, BaseEstimator):
    """Split a base model's training rows into fit and early-stopping sets."""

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


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


class NativePredictionXGBRegressor(xgb.XGBRegressor):
    """Retain the original xgb.train matrix type and all-tree prediction."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)

    def predict(self, X):
        # Booster.predict uses all retained trees, including the patience
        # rounds. XGBRegressor.predict would default to best_iteration.
        return self.get_booster().predict(xgb.DMatrix(X))


def make_base_plan(name, seed):
    """Record one base learner for one of the stack's internal folds."""
    # These plans are fitted directly on the rows supplied by the stacking
    # transformer. Their declared splitter is not run by make_learner().fit().
    base_X = skrub.var("X", None).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )
    base_y = skrub.var("y", None).skb.mark_as_y()

    if name == "ridge":
        return base_X.skb.apply(RidgeCV(alphas=np.logspace(-3, 3, 50)), y=base_y)

    # The original used its OOF rows for early stopping. Reserve the same
    # approximate fraction from the base fit's own training rows instead,
    # so neither the stack's OOF rows nor the outer scoring rows stop a booster.
    parts = base_X.skb.apply(
        GetXY(test_size=0.2, random_state=seed), y=base_y, no_wrap=True
    )
    X_fit, y_fit = parts["X"], parts.get("y", base_y)
    X_val, y_val = parts["X_val"], parts["y_val"]

    if name == "cb":
        model = CloneableCatBoostRegressor(
            iterations=1200,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=seed,
            eval_metric="RMSE",
            verbose=False,
        )
        return X_fit.skb.apply(
            model,
            y=y_fit,
            fit_kwargs={
                "eval_set": (X_val, y_val),
                "early_stopping_rounds": 50,
                "verbose": False,
            },
        )

    if name == "xgb":
        model = NativePredictionXGBRegressor(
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
            n_estimators=1500,
            early_stopping_rounds=50,
        )
        return X_fit.skb.apply(
            model,
            y=y_fit,
            fit_kwargs={
                "eval_set": [(X_fit, y_fit), (X_val, y_val)],
                "verbose": False,
            },
        )

    model = lgb.LGBMRegressor(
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
        random_state=seed,
        verbose=-1,
        n_estimators=1500,
    )
    return X_fit.skb.apply(
        model,
        y=y_fit,
        fit_kwargs={
            "eval_set": [(X_fit, y_fit), (X_val, y_val)],
            "callbacks": [lgb.early_stopping(50, verbose=False)],
        },
    )


class OOFBasePredictions(TransformerMixin, BaseEstimator):
    """Emit OOF predictions at meta-fit time and fold averages at score time."""

    def __init__(self, name):
        self.name = name

    def _fit_folds(self, X, y):
        target = np.asarray(y)
        inner_cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof = np.empty(len(X), dtype=np.float64)
        self.learners_ = []
        # This inner loop constructs the meta-learner's training features.
        # X and y here contain only the current outer fold's training rows.
        for fold, (fit_rows, oof_rows) in enumerate(inner_cv.split(X, target)):
            learner = base_plans[self.name][fold].skb.make_learner(fitted=False)
            learner.fit({"X": X.iloc[fit_rows], "y": target[fit_rows]})
            oof[oof_rows] = learner.predict({"X": X.iloc[oof_rows]})
            self.learners_.append(learner)
        return pd.DataFrame({self.name: oof}, index=X.index)

    def fit(self, X, y=None):
        self._fit_folds(X, y)
        return self

    def fit_transform(self, X, y=None):
        return self._fit_folds(X, y)

    def transform(self, X):
        values = np.zeros(len(X), dtype=np.float64)
        for learner in self.learners_:
            values += learner.predict({"X": X}) / N_SPLITS
        return pd.DataFrame({self.name: values}, index=X.index)


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit the optional test-file
    #    read, test predictions, and submission output. The unused native
    #    categorical CatBoost frame is omitted too: all four models used X_df.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and set the five-fold splitter.
    #    The original scored the meta-learner on the OOF matrix it fitted on.
    #    Score the complete stack on held-out rows instead.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )

    # 3. Preprocess and fit the stack. Learn label codes and column removal on
    #    each outer training fold, not on the full train/test vocabulary or
    #    the scored rows. Unseen categories receive code -1.
    categorical = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
    string_dtypes = X.skb.select(categorical).columns.skb.apply_func(
        dict.fromkeys, str
    )
    X_strings = X.astype(string_dtypes)
    X_encoded = X_strings.skb.apply(
        FoldLabelEncoder(), cols=categorical
    ).reindex(columns=X.columns)
    X_numeric = X_encoded.apply(pd.to_numeric, errors="coerce").fillna(0)
    X_nonconstant = X_numeric.skb.drop(s.filter(lambda col: col.nunique() <= 1))
    X_distinct = X_nonconstant.skb.apply(DropDuplicateFeatures(), no_wrap=True)

    num_data = X_distinct.select_dtypes(include=[np.number])
    features = X_distinct.assign(
        row_sum=num_data.sum(axis=1),
        row_mean=num_data.mean(axis=1),
        row_std=num_data.std(axis=1).fillna(0.0),
    )

    # Reuse the original five-fold scheme and 42 + fold seed schedule for the
    # stack's internal OOF predictions. Each booster has a recorded eval split.
    base_plans = {
        name: tuple(make_base_plan(name, SEED + fold) for fold in range(N_SPLITS))
        for name in ("cb", "xgb", "lgb", "ridge")
    }
    cb = features.skb.apply(OOFBasePredictions("cb"), y=y, no_wrap=True)
    xgb_features = features.skb.apply(OOFBasePredictions("xgb"), y=y, no_wrap=True)
    lgb_features = features.skb.apply(OOFBasePredictions("lgb"), y=y, no_wrap=True)
    ridge = features.skb.apply(OOFBasePredictions("ridge"), y=y, no_wrap=True)
    meta_features = cb.skb.concat([xgb_features, lgb_features, ridge], axis=1)
    pred = meta_features.skb.apply(LinearRegression(positive=True), y=y)

    # 4. Score — the splitter on mark_as_X drives the search. This is mean
    #    held-out R², not the original meta-learner's in-sample R².
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
