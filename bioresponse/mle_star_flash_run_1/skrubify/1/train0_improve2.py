import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


PROBABILITY_COLUMNS = ["lgb", "cb", "xgb"]


def make_splitter():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the rows passed to fit."""

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


def booster_plan(booster, model):
    with skrub.config_context(eager_data_ops=False):
        X = skrub.var("X").skb.mark_as_X(cv=make_splitter(), split_kwargs={})
        y = skrub.var("y").skb.mark_as_y()

        # The original early-stopped on the rows it scored. Instead, reserve
        # an eval set from each booster's own training rows. The split
        # selects rows without changing the target labels.
        X_y = X.skb.apply(GetXY(), y=y, no_wrap=True)
        X_fit = X_y["X"]
        y_fit = X_y.get("y", y)
        X_val, y_val = X_y["X_val"], X_y["y_val"]

        if booster == "lgb":
            fit_kwargs = {
                "eval_set": [(X_val, y_val)],
                "callbacks": [
                    lgb.early_stopping(stopping_rounds=50, verbose=False)
                ],
            }
        elif booster == "cb":
            fit_kwargs = {
                "eval_set": (X_val, y_val),
                "early_stopping_rounds": 50,
                "verbose": False,
            }
        else:
            fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}

        return X_fit.skb.apply(model, y=y_fit, fit_kwargs=fit_kwargs)


class CrossFittedProbability(TransformerMixin, BaseEstimator):
    """Produce one booster's OOF training column and fold-averaged predictions."""

    def __init__(self, booster, model):
        self.booster = booster
        self.model = model

    def fit(self, X, y):
        self._fit_folds(X, y)
        return self

    def fit_transform(self, X, y):
        oof = self._fit_folds(X, y)
        return pd.DataFrame({self.booster: oof}, index=X.index)

    def _fit_folds(self, X, y):
        # This inner cross-fitting loop only sees outer training rows.
        # Each OOF prediction comes from a model that did not fit on that row.
        labels = np.asarray(y)
        cv = make_splitter()
        plan = booster_plan(self.booster, self.model)
        oof = np.empty(len(X), dtype=np.float64)
        self.learners_ = []

        for train_idx, val_idx in cv.split(X, labels):
            learner = plan.skb.make_learner()
            learner.fit({"X": X.iloc[train_idx], "y": labels[train_idx]})
            oof[val_idx] = learner.predict_proba({"X": X.iloc[val_idx]})[:, 1]
            self.learners_.append(learner)

        return oof

    def transform(self, X):
        # As in the original's prediction path for unseen rows, average the
        # fold models' probabilities before applying isotonic calibration.
        positive = np.zeros(len(X), dtype=np.float64)
        for learner in self.learners_:
            positive += learner.predict_proba({"X": X})[:, 1] / len(self.learners_)
        return pd.DataFrame({self.booster: positive}, index=X.index)


class OptimizedProbabilityBlend(ClassifierMixin, BaseEstimator):
    """Learn the original SLSQP weights and clipping threshold."""

    def fit(self, X, y):
        probabilities = np.asarray(X, dtype=np.float64)
        self.classes_ = np.unique(y)

        def loss_func(params):
            blended = np.dot(probabilities, params[:3])
            eps = params[3]
            return log_loss(y, np.clip(blended, eps, 1.0 - eps))

        result = minimize(
            loss_func,
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 1e-15],
            method="SLSQP",
            bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (1e-15, 1e-3)],
            constraints={"type": "eq", "fun": lambda p: np.sum(p[:3]) - 1.0},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        self.weights_ = result.x[:3] / np.sum(result.x[:3])
        self.eps_ = result.x[3]
        return self

    def predict_proba(self, X):
        blended = np.dot(np.asarray(X, dtype=np.float64), self.weights_)
        positive = np.clip(blended, self.eps_, 1.0 - self.eps_)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training CSV read. Omit the test CSV,
    #    test-set prediction, and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep every other column.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=make_splitter(), split_kwargs={}
    )

    # 3. Models, calibration, and blending — preserve all three boosters.
    #    Train the calibrators and blend on inner OOF probabilities instead
    #    of fitting and scoring them on the same pooled outer OOF rows.
    model_lgb = lgb.LGBMClassifier(
        objective="binary",
        metric="binary_logloss",
        boosting_type="gbdt",
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        feature_fraction=0.6,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l1=0.1,
        lambda_l2=1.0,
        random_state=42,
        verbose=-1,
        n_jobs=-1,
        n_estimators=1500,
    )
    model_cb = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="Logloss",
        rsm=0.6,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=False,
    )
    model_xgb = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="logloss",
        random_state=42,
        early_stopping_rounds=50,
    )

    lgb_probs = X.skb.apply(
        CrossFittedProbability("lgb", model_lgb), y=y, no_wrap=True
    )
    cb_probs = X.skb.apply(
        CrossFittedProbability("cb", model_cb), y=y, no_wrap=True
    )
    xgb_probs = X.skb.apply(
        CrossFittedProbability("xgb", model_xgb), y=y, no_wrap=True
    )

    lgb_cal = lgb_probs["lgb"].skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y, no_wrap=True
    )
    cb_cal = cb_probs["cb"].skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y, no_wrap=True
    )
    xgb_cal = xgb_probs["xgb"].skb.apply(
        IsotonicRegression(out_of_bounds="clip"), y=y, no_wrap=True
    )
    calibrated = lgb_probs.assign(lgb=lgb_cal, cb=cb_cal, xgb=xgb_cal)[
        PROBABILITY_COLUMNS
    ]
    pred = calibrated.skb.apply(OptimizedProbabilityBlend(), y=y)

    # 4. Score — the outer splitter on mark_as_X drives the search.
    #    The final line reports positive held-out log loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(
            f"Final Validation Performance: "
            f"{-search.results_['mean_test_score'].iloc[0]}"
        )
