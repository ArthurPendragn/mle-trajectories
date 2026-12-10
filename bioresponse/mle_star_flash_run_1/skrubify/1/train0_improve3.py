import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


def make_folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the base model's training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class BaseOOF(TransformerMixin, BaseEstimator):
    """Generate base-model OOF probabilities and retain the fold models."""

    def __init__(self, estimator, model_name):
        self.estimator = estimator
        self.model_name = model_name

    def _fit_fold_plan(self, X, labels):
        # The original early-stopped on the same rows it predicted for OOF
        # scoring. Reserve 20% of this base fold's training rows instead,
        # retaining the original 50-round patience and boosting limits.
        with skrub.config_context(eager_data_ops=False):
            fold_X = skrub.var("fold_X", X).skb.mark_as_X(
                cv=make_folds(), split_kwargs={}
            )
            fold_y = skrub.var("fold_y", labels).skb.mark_as_y()
            X_y = fold_X.skb.apply(GetXY(), y=fold_y, no_wrap=True)
            X_fit = X_y["X"]
            y_fit = X_y.get("y", fold_y)
            X_val, y_val = X_y["X_val"], X_y["y_val"]

            if self.model_name == "lgb":
                fit_kwargs = {
                    "eval_set": [(X_val, y_val)],
                    "callbacks": [
                        lgb.early_stopping(stopping_rounds=50, verbose=False)
                    ],
                }
            elif self.model_name == "cb":
                fit_kwargs = {
                    "eval_set": (X_val, y_val),
                    "early_stopping_rounds": 50,
                    "verbose": False,
                }
            else:
                fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}

            fold_pred = X_fit.skb.apply(
                self.estimator, y=y_fit, fit_kwargs=fit_kwargs
            )
            learner = fold_pred.skb.make_learner()

        # Fit exactly once on the already-selected base fold's training rows.
        learner.fit({"fold_X": X, "fold_y": labels})
        return learner

    @staticmethod
    def _positive_probability(model, X):
        return np.asarray(model.predict_proba({"fold_X": X}))[:, 1]

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        labels = np.asarray(y).ravel()
        oof = np.zeros(len(X))
        self.models_ = []
        # These internal splits generate training features for the stack.
        # They do not select the rows used for the outer validation score.
        for train_idx, val_idx in make_folds().split(X, labels):
            model = self._fit_fold_plan(X.iloc[train_idx], labels[train_idx])
            oof[val_idx] = self._positive_probability(model, X.iloc[val_idx])
            self.models_.append(model)
        return pd.DataFrame({self.model_name: oof}, index=X.index)

    def transform(self, X):
        # Average fold probabilities before clipping and building meta-features.
        probabilities = np.zeros(len(X))
        for model in self.models_:
            probabilities += self._positive_probability(model, X) / len(self.models_)
        return pd.DataFrame({self.model_name: probabilities}, index=X.index)


class MetaOOF(TransformerMixin, BaseEstimator):
    """Generate OOF probabilities from the original logistic meta-learner."""

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y):
        labels = np.asarray(y).ravel()
        oof = np.zeros(len(X))
        self.models_ = []
        # These internal splits generate OOF inputs for beta calibration.
        for train_idx, val_idx in make_folds().split(X, labels):
            model = LogisticRegressionCV(
                Cs=np.logspace(-3, 3, 10),
                penalty="elasticnet",
                solver="saga",
                l1_ratios=[0.1, 0.5, 0.9],
                cv=3,
                scoring="neg_log_loss",
                max_iter=1000,
                random_state=42,
            )
            model.fit(X.iloc[train_idx], labels[train_idx])
            oof[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
            self.models_.append(model)
        return pd.DataFrame({"meta_probability": oof}, index=X.index)

    def transform(self, X):
        probabilities = np.zeros(len(X))
        for model in self.models_:
            probabilities += model.predict_proba(X)[:, 1] / len(self.models_)
        return pd.DataFrame({"meta_probability": probabilities}, index=X.index)


class BetaCalibrator(ClassifierMixin, BaseEstimator):
    """Fit the original bounded beta calibration on training OOF scores."""

    def fit(self, X, y):
        labels = np.asarray(y).ravel()
        self.classes_ = np.unique(labels)
        p = np.clip(X["meta_probability"].to_numpy(), 1e-7, 1.0 - 1e-7)
        log_p = np.log(p)
        neg_log_one_minus_p = -np.log(1.0 - p)

        def loss_func(params):
            a, b, c = params
            p_cal = expit(a * log_p + b * neg_log_one_minus_p + c)
            return log_loss(labels, np.clip(p_cal, 1e-15, 1.0 - 1e-15))

        self.params_ = minimize(
            loss_func,
            [1.0, 1.0, 0.0],
            method="L-BFGS-B",
            bounds=[(1e-4, 10.0), (1e-4, 10.0), (-5.0, 5.0)],
        ).x
        return self

    def predict_proba(self, X):
        p = np.clip(X["meta_probability"].to_numpy(), 1e-7, 1.0 - 1e-7)
        a, b, c = self.params_
        p_cal = expit(a * np.log(p) - b * np.log(1.0 - p) + c)
        p_cal = np.clip(p_cal, 1e-15, 1.0 - 1e-15)
        return np.column_stack((1.0 - p_cal, p_cal))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily. Omit the test read and submission output.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark raw Activity labels and all remaining columns. The original
    # five-fold splitter now evaluates the whole stack.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=make_folds(), split_kwargs={}
    )

    # 3. Train the stack and calibrator on each outer fold's training rows.
    # Unlike the original pooled OOF score, the outer score uses no rows
    # that contributed to the training features or fitted calibration.
    lgb_model = lgb.LGBMClassifier(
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
    cb_model = CatBoostClassifier(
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
    xgb_model = xgb.XGBClassifier(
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

    lgb_p = X.skb.apply(BaseOOF(lgb_model, "lgb"), y=y, no_wrap=True)
    cb_p = X.skb.apply(BaseOOF(cb_model, "cb"), y=y, no_wrap=True)
    xgb_p = X.skb.apply(BaseOOF(xgb_model, "xgb"), y=y, no_wrap=True)
    base_p = lgb_p.skb.concat([cb_p, xgb_p], axis=1)

    # Record the nine meta-features in the original column order.
    eps = 1e-6
    p_lgb = base_p["lgb"].clip(eps, 1.0 - eps)
    p_cb = base_p["cb"].clip(eps, 1.0 - eps)
    p_xgb = base_p["xgb"].clip(eps, 1.0 - eps)
    logit_lgb = p_lgb.skb.apply_func(logit)
    logit_cb = p_cb.skb.apply_func(logit)
    logit_xgb = p_xgb.skb.apply_func(logit)
    geom = (p_lgb * p_cb * p_xgb) ** (1.0 / 3)
    harm = 3 / (1.0 / p_lgb + 1.0 / p_cb + 1.0 / p_xgb)
    arith = (p_lgb + p_cb + p_xgb) / 3.0

    X_meta = base_p.assign(
        logit_lgb=logit_lgb,
        logit_cb=logit_cb,
        logit_xgb=logit_xgb,
        lgb_minus_cb=logit_lgb - logit_cb,
        lgb_minus_xgb=logit_lgb - logit_xgb,
        cb_minus_xgb=logit_cb - logit_xgb,
        logit_geom=geom.clip(eps, 1.0 - eps).skb.apply_func(logit),
        logit_harm=harm.clip(eps, 1.0 - eps).skb.apply_func(logit),
        logit_arith=arith.clip(eps, 1.0 - eps).skb.apply_func(logit),
    )[
        [
            "logit_lgb",
            "logit_cb",
            "logit_xgb",
            "lgb_minus_cb",
            "lgb_minus_xgb",
            "cb_minus_xgb",
            "logit_geom",
            "logit_harm",
            "logit_arith",
        ]
    ]

    meta_p = X_meta.skb.apply(MetaOOF(), y=y, no_wrap=True)
    pred = meta_p.skb.apply(BetaCalibrator(), y=y)

    # 4. Score with the splitter on mark_as_X. The grid reports negative mean
    # fold log loss, using scikit-learn's higher-is-better convention.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
