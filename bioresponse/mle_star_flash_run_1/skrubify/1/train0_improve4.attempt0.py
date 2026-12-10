import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split


def five_folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the current booster's training rows."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y,
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


def make_booster_pipeline(estimator, booster):
    with skrub.config_context(eager_data_ops=False):
        X = skrub.var("features", None).skb.mark_as_X()
        y = skrub.var("target", None).skb.mark_as_y()
        parts = X.skb.apply(GetXY(), y=y, no_wrap=True)
        X_fit = parts["X"]
        y_fit = parts.get("y", y)
        X_val, y_val = parts["X_val"], parts["y_val"]

        if booster == "lightgbm":
            fit_kwargs = {
                "eval_set": [(X_val, y_val)],
                "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
            }
        elif booster == "catboost":
            fit_kwargs = {
                "eval_set": (X_val, y_val),
                "early_stopping_rounds": 50,
                "verbose": False,
            }
        else:
            # XGBoost takes patience in its constructor, not in fit().
            fit_kwargs = {"eval_set": [(X_val, y_val)], "verbose": False}

        prediction = X_fit.skb.apply(estimator, y=y_fit, fit_kwargs=fit_kwargs)
        return prediction.skb.make_pipeline()


class CrossFittedProbability(TransformerMixin, BaseEstimator):
    """Emit OOF probabilities at fit time and the fold-model mean at inference."""

    def __init__(self, estimator, column, booster=None):
        self.estimator = estimator
        self.column = column
        self.booster = booster

    def _positive_probability(self, model, X):
        if self.booster is None:
            return model.predict_proba(X)[:, 1]
        return model.predict_proba({"features": X})[:, 1]

    def _fit_folds(self, X, y, return_oof):
        y = np.asarray(y).ravel()
        self.models_ = []
        oof = np.zeros(len(X)) if return_oof else None

        for train_idx, val_idx in five_folds().split(X, y):
            X_train, y_train = X.iloc[train_idx], y[train_idx]
            estimator = clone(self.estimator)
            if self.booster is None:
                model = estimator.fit(X_train, y_train)
            else:
                model = make_booster_pipeline(estimator, self.booster)
                model.fit({"features": X_train, "target": y_train})
            self.models_.append(model)
            if return_oof:
                oof[val_idx] = self._positive_probability(model, X.iloc[val_idx])

        return oof

    def fit(self, X, y):
        self._fit_folds(X, y, return_oof=False)
        return self

    def fit_transform(self, X, y):
        oof = self._fit_folds(X, y, return_oof=True)
        return pd.DataFrame({self.column: oof}, index=X.index)

    def transform(self, X):
        averaged = np.zeros(len(X))
        for model in self.models_:
            averaged += self._positive_probability(model, X) / len(self.models_)
        return pd.DataFrame({self.column: averaged}, index=X.index)


def apply_calibration(lr_preds, et_preds, params):
    w, temp, clip_low, clip_high = params
    w = np.clip(w, 0.0, 1.0)
    temp = np.maximum(temp, 1e-4)
    clip_low = np.clip(clip_low, 1e-7, 0.2)
    clip_high = np.clip(clip_high, 0.8, 1.0 - 1e-7)

    blended = w * lr_preds + (1.0 - w) * et_preds
    blended_clipped = np.clip(blended, 1e-6, 1.0 - 1e-6)
    scaled_probs = expit(logit(blended_clipped) / temp)
    return np.clip(scaled_probs, clip_low, clip_high)


class JointCalibration(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        lr_preds = X["meta_lr"].to_numpy()
        et_preds = X["meta_et"].to_numpy()

        def objective_fn(params):
            return log_loss(y, apply_calibration(lr_preds, et_preds, params))

        result = minimize(
            objective_fn,
            [0.65, 1.0, 1e-4, 1.0 - 1e-4],
            method="Nelder-Mead",
            options={"maxiter": 600, "xatol": 1e-4},
        )
        self.best_params_ = result.x
        return self

    def predict_proba(self, X):
        p = apply_calibration(
            X["meta_lr"].to_numpy(), X["meta_et"].to_numpy(), self.best_params_
        )
        return np.column_stack((1.0 - p, p))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load data. The test CSV, test-set predictions, and submission are omitted.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and use the original five-fold splitter for scoring.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=five_folds(), split_kwargs={}
    )

    # 3. Fit the original stack inside each outer training fold. Each booster
    #    keeps its 50-round patience, but GetXY reserves a stratified 20% of
    #    its own fit rows instead of early-stopping on its OOF prediction rows.
    p_lgb = X.skb.apply(
        CrossFittedProbability(
            lgb.LGBMClassifier(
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
            ),
            column="p_lgb",
            booster="lightgbm",
        ),
        y=y,
        no_wrap=True,
    )
    p_cb = X.skb.apply(
        CrossFittedProbability(
            CatBoostClassifier(
                iterations=1500,
                learning_rate=0.03,
                depth=6,
                loss_function="Logloss",
                eval_metric="Logloss",
                rsm=0.6,
                l2_leaf_reg=3.0,
                random_seed=42,
                verbose=False,
            ),
            column="p_cb",
            booster="catboost",
        ),
        y=y,
        no_wrap=True,
    )
    p_xgb = X.skb.apply(
        CrossFittedProbability(
            xgb.XGBClassifier(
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
            ),
            column="p_xgb",
            booster="xgboost",
        ),
        y=y,
        no_wrap=True,
    )

    base_probs = p_lgb.skb.concat([p_cb, p_xgb], axis=1)
    eps = 1e-6
    p_mean = base_probs.mean(axis=1).clip(eps, 1.0 - eps)
    entropy = -(
        p_mean * p_mean.skb.apply_func(np.log)
        + (1.0 - p_mean) * (1.0 - p_mean).skb.apply_func(np.log)
    )

    # Like rankdata(p) / len(p), percentile ranks use average ties and are
    # computed separately on the OOF training table and each scored batch.
    meta_features = base_probs.assign(
        logit_lgb=base_probs["p_lgb"].clip(eps, 1.0 - eps).skb.apply_func(logit),
        logit_cb=base_probs["p_cb"].clip(eps, 1.0 - eps).skb.apply_func(logit),
        logit_xgb=base_probs["p_xgb"].clip(eps, 1.0 - eps).skb.apply_func(logit),
        rank_lgb=base_probs["p_lgb"].rank(method="average", pct=True),
        rank_cb=base_probs["p_cb"].rank(method="average", pct=True),
        rank_xgb=base_probs["p_xgb"].rank(method="average", pct=True),
        pred_variance=base_probs.var(axis=1, ddof=0),
        pred_entropy=entropy,
        pred_range=base_probs.max(axis=1) - base_probs.min(axis=1),
        diff_01=(base_probs["p_lgb"] - base_probs["p_cb"]).abs(),
        diff_02=(base_probs["p_lgb"] - base_probs["p_xgb"]).abs(),
        diff_12=(base_probs["p_cb"] - base_probs["p_xgb"]).abs(),
    )[
        [
            "p_lgb", "p_cb", "p_xgb",
            "logit_lgb", "logit_cb", "logit_xgb",
            "rank_lgb", "rank_cb", "rank_xgb",
            "pred_variance", "pred_entropy", "pred_range",
            "diff_01", "diff_02", "diff_12",
        ]
    ]

    meta_lr = meta_features.skb.apply(
        CrossFittedProbability(
            LogisticRegression(C=0.1, penalty="l2", max_iter=1000, random_state=42),
            column="meta_lr",
        ),
        y=y,
        no_wrap=True,
    )
    meta_et = meta_features.skb.apply(
        CrossFittedProbability(
            ExtraTreesClassifier(
                n_estimators=150,
                max_depth=5,
                min_samples_leaf=15,
                random_state=42,
                n_jobs=-1,
            ),
            column="meta_et",
        ),
        y=y,
        no_wrap=True,
    )

    # The original optimized calibration on the same OOF labels it scored.
    # Here calibration sees only the outer training fold's meta-OOF predictions.
    meta_probs = meta_lr.skb.concat([meta_et], axis=1)
    pred = meta_probs.skb.apply(JointCalibration(), y=y)

    # 4. Score untouched outer folds. Grid search averages fold log losses
    #    rather than pooling OOF rows; negate its score to report positive loss.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
