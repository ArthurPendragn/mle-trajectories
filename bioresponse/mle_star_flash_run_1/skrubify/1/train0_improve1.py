import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split


N_SPLITS = 5
SEED = 42
EPS = 1e-15


class GetXY(TransformerMixin, BaseEstimator):
    """Reserve an early-stopping set from the rows supplied to this fit."""

    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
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


class OOFProbabilities(TransformerMixin, BaseEstimator):
    """Give the meta-learner OOF training features and held-out probabilities."""

    @staticmethod
    def _fit_boosters(X, y):
        inputs = {"booster_X": X, "booster_y": y}
        learners = {}
        for name, plan in BASE_PLANS.items():
            learner = plan.skb.make_learner(fitted=False)
            learner.fit(inputs)
            learners[name] = learner
        return learners

    @staticmethod
    def _positive_probabilities(learner, X):
        probabilities = learner.predict_proba({"booster_X": X})
        # The original stored positive-class probabilities in float64 OOF
        # arrays before clipping and taking logits.
        return np.asarray(probabilities, dtype=np.float64)[:, 1]

    def fit(self, X, y):
        self.learners_ = self._fit_boosters(X, y)
        return self

    def fit_transform(self, X, y):
        # This is the stacker's inner cross-fitting loop, not the scoring
        # loop. Its indices refer only to the current outer training fold.
        inner_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof = {name: np.empty(len(X), dtype=np.float64) for name in BASE_PLANS}
        for train_idx, val_idx in inner_cv.split(X, y):
            learners = self._fit_boosters(X.iloc[train_idx], y.iloc[train_idx])
            X_val = X.iloc[val_idx]
            for name, learner in learners.items():
                oof[name][val_idx] = self._positive_probabilities(learner, X_val)

        self.fit(X, y)
        return pd.DataFrame(oof, index=X.index)

    def transform(self, X):
        # As in the original validation path, each scored row gets one
        # prediction per booster, not the submission-time fold average.
        return pd.DataFrame(
            {
                name: self._positive_probabilities(learner, X)
                for name, learner in self.learners_.items()
            },
            index=X.index,
        )


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record the training read. Omit test-set prediction and
    #    submission output because neither contributes to the score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep all other columns.
    y = data["Activity"].skb.mark_as_y()
    X = data.drop(columns=["Activity"]).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )

    # 3. Build the booster subplans and stack their positive-class probabilities.
    #    The subplans are fitted directly by the stacker; only the outer plan
    #    is grid-searched. The original early-stopped on its validation rows.
    #    Instead, reserve a stratified 20% of each booster's own training rows,
    #    preserving the 50-round patience and 1,500-round limit.
    booster_X = skrub.var("booster_X", None).skb.mark_as_X(
        cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED),
        split_kwargs={},
    )
    booster_y = skrub.var("booster_y", None).skb.mark_as_y()
    X_y = booster_X.skb.apply(
        GetXY(test_size=1 / N_SPLITS, random_state=SEED),
        y=booster_y,
        no_wrap=True,
    )
    X_fit = X_y["X"]
    y_fit = X_y.get("y", booster_y)
    X_val, y_val = X_y["X_val"], X_y["y_val"]

    BASE_PLANS = {
        "lgb": X_fit.skb.apply(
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
            y=y_fit,
            fit_kwargs={
                "eval_set": [(X_val, y_val)],
                "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
            },
        ),
        "cb": X_fit.skb.apply(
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
            y=y_fit,
            fit_kwargs={
                "eval_set": (X_val, y_val),
                "early_stopping_rounds": 50,
                "verbose": False,
            },
        ),
        "xgb": X_fit.skb.apply(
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
            y=y_fit,
            fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
        ),
    }

    probabilities = X.skb.apply(OOFProbabilities(), y=y, no_wrap=True)
    logits = probabilities.assign(
        lgb=probabilities["lgb"].clip(EPS, 1.0 - EPS).skb.apply_func(logit),
        cb=probabilities["cb"].clip(EPS, 1.0 - EPS).skb.apply_func(logit),
        xgb=probabilities["xgb"].clip(EPS, 1.0 - EPS).skb.apply_func(logit),
    )[["lgb", "cb", "xgb"]]
    pred = logits.skb.apply(
        LogisticRegression(C=1.0, max_iter=1000, random_state=42), y=y
    )

    # 4. Score mean held-out log loss. The original scored the meta-learner
    #    on the same pooled OOF rows it fitted on. Here the outer CV holds
    #    scored rows out of both booster and meta-learner fitting.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
