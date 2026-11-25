import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


with skrub.config_context(eager_data_ops=False):
    # 1. Load data with a recorded CSV read.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 holdout.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preserve object-only selection and string casting. Fit the ordinal
    # encoder on the training rows rather than the full table to avoid leakage.
    categorical = X.select_dtypes(include=["object"])
    other = X.drop(columns=categorical.columns)

    # ColumnTransformer skips the encoder when there are no object columns.
    encoder = ColumnTransformer(
        [
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                ),
                slice(None),
            )
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    encoded = categorical.astype(str).skb.apply(encoder, no_wrap=True)
    combined = skrub.deferred(pd.concat)([other, encoded], axis=1)
    features = combined[X.columns].astype(np.float32)

    # Keep the stacking CV and ElasticNetCV internal to the estimator.
    model = StackingRegressor(
        estimators=[
            (
                "lgb",
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbose=-1,
                ),
            ),
            (
                "xgb",
                xgb.XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbosity=0,
                ),
            ),
            (
                "krr",
                make_pipeline(
                    RobustScaler(),
                    KernelRidge(
                        alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                    ),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9],
                        cv=5,
                        random_state=42,
                    ),
                ),
            ),
        ],
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )
    pred = features.skb.apply(model, y=y)

    # 4. Score R² on the single holdout declared on mark_as_X.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
