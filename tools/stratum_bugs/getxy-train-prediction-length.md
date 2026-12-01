# Train-side `predict` is shorter than the frame it is assigned into

Skrub scores this plan. Stratum raises:

```text
ValueError: Length of values (24) does not match length of index (30)
RuntimeError: [fit_transform] Error processing 'PandasAssignOp_train(assign)': ...
```

24 is 80% of the 30 outer-training rows. The model was applied to `GetXY`'s training slice. The `assign` target is indexed by every outer-training row.

Seen on the raw plan `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_improve4_sol2.py` (2154 values into an index of 2693, the same 80% of the outer training fold). `train0_improve2_sol2.py` hits the same assign during its inner blend.

## Pipeline

```python
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit, train_test_split


class GetXY(TransformerMixin, BaseEstimator):
    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, random_state=0
        )
        return {"X": X_tr, "X_val": X_val, "y": y_tr, "y_val": y_val}

    def transform(self, X):
        return {"X": X, "X_val": X, "y": None, "y_val": None}


class IgnoreX(RegressorMixin, BaseEstimator):
    """fit() reads ``target`` only. predict() reads the frame."""

    def fit(self, X, y, *, target):
        self.mean_ = float(np.mean(np.asarray(target)))
        return self

    def predict(self, X):
        values = np.asarray(X["prediction"], dtype=float).reshape(-1)
        return values * 0.0 + self.mean_


rng = np.random.default_rng(0)
n = 40
df = pd.DataFrame({
    "a": rng.normal(size=n),
    "b": rng.normal(size=n),
    "y": rng.normal(size=n),
})

with skrub.config_context(eager_data_ops=False):
    data = skrub.var("data", df)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.25, random_state=0),
        split_kwargs={},
    )
    parts = X.skb.apply(GetXY(), y=y, no_wrap=True)
    inner = parts["X"].skb.apply(Ridge(), y=parts["y"])
    frame = X[[]].assign(prediction=inner)
    pred = frame.skb.apply(IgnoreX(), y=y, fit_kwargs={"target": y})

if __name__ == "__main__":
    search = pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring="r2"
    )
    print(search.results_)
```

Skrub prints a score (`mean_test_score` about -0.132). Stratum dies in `PandasAssignOp_train`.

```bash
uv run python plan.py
uv run python .agents/skills/verify-skrubify/run_stratum.py plan.py
```

## Cause

On the scored rows, `GetXY.transform` returns the whole frame, so the prediction length matches `X[[]]`. That path is fine on both engines.

During fit, skrub's `eval_mode()` is `"fit"`. The downstream estimator reads `target` and does not need a training-row prediction, so the short slice is never written into the full-length frame.

`unroll_train_test` in `stratum/optimizer/physical/rewrites/_train_test_unrolling.py` does the opposite. `_split_stateful` sees that the fit operator has consumers and calls `_add_prediction`, which retargets every consumer onto a new operator with `mode = "predict"`:

```python
def _add_prediction(fit: PredictorOp) -> PredictorOp:
    fit.mode = "fit"
    predict = _clone(fit)
    predict.inputs = list(fit.inputs)
    ...
    for out in fit.outputs:
        out.inputs = [predict if in_ is fit else in_ for in_ in out.inputs]
    predict.outputs, fit.outputs = fit.outputs, []
    predict.mode = "predict"
```

That predict operator's `X` is `parts["X"]`, 80% of the fold. `PandasAssignOp_train` then assigns those 24 values onto `X[[]]`, which still has all 30 outer-training rows.

## Fix

Do not retarget fit-mode consumers onto that predict operator.

`_add_prediction` should move only consumers that run in predict mode (the test copy, and any node already marked `train = False`). The fit copy keeps its fit-mode output. Skrub never calls `predict` for those consumers: `eval_mode()` is `"fit"`, and a fit that uses `fit_kwargs` does not read the frame.

The test copy already predicts through `GetXY.transform`, which returns one row per scored row, so the scored `assign` stays the same length as its index.

Concretely, in `_add_prediction`, split `fit.outputs` into predict-mode consumers and fit-mode consumers. Rebind only the first group to the new predict operator. Leave the second group on `fit`. The inner `Ridge` is still fit on the 80% slice; that fit is what early stopping needs. The 80% `predict` is not an input of the outer `fit`.
