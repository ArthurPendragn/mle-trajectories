# `if_else` returns the true branch when the condition is false

Skrub scores this plan. Stratum raises:

```text
ValueError: Found array with 1 feature(s) (shape=(16, 1)) while a minimum of 2 is required by TruncatedSVD.
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': ...
```

Seen on the raw plans `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_sol2.py` and `train3_improve2_sol2.py`. Both write an empty one-column frame on the true side of `shape[1] == 0` and the real frame on the false side. The condition is false. Stratum still feeds the one-column frame to `TruncatedSVD`.

## Pipeline

```python
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import ShuffleSplit


class AsFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.svd_ = TruncatedSVD(n_components=2, random_state=0).fit(X)
        return self

    def transform(self, X):
        values = self.svd_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=["s0", "s1"])


class OnFeatures(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.mean_ = float(np.mean(np.asarray(y)))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


df = pd.DataFrame({"y": range(20), **{f"x{i}": range(i, i + 20) for i in range(4)}})

with skrub.config_context(eager_data_ops=False):
    data = skrub.var("data", df)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=0),
        split_kwargs={},
    )
    # False: X has 4 columns. The taken branch is X, not the one-column frame.
    Z = (X.shape[1] == 0).skb.if_else(X.iloc[:, :0].assign(_zero=0.0), X)
    features = Z.skb.apply(AsFeatures(), no_wrap=True)
    pred = features.skb.apply(OnFeatures(), y=y)

if __name__ == "__main__":
    search = pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring="r2"
    )
    print(search.results_)
```

Skrub prints a score (`mean_test_score` about -0.113). Stratum dies in `TruncatedSVD.fit` on the `_zero` column.

```bash
uv run python plan.py
uv run python .agents/skills/verify-skrubify/run_stratum.py plan.py
```

## Cause

`IfElse.eval` yields the condition, then only the taken branch. Skrub therefore never reads the other branch.

`ImplOp.process` in `stratum/optimizer/logical/_ops.py` numbers those yields itself:

```python
k = index.setdefault(id(last_yield), len(index))
last_yield = inputs[k]
```

The input list is not in yield order. `_operand_index_from_impl` walks `_fields`, which for `IfElse` is `condition`, `value_if_true`, `value_if_false`, so the slots are 0, 1, 2.

When the condition is false the second yield is `value_if_false`, and `len(index)` is 1, so the executor reads `inputs[1]`, the true branch. A true condition happens to work, because the second yield really is slot 1.

## Fix

Resolve each yielded `DataOp` with `self.operand_index`, the same map the converter used to order `inputs`.

```python
def process(self, inputs: list):
    impl = self.skrub_impl
    if hasattr(impl, "eval"):
        index = self.operand_index
        last_yield = None
        gen = impl.eval(mode=self.mode, environment={})
        while True:
            try:
                last_yield = gen.send(last_yield)
            except StopIteration as e:
                return e.value
            if isinstance(last_yield, DataOp):
                last_yield = inputs[index[id(last_yield)]]
    else:
        ns = self.replace_fields_with_values(inputs)
        return impl.compute(ns, self.mode, {})
```

After this, `shape[1] == 0` selects `X` and `TruncatedSVD` sees the four columns. The same change covers every other impl that yields one of several field `DataOp`s and skips the rest.
