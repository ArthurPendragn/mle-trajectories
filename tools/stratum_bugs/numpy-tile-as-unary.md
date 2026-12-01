# A NumPy call whose data argument is not first is rewritten as unary

Skrub scores this plan. Stratum raises:

```text
ValueError: all arrays must be same length
RuntimeError: [fit_transform] Error processing 'CallExec_train(from_arrays)': all arrays must be same length
```

`Index.repeat(4)` on the two column levels has length 8. `np.tile(["mean", "std", "diff", "ratio"], n_columns)` should have length 8 as well. Stratum calls `np.tile(2, 2)` instead, which is `array([2, 2])`.

Seen on the raw plan `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve1_sol2.py`. The third level of the group-feature `MultiIndex` is `np.tile(group_kinds, group_mean.shape[1])`.

## Pipeline

```python
import numpy as np
import pandas as pd
import skrub
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import ShuffleSplit


class GroupMean(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = pd.MultiIndex.from_tuples(
            [("c", "a"), ("c", "b")], names=["cat", "num"]
        )
        return self

    def transform(self, X):
        values = {("c", "a"): X["a"], ("c", "b"): X["b"]}
        return pd.DataFrame(values, index=X.index, columns=self.columns_)


def need_index(X, order):
    return X[["a"]]


df = pd.DataFrame({
    "y": range(12),
    "a": range(12),
    "b": range(12, 24),
    "c": ["p", "q"] * 6,
})

with skrub.config_context(eager_data_ops=False):
    data = skrub.var("data", df)
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.25, random_state=0),
        split_kwargs={},
    )
    group_mean = X.skb.apply(GroupMean(), no_wrap=True)
    cols = group_mean.columns
    kinds = ["mean", "std", "diff", "ratio"]
    order = skrub.deferred(pd.MultiIndex.from_arrays)(
        [
            cols.get_level_values("cat").repeat(4),
            cols.get_level_values("num").repeat(4),
            skrub.deferred(np.tile)(kinds, group_mean.shape[1]),
        ],
        names=["cat", "num", "stat"],
    )
    used = X.skb.apply_func(need_index, order)
    pred = used.skb.apply(DummyRegressor(), y=y)

if __name__ == "__main__":
    search = pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring="r2"
    )
    print(search.results_)
```

Skrub prints a score (`mean_test_score` about -0.462). Stratum dies in `MultiIndex.from_arrays`.

```bash
uv run python plan.py
uv run python .agents/skills/verify-skrubify/run_stratum.py plan.py
```

Wrapping `np.tile` in a plain Python function makes stratum agree with skrub. The arguments that reach that wrapper are the list of four names and the integer `2`.

## Cause

`extract_numeric_op` in `stratum/optimizer/logical/_numeric_ops.py` turns every `CallOp` whose function lives in the `numpy` module into a unary `NumericOp`:

```python
elif (getattr(op.func, "__module__", None) == "numpy"
      and op.func not in _BINARY_NUMPY_FUNCS):
    new_op = make_unary_numeric_op(op)
```

```python
def make_unary_numeric_op(op: CallOp) -> NumericOp:
    remaining_args = op.args[1:]
    return NumericOp(..., args=remaining_args, inputs=op.inputs, ...)
```

`NumericOp.process` then calls `func(inputs[0], *remaining_args)`. That assumes argument 0 is the data array and is `inputs[0]`.

For `np.tile(kinds, group_mean.shape[1])` argument 0 is the Python list `kinds`. The only graph input is `shape[1]`, whose value is `2`. The rewrite drops `kinds`, keeps the `OperandRef` as the remaining argument, and calls `np.tile(2, 2)`.

`CallOp` already executes this correctly: `CallExec.process` resolves the recorded arguments in order. The unary rewrite is what changes the call.

## Fix

Do not rewrite a NumPy call as unary unless its first argument is the graph input.

```python
elif isinstance(op, CallOp):
    if op.func in _UNARY_NUMPY_FUNCS and _data_first(op):
        new_op = make_unary_numeric_op(op)
    elif op.func in _NUMPY_BINARY_MAP:
        new_op = make_binary_numeric_op(op, _NUMPY_BINARY_MAP[op.func])
    elif (getattr(op.func, "__module__", None) == "numpy"
          and op.func not in _BINARY_NUMPY_FUNCS
          and _data_first(op)):
        new_op = make_unary_numeric_op(op)


def _data_first(op: CallOp) -> bool:
    return bool(op.args) and isinstance(op.args[0], OperandRef)
```

`np.log(x)` and `np.sum(x, axis=0)` still become numeric ops. `np.tile(constant, data)` stays a `CallOp`, so `from_arrays` receives three length-8 sequences.

The same guard belongs on the known unary map. A call such as `np.sum(constant, data_op)` has the same shape as `np.tile` and would otherwise take the same path.
