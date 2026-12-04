# Stratum routes a false `skb.if_else` to its true branch

**Status: reproduced end to end.** The corrected Mercedes-Benz `skrubify_improve/1/train1.py` runs on plain skrub and fails under Stratum. The standalone synthetic pipeline below independently reproduces the same routing error. Tested with skrub 0.11.0, stratum-ai 0.0.0.dev2 (uv revision af143eea2723d70f5ff47d3bb0e4d9efa7943a56), NumPy 2.5.1 and scikit-learn 1.8.0. Production plans retain their correct plain-skrub behavior; no Stratum workaround was applied.

## Observed pipeline failure

The failing run is preserved in `/tmp/mercedes-repair/logs/1__train1.py.stratum.log`:

```text
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.
stratum: FAILED (2.0s)
```

The stack frame immediately before sklearn validation is the exposed inner-fold transformer adapter's call to `self.estimator_.fit_transform(X, y)`. Its estimator is `GaussianRandomProjection`. This is a fit-time empty feature matrix, not a missing `GetXY` validation frame at prediction time.

The exposed stack helper `_stack_hstack(..., skip_empty=True)` handles a ColumnTransformer's empty categorical/remainder blocks with nested `skb.if_else`. When an already nonempty result is combined with an empty remainder, its outer condition is false. It should keep the prior nonempty result through the fallback branch. Stratum's false-branch routing can instead choose the empty remainder. The following projection therefore receives zero columns.

## Root cause supported by installed source and a pure-operator probe

Skrub's `IfElse` implementation declares its operands in this order:

```python
_fields = ["condition", "value_if_true", "value_if_false"]
```

Its generator yields the condition and only the selected branch. A false condition therefore yields operand positions 0 and 2. In the installed Stratum source, `optimizer/logical/_ops.py:ImplOp.process` creates a fresh `index = {}` and assigns `k = index.setdefault(id(last_yield), len(index))` in **yield order**, then returns `inputs[k]` to the generator. The second yielded operand receives slot 1 even when it represents the false branch at slot 2. This substitutes the true-branch value.

A probe invoked that pure operator directly, without running a model or cross-validation:

```text
false condition, true branch shape (4,0), false branch shape (4,2)
Stratum ImplOp.process returned (4, 0)
```

The expected result is shape `(4, 2)`. The probe code was:

```python
import numpy as np
import skrub
from skrub._data_ops._data_ops import IfElse
from stratum.optimizer.logical._ops import ImplOp

condition = skrub.as_data_op(False)
empty = skrub.as_data_op(np.empty((4, 0)))
full = skrub.as_data_op(np.arange(8).reshape(4, 2))
op = ImplOp("IfElse", IfElse(
    condition=condition, value_if_true=empty, value_if_false=full
))
op.mode = "fit_transform"
result = op.process([
    False, np.empty((4, 0)), np.arange(8).reshape(4, 2)
])
print(result.shape)
```

This mechanism does not require estimator-key collisions or common-subexpression elimination. No engine code, production helper, or pipeline was changed to accommodate it.

## Minimal standalone end-to-end pipeline

The probe below uses 40 synthetic numeric rows, a false conditional choosing between two columns and zero columns, a one-component Gaussian projection and Ridge. It requires no CSV, GPU, network or Mercedes-Benz helper. The plan retains `import skrub`; the external runner selects Stratum.

Save the complete Python block below as `/tmp/stratum_false_branch.py`, then run these commands sequentially from the repository root:

```bash
.venv/bin/python /tmp/stratum_false_branch.py
.venv/bin/python .agents/skills/verify-skrubify/run_stratum.py /tmp/stratum_false_branch.py
```

Actual sequential-run results:

```text
plain skrub: exit 0, Final Validation Performance: 0.9999884799448338
Stratum: exit 1
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(32, 0)) while a minimum of 1 is required by GaussianRandomProjection.
```

```python
"""Minimal scoring probe for incorrect routing of a false skb.if_else branch.

This file imports plain skrub. Select Stratum with the external runner.
"""

import numpy as np
import pandas as pd
import skrub
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.random_projection import GaussianRandomProjection


with skrub.config_context(eager_data_ops=False):
    values = np.arange(80, dtype=float).reshape(40, 2)
    frame = pd.DataFrame(values, columns=["a", "b"])
    frame["target"] = values[:, 0] + 0.1 * np.sin(values[:, 1])
    data = skrub.var("data", frame)
    y = data["target"].skb.mark_as_y()
    X = data.drop(columns="target").skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )
    matrix = X.to_numpy()
    empty = matrix[:, :0]
    # Width is two, so this must select matrix, never the empty true branch.
    selected = (matrix.shape[1] == 0).skb.if_else(empty, matrix)
    projected = selected.skb.apply(
        GaussianRandomProjection(n_components=1, random_state=42), no_wrap=True
    )
    pred = projected.skb.apply(Ridge(alpha=1.0), y=y, no_wrap=True)


if __name__ == "__main__":
    search = pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring="r2"
    )
    print(search.results_)
    print("Final Validation Performance:", search.results_["mean_test_score"].iloc[0])
```
