# Graph visibility evidence

Build-only `pred.skb.describe_steps()` survey; no score is inferred from this check.

| Branch 1 plan | StackingRegressor nodes | Explicit RobustScaler nodes | Explicit PCA nodes |
| --- | ---: | ---: | ---: |
| `ablation_0.py` | 6 | 0 | 0 |
| `ablation_1.py` | 4 | 0 | 0 |
| `ablation_2.py` | 4 | 0 | 0 |
| `ablation_3.py` | 4 | 0 | 0 |
| `init_code_1.py` | 0 | 0 | 1 |
| `init_code_2.py` | 0 | 0 | 0 |
| `init_code_3.py` | 0 | 0 | 0 |
| `init_code_4.py` | 1 | 0 | 0 |
| `train0.py` | 1 | 0 | 0 |
| `train0_0.py` | 1 | 0 | 0 |
| `train0_1.py` | 1 | 0 | 0 |
| `train0_3.py` | 1 | 0 | 1 |
| `train0_improve0.py` | 1 | 0 | 0 |
| `train0_improve1.py` | 1 | 0 | 0 |
| `train0_improve2.py` | 1 | 0 | 0 |
| `train0_improve3.py` | 1 | 0 | 0 |
| `train0_improve4.py` | 1 | 0 | 0 |
| `train1.py` | 1 | 0 | 0 |
| `train1_improve0.py` | 1 | 0 | 0 |
| `train1_improve1.py` | 1 | 0 | 0 |
| `train1_improve2.py` | 1 | 0 | 0 |
| `train1_improve3.py` | 1 | 0 | 0 |
| `train1_improve4.py` | 1 | 0 | 0 |

`train0_3` has an explicit PCA node only for its separate reference branch; the stack’s preprocessing remains hidden.

## Example: train1.py

```text
Value str
Call 'read_csv' -> _1
CallMethod 'drop'
X -> _3
CallMethod 'select_dtypes'
CallMethod 'astype'
Apply OptionalOrdinalEncoder
Load _3 (X)
CallMethod 'select_dtypes'
Concat: 2 tables
Load _3 (X)
GetAttr 'columns'
CallMethod 'reindex'
CallMethod 'astype'
Load _1 (Call 'read_csv')
GetItem 'y'
Apply StackingRegressor
```
