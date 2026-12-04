# Branch 1 baseline, train0, train1 and ablation review

Static audit of **23** source/conversion pairs. Every assigned source and plan was read in full. Originals and raw converter outputs are unchanged. Runtime evidence from the serial checks is attached in each pipeline section.

**Static result: 21 REJECT; 2 pass static review; see completed runtime evidence below.** Twenty plans contain independent preprocessing hidden inside one native `StackingRegressor` DataOps node; `init_code_1.py` additionally retains a scored-batch dummy-encoding leak, and the same leak is present in `train0_3.py`. `init_code_2.py` and `init_code_3.py` have no static defect found. Two already-rejected stack plans also add a categorical missing-value treatment that differs from the original under installed pandas 3 (M1).

## Cross-file findings

### G1 — preprocessing remains inside the stack

A native ensemble can be a model node, but fitting an unchanged nested sklearn `Pipeline` does not expose its independent feature transformations. `pred.skb.describe_steps()` for `1/train1.py` was inspected without training and contains `Apply OptionalOrdinalEncoder`, followed by `Apply StackingRegressor`; it has **no PCA, ICA, SVD, random projection, RobustScaler, or base-model nodes**. These operations remain inside the Python estimator. This violates this review's explicit graph visibility requirement, regardless of statistical faithfulness or score agreement. The same source structure appears in the other 19 assigned stack plans; each section cites its own construction. A complete build-only graph survey of all 23 assigned plans confirms that none of the 20 stack plans exposes a RobustScaler node. Every nested decomposition stack has zero PCA nodes for its stack branch; train0_3 exposes only the independent reference branch's PCA node. Graph texts are preserved in `graph_evidence.md`. All builds succeeded without reading the data or fitting models.

Correction: expose the stack's fixed inner five-fold OOF branches as recorded split, preprocessing and model nodes; expose separate full-training branches used for held-out inference; fit the same meta-estimator on the same OOF matrix and keep passthrough/feature order. A preprocessor must still be refitted separately within each inner training fold. Hoisting it once outside the stack would change training semantics. `ElasticNetCV`, `LassoCV`, and `RidgeCV` remain legitimate model estimators; their internal hyperparameter fitting is not itself a preprocessing wrapper defect.

### L1 — independently dummy-encoding the scored batch leaks its vocabulary/baseline

`SplitwiseDummies.transform` in `init_code_1.py`, and `pd.get_dummies` before `AlignDummyColumns` in `train0_3.py`, derive the encoded categories and dropped first level from the scored rows. Reindexing to training columns freezes the schema but does not freeze the mapping. This is the source's remaining encoder leak under the skill's explicit encoder-on-scored-rows rule.

A checked counterexample uses training values `a,b,c` and scoring values `b,c`. Training creates `cat_b,cat_c`; scoring the `b` row gives `[0,0]`. Including an unrelated `a` row in the scored batch changes the same `b` row to `[1,0]`. Fix by fitting categories and the dropped baseline on training rows and using that stored mapping at inference, preserving training dummy order and unknown-level alignment. This is an allowed leakage fix; it intentionally stops reproducing the source's batch-dependent validation encoding.

### M1 — added literal-null encoding changes the source under pandas 3

Two plans add `fillna("nan")` before the source's `astype(str)` categorical conversion: `train0_3.py` and `train0_improve2.py`. On the installed pandas 3.0.2, `astype(str)` preserves missing values for both CSV-inferred string columns and object columns. A read-only check on `["a", np.nan, "nan", "z"]` gives source values `["a", NaN, "nan", "z"]`, but the plan gives `["a", "nan", "nan", "z"]`. The plan merges the missing value with a real literal `"nan"` category, changing the ordinal encoder's treatment. Comments claiming this always reproduces source semantics assume legacy pandas behavior, which is not the environment used for this review. This is an unapproved preprocessing change, independent of G1 and L1; it is not a leakage repair. The current categorical input has no missing values, so no current-data score effect is claimed. Remove only the added null fills when creating improved counterparts, retaining the source cast and intended fold-local vocabulary repair.

### Constructor and split audit

The model/decomposition constructor keyword lists were compared with an AST audit after normalizing clone-only CatBoost subclasses. No changed learned-model hyperparameter was found. The only constructor-list differences were: CatBoost's categorical features and stopping patience passed through `fit_kwargs` in `init_code_3.py`; a redundant, unused RobustScaler construction omitted from an ablation builder; and a CatBoost clone method. All outer holdouts are the same unstratified `test_size=0.2, random_state=42` split. The conversion uses one `ShuffleSplit` on `mark_as_X`, marks raw `y`, and scores `r2`. Ablations enumerate the exact source configurations in one `choose_from`; there is no invented cross-product.

## 1/ablation_0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py`

### Replica and same computation

Exactly six source stacks: Baseline (All Estimators), Without lgb, Without xgb, Without cb, Without krr, Without enet. Five base learners are the train0 set and the meta learner is RidgeCV([.1,1,10]), cv5; all model settings retained.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`82:85:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py`

```python
82:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
83:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
84:         split_kwargs={},
85:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_0.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`91:107:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py`

```python
91:     categorical = X.select_dtypes(include=["object"])
92:     categorical_text = categorical.astype(str).astype(object)
93:     prepared = skrub.deferred(pd.concat)(
94:         [X.drop(columns=categorical.columns), categorical_text], axis=1
95:     )
96:     # Fit the ordinal vocabulary on training rows only; the original fit it
97:     # before the holdout split. Restore the original feature order.
98:     encoded = prepared.skb.apply(
99:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
100:         cols=s.has_dtype(np.dtype("object")),
101:     )
102:     features = encoded[X.columns].astype(np.float32)
103: 
104:     # Keep the stack's internal five-fold CV and score exactly the baseline
105:     # and the five leave-one-estimator-out ablations.
106:     base = get_base_estimators()
107:     variants = {
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`52:52:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py`

```python
52:             RobustScaler(),
```

Source stack scope preserved:

`82:88:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_0.py`

```python
82:     stacking_reg = StackingRegressor(
83:         estimators=estimators,
84:         final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
85:         cv=5,
86:         n_jobs=-1,
87:         passthrough=False,
88:     )
```

Plan stack node:

`63:72:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py`

```python
63:     return StackingRegressor(
64:         estimators=[
65:             (name, estimator)
66:             for name, estimator in base_estimators.items()
67:             if name != omit
68:         ],
69:         final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
70:         cv=5,
71:         n_jobs=-1,
72:         passthrough=False,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651746005531776, 0.664484184275017, 0.6634430489881822, 0.6629498607392111, 0.6628473175355285, 0.6628298571798705] [pass]
original score(s): [0.66519, 0.66309, 0.6645, 0.66341, 0.66287, 0.66286] [pass]
stratum score (best): [0.6651746005531776] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Baseline | 0.66517460055317756 | 0.66519 | -0.00001540 |
| Without xgb | 0.66448418427501699 | 0.66450 | -0.00001582 |
| Without cb | 0.66344304898818218 | 0.66341 | +0.00003305 |
| Without lgb | 0.66294986073921114 | 0.66309 | -0.00014014 |
| Without krr | 0.6628473175355285 | 0.66287 | -0.00002268 |
| Without enet | 0.66282985717987053 | 0.66286 | -0.00003014 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Baseline (All Estimato… ┆ 0.665175 │
│ variant:Without xgb             ┆ 0.664484 │
│ variant:Without cb              ┆ 0.663443 │
│ variant:Without lgb             ┆ 0.66295  │
│ variant:Without krr             ┆ 0.662847 │
│ variant:Without enet            ┆ 0.66283  │
```

All 6 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/ablation_1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py`

### Replica and same computation

Exactly four source configurations: full decomposition/OHE/positive-Lasso baseline; no decomposition; Ridge meta replacing positive Lasso; no OHE in linear preprocessing. Decomposition width8 and model/scaler settings match; no cross-product. Source prints scores twice plus deltas; conversion drops only duplicate/summary printing.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`200:203:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py`

```python
200:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
201:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
202:         split_kwargs={},
203:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_1.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`208:219:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py`

```python
208:     object_cols = X.select_dtypes(include=["object"])
209:     encoded = object_cols.astype(str).skb.apply(
210:         OptionalOrdinalEncoder(), no_wrap=True, unsupervised=True
211:     )
212:     features = (
213:         X.drop(columns=object_cols.columns)
214:         .skb.concat([encoded], axis=1)
215:         .reindex(columns=X.columns)
216:         .astype(np.float32)
217:     )
218: 
219:     variants = {
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`72:80:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py`

```python
72:         decomp_union = FeatureUnion(
73:             [
74:                 ("identity", Pipeline([("passthrough", "passthrough")])),
75:                 ("pca", PCA(n_components=8, random_state=42)),
76:                 ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
77:                 ("ica", FastICA(n_components=8, random_state=42, max_iter=1000)),
78:                 ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
79:             ]
80:         )
```

Source stack scope preserved:

`199:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_1.py`

```python
199:     return StackingRegressor(
200:         estimators=estimators,
201:         final_estimator=meta_learner,
202:         cv=5,
203:         n_jobs=-1,
204:         passthrough=False,
205:     )
```

Plan stack node:

`185:191:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py`

```python
185:     return StackingRegressor(
186:         estimators=estimators,
187:         final_estimator=meta_learner,
188:         cv=5,
189:         n_jobs=-1,
190:         passthrough=False,
191:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6688667002089561, 0.6650991985381207, 0.6650991985381207, 0.6634231289924707] [pass]
original score(s): [0.66625, 0.66347, 0.66968, 0.66625] [pass]
stratum score (best): [0.6688667002089561] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Ablation 2 | 0.66886670020895611 | 0.66968 | -0.00081330 |
| Baseline | 0.66509919853812072 | 0.66625 | -0.00115080 |
| Ablation 3 | 0.66509919853812072 | 0.66625 | -0.00115080 |
| Ablation 1 | 0.66342312899247069 | 0.66347 | -0.00004687 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Ablation 2 (Meta-Learn… ┆ 0.668867 │
│ variant:Ablation 3 (Without On… ┆ 0.665099 │
│ variant:Full Baseline (Decomp … ┆ 0.665099 │
│ variant:Ablation 1 (Without De… ┆ 0.663423 │
```

All 4 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/ablation_2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py`

### Replica and same computation

Exactly four source configurations: baseline, trees without decomposition, meta passthrough=True, StandardScaler replacing RobustScaler in linear branches. Five decomposition families retain 10 components, BayesianRidge priors and RidgeCV(logspace(-1,4,30),cv5) retained. No cross-product.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`202:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py`

```python
202:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
203:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
204:         split_kwargs={},
205:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`35:39:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_2.py`

```python
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown="use_encoded_value", unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`211:231:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py`

```python
211:     object_strings = X.select_dtypes(include=["object"]).astype(str).astype(object)
212:     non_object = X.select_dtypes(exclude=["object"])
213:     encoding_input = skrub.deferred(pd.concat)([object_strings, non_object], axis=1)
214: 
215:     # ColumnTransformer skips the encoder when no object columns are present.
216:     upstream_encoder = ColumnTransformer(
217:         [
218:             (
219:                 "ordinal",
220:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
221:                 make_column_selector(dtype_include=["object"]),
222:             )
223:         ],
224:         remainder="passthrough",
225:         verbose_feature_names_out=False,
226:     ).set_output(transform="pandas")
227: 
228:     encoded = encoding_input.skb.apply(upstream_encoder, no_wrap=True)
229:     features = encoded.reindex(columns=X.columns).astype(np.float32)
230: 
231:     variants = {
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`31:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py`

```python
31:     return FeatureUnion(
32:         [
33:             ("identity", FunctionTransformer()),
34:             ("pca", PCA(n_components=10, random_state=42)),
35:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
36:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
37:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
38:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
39:         ]
40:     )
```

Source stack scope preserved:

`222:228:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_2.py`

```python
222:     stacking_reg = StackingRegressor(
223:         estimators=estimators,
224:         final_estimator=meta_learner,
225:         cv=5,
226:         n_jobs=-1,
227:         passthrough=passthrough_meta,
228:     )
```

Plan stack node:

`187:193:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py`

```python
187:     return StackingRegressor(
188:         estimators=estimators,
189:         final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
190:         cv=5,
191:         n_jobs=-1,
192:         passthrough=passthrough_meta,
193:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6677738527812946, 0.6667488946477593, 0.6666009870793805, 0.6458877269234393] [pass]
original score(s): [0.66919, 0.66658, 0.64734, 0.66861] [pass]
stratum score (best): [0.6677738527812946] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Baseline | 0.66777385278129464 | 0.66919 | -0.00141615 |
| Ablation 3 | 0.66674889464775933 | 0.66861 | -0.00186111 |
| Ablation 1 | 0.66660098707938054 | 0.66658 | +0.00002099 |
| Ablation 2 | 0.64588772692343932 | 0.64734 | -0.00145227 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Baseline                ┆ 0.667774 │
│ variant:Linear Preprocessor St… ┆ 0.666749 │
│ variant:Tree Models without De… ┆ 0.666601 │
│ variant:Meta-Learner Passthrou… ┆ 0.645888 │
```

All 4 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/ablation_3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py`

### Replica and same computation

Exactly four source configurations: hybrid+all decompositions(10); hybrid without random projections; tree-only LGB/XGB/CB; hybrid+all decompositions(4). ICA tol=.001,max_iter1000 and random-state42 retained. Meta RidgeCV(logspace(-1,4,30),cv5); no cross-product.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`179:182:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py`

```python
179:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
180:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
181:         split_kwargs={},
182:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`26:30:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_3.py`

```python
26: if cat_cols:
27:     encoder = OrdinalEncoder(
28:         handle_unknown='use_encoded_value', unknown_value=-1
29:     )
30:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`188:197:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py`

```python
188:     categorical = X.select_dtypes(include=["object"]).astype(str).astype(object)
189:     other = X.select_dtypes(exclude=["object"])
190:     combined = other.skb.concat([categorical], axis=1)
191:     encoded = combined.skb.apply(
192:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
193:         cols=s.has_dtype(np.dtype("object")),
194:     )
195:     features = encoded[X.columns].astype(np.float32)
196: 
197:     variants = {
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`57:57:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py`

```python
57:     return FeatureUnion(transformers)
```

Source stack scope preserved:

`217:223:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_3.py`

```python
217:     stacking_reg = StackingRegressor(
218:         estimators=estimators,
219:         final_estimator=meta_learner,
220:         cv=5,
221:         n_jobs=-1,
222:         passthrough=False,
223:     )
```

Plan stack node:

`163:169:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py`

```python
163:     return StackingRegressor(
164:         estimators=estimators,
165:         final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
166:         cv=5,
167:         n_jobs=-1,
168:         passthrough=False,
169:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6687317915725784, 0.6680908300876814, 0.6674886003370878, 0.6660934997221429] [pass]
original score(s): [0.67033, 0.67094, 0.66771, 0.66605] [pass]
stratum score (best): [0.6687317915725784] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Baseline | 0.66873179157257845 | 0.67033 | -0.00159821 |
| Ablation 3 | 0.66809083008768144 | 0.66605 | +0.00204083 |
| Ablation 1 | 0.66748860033708779 | 0.67094 | -0.00345140 |
| Ablation 2 | 0.66609349972214293 | 0.66771 | -0.00161650 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Baseline (Full Ensembl… ┆ 0.668732 │
│ variant:Ablation 3 (Low Decomp… ┆ 0.668091 │
│ variant:Ablation 1 (Without Ra… ┆ 0.667489 │
│ variant:Ablation 2 (Tree Model… ┆ 0.666093 │
```

All 4 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/init_code_1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py`

### Replica and same computation

Splitwise drop-first dummy features followed by raw/PCA(10)/ICA(10,max_iter=1000,tol=1e-3)/SVD(10), all cast to float32 before XGBRegressor. XGB: 1000 rounds, lr=.005, depth=4, subsample=.8, colsample=.7, alpha=lambda=1, seed42, rmse, patience50.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`58:61:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py`

```python
58:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
59:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
60:         split_kwargs={},
61:     )
```
### Differences — leak still in the plan

**L1: the source's scored-batch dummy encoder remains.** The stored training column list does not freeze the dropped validation category. Validation category membership changes existing rows' feature values.

Original:

`23:24:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_1.py`

```python
23: X_tr_enc = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
24: X_val_enc = pd.get_dummies(X_val, columns=cat_cols, drop_first=True).reindex(columns=X_tr_enc.columns, fill_value=0)
```

Plan:

`10:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py`

```python
10: class SplitwiseDummies(TransformerMixin, BaseEstimator):
11:     """Encode each split independently, then align it to the training schema."""
12: 
13:     def _encode(self, X):
14:         return pd.get_dummies(X, columns=self.cat_cols_, drop_first=True)
15: 
16:     def fit(self, X, y=None):
17:         self.fit_transform(X, y)
18:         return self
19: 
20:     def fit_transform(self, X, y=None):
21:         self.cat_cols_ = X.select_dtypes(include=["object"]).columns.tolist()
22:         encoded = self._encode(X)
23:         self.encoded_columns_ = encoded.columns
24:         return encoded
25: 
26:     def transform(self, X):
27:         # Preserve the original behavior: drop the first level present in this
28:         # split, even if it is not the level dropped in the training split.
29:         return self._encode(X).reindex(columns=self.encoded_columns_, fill_value=0)
```

Proposed correction L1: fit category vocabulary and drop-first baseline solely on training rows, transform scored rows with that frozen encoding, and preserve original training dummy ordering. Keep PCA/ICA/SVD and XGB hyperparameters unchanged. This is an allowed leak fix and requires a new `skrubify_improve/1/init_code_1.py`, leaving the converter output unchanged.

**Allowed leak fix — early stopping (separate from residual L1).** Source reference XGB uses the outer scored holdout for stopping. Plan keeps 1000 rounds, .005 learning rate and patience50, and draws stopping rows using GetXY from the outer training rows after feature fitting. This fixes target-based stopping leakage; it does not fix L1.

`39:56:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_1.py`

```python
39: # Initialize and train XGBoost Regressor
40: model = xgb.XGBRegressor(
41:     n_estimators=1000,
42:     learning_rate=0.005,
43:     max_depth=4,
44:     subsample=0.8,
45:     colsample_bytree=0.7,
46:     reg_alpha=1.0,
47:     reg_lambda=1.0,
48:     random_state=42,
49:     early_stopping_rounds=50,
50:     eval_metric='rmse'
51: )
52: 
53: model.fit(
54:     X_tr_final,
55:     y_train,
56:     eval_set=[(X_val_final, y_val)],
```
`87:110:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py`

```python
87:     fit_parts = design.skb.apply(
88:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
89:     )
90:     X_fit = fit_parts["X"]
91:     y_fit = fit_parts.get("y", y)
92:     X_val, y_val = fit_parts["X_val"], fit_parts["y_val"]
93: 
94:     model = xgb.XGBRegressor(
95:         n_estimators=1000,
96:         learning_rate=0.005,
97:         max_depth=4,
98:         subsample=0.8,
99:         colsample_bytree=0.7,
100:         reg_alpha=1.0,
101:         reg_lambda=1.0,
102:         random_state=42,
103:         early_stopping_rounds=50,
104:         eval_metric="rmse",
105:     )
106:     pred = X_fit.skb.apply(
107:         model,
108:         y=y_fit,
109:         fit_kwargs={"eval_set": [(X_val, y_val)], "verbose": False},
110:     )
```
### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6525346756108968] [pass]
original score(s): [0.642517865934789] [pass]
stratum score (best): [0.6525346756108968] [pass]
comparison: 0.6525346756108968 vs 0.642517865934789  delta +0.0100168  (DIFFERENT)
```

Raw R² delta (skrub minus original): `+0.010016809676107852`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for L1 (remaining scored-batch encoder leak). Numerical agreement cannot override these contract defects.

## 1/init_code_2.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py`

### Replica and same computation

Native categorical LightGBM: 1500 rounds, lr=.01, depth4/leaves15, subsample=.7, colsample=.6, alpha2/lambda5, min_child_samples20, seed42, verbose=-1. Object categorical levels are fitted on outer-training rows.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`47:50:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py`

```python
47:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
48:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
49:         split_kwargs={},
50:     )
```
### Differences and leakage

**Allowed leak fixes — categorical vocabulary and early stopping.** Source `astype("category")` learns category levels before splitting; plan stores dtypes from outer-training rows only. Source stops on scored holdout; plan keeps patience50/1500 estimators and carves 20% from outer-training rows using GetXY. No scored row is used to fit categories or stop boosting.

Original category mapping:

`13:16:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_2.py`

```python
13: # Identify categorical features and convert to category dtype
14: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
15: for col in cat_cols:
16:     X[col] = X[col].astype('category')
```

Plan mapping:

`8:17:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py`

```python
8: class ObjectToCategory(TransformerMixin, BaseEstimator):
9:     """Learn category levels for object columns and preserve feature order."""
10: 
11:     def fit(self, X, y=None):
12:         self.category_dtypes_ = (
13:             X.select_dtypes(include=["object"]).astype("category").dtypes.to_dict()
14:         )
15:         return self
16: 
17:     def transform(self, X):
```

Original stopping:

`38:44:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_2.py`

```python
38: # Fit model with early stopping
39: model.fit(
40:     X_train,
41:     y_train,
42:     eval_set=[(X_val, y_val)],
43:     callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
44: )
```

Plan stopping:

`56:86:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py`

```python
56:     #    The original used the scored holdout for early stopping. Keep the
57:     #    20% fraction and 50-round patience, but draw the eval set from the
58:     #    outer training rows so the scored holdout does not guide training.
59:     split = features.skb.apply(
60:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
61:     )
62:     X_fit = split["X"]
63:     y_fit = split.get("y", y)
64:     X_val, y_val = split["X_val"], split["y_val"]
65: 
66:     model = lgb.LGBMRegressor(
67:         n_estimators=1500,
68:         learning_rate=0.01,
69:         max_depth=4,
70:         num_leaves=15,
71:         subsample=0.7,
72:         colsample_bytree=0.6,
73:         reg_alpha=2.0,
74:         reg_lambda=5.0,
75:         min_child_samples=20,
76:         random_state=42,
77:         verbose=-1,
78:     )
79:     pred = X_fit.skb.apply(
80:         model,
81:         y=y_fit,
82:         fit_kwargs={
83:             "eval_set": [(X_val, y_val)],
84:             "callbacks": [lgb.early_stopping(stopping_rounds=50, verbose=False)],
85:         },
86:     )
```
### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6478974125903656] [pass]
original score(s): [0.6474617249089711] [pass]
stratum score (best): [0.6478974125903656] [pass]
comparison: 0.6478974125903656 vs 0.6474617249089711  delta +0.000435688  (close)
```

Raw R² delta (skrub minus original): `+0.00043568768139445879`. 
The source/plan differences identified above are permitted fold-local preprocessing and/or scored-set early-stopping repairs. Those changes explain why matching the original score is not required; no additional scored-computation difference was found. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Accept. The unchanged plain-skrub file scored successfully; its source delta is explained by the identified leak fixes. Stratum reproduces the score.

## 1/init_code_3.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py`

### Replica and same computation

Native categorical CatBoost: 1500 iterations, lr=.02, depth4, l2=5, loss RMSE, evaluation R2, seed42, patience50, original object columns cast to strings. Clone subclass plus y_fit forwarding adapt the fit API without changing numeric target values.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`59:62:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py`

```python
59:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
60:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
61:         split_kwargs={},
62:     )
```
### Differences and leakage

**Allowed leak fix — early stopping.** Source stops on scored holdout; plan keeps patience50/1500 iterations and reserves 20% of outer-training rows using GetXY. Categorical strings themselves are a row-wise cast, not learned category statistics. cat_features and patience move from constructor to fit_kwargs; y_fit forwarding keeps training labels aligned.

Original stopping:

`22:37:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_3.py`

```python
22: 
23: # Initialize CatBoost Regressor
24: model = CatBoostRegressor(
25:     iterations=1500,
26:     learning_rate=0.02,
27:     depth=4,
28:     l2_leaf_reg=5.0,
29:     cat_features=cat_cols,
30:     loss_function='RMSE',
31:     eval_metric='R2',
32:     random_seed=42,
33:     early_stopping_rounds=50,
34:     verbose=False
35: )
36: 
37: # Train model
```

Plan stopping:

`72:95:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py`

```python
72:     # and patience, but take the eval set only from the outer training rows.
73:     parts = features.skb.apply(
74:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
75:     )
76:     model = CloneableCatBoostRegressor(
77:         iterations=1500,
78:         learning_rate=0.02,
79:         depth=4,
80:         l2_leaf_reg=5.0,
81:         loss_function="RMSE",
82:         eval_metric="R2",
83:         random_seed=42,
84:         verbose=False,
85:     )
86:     pred = parts["X"].skb.apply(
87:         model,
88:         y=y,
89:         fit_kwargs={
90:             "y_fit": parts["y"],
91:             "cat_features": cat_cols,
92:             "eval_set": (parts["X_val"], parts["y_val"]),
93:             "early_stopping_rounds": 50,
94:         },
95:     )
```
### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6518412099257843] [pass]
original score(s): [0.6584128042021705] [pass]
stratum score (best): [0.6518412099257843] [pass]
comparison: 0.6518412099257843 vs 0.6584128042021705  delta -0.00657159  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0065715942763862056`. 
The source/plan differences identified above are permitted fold-local preprocessing and/or scored-set early-stopping repairs. Those changes explain why matching the original score is not required; no additional scored-computation difference was found. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Accept. The unchanged plain-skrub file scored successfully; its source delta is explained by the identified leak fixes. Stratum reproduces the score.

## 1/init_code_4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py`

### Replica and same computation

Four-member LGB/XGB/KRR/ElasticNet stack; both boosters 300 rounds, lr=.02, depth3, colsample=.6, alpha1, seed42. KRR polynomial alpha=.6, degree2, coef0=2.5 with RobustScaler; ElasticNetCV with RobustScaler, l1 ratios [.1,.5,.7,.9], cv5. Stack final RidgeCV alphas [.1,1,10], cv5, n_jobs=-1, passthrough=False.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`19:22:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py`

```python
19:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
20:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
21:         split_kwargs={},
22:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`22:26:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_4.py`

```python
22: if cat_cols:
23:   encoder = OrdinalEncoder(
24:       handle_unknown='use_encoded_value', unknown_value=-1
25:   )
26:   X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`26:43:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py`

```python
26:     objects = X.select_dtypes(include=["object"])
27:     encoded = objects.astype(str).skb.apply(
28:         OrdinalEncoder(
29:             handle_unknown="use_encoded_value",
30:             unknown_value=-1,
31:         ).set_output(transform="pandas"),
32:         no_wrap=True,
33:     )
34:     with_encoded = (
35:         X.drop(columns=objects.columns)
36:         .join(encoded)
37:         .reindex(columns=X.columns)
38:     )
39:     features = (objects.shape[1] > 0).skb.if_else(with_encoded, X)
40:     features = features.astype(np.float32)
41: 
42:     # Keep the original stack and its internal five-fold validation.
43:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`72:72:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py`

```python
72:                     RobustScaler(),
```

Source stack scope preserved:

`84:90:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_4.py`

```python
84:   stacking_reg = StackingRegressor(
85:       estimators=estimators,
86:       final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
87:       cv=5,
88:       n_jobs=-1,
89:       passthrough=False,
90:   )
```

Plan stack node:

`43:52:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py`

```python
43:     model = StackingRegressor(
44:         estimators=[
45:             (
46:                 "lgb",
47:                 lgb.LGBMRegressor(
48:                     n_estimators=300,
49:                     learning_rate=0.02,
50:                     max_depth=3,
51:                     colsample_bytree=0.6,
52:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6634430489881822] [pass]
original score(s): [0.6634085010605153] [pass]
stratum score (best): [0.6634430489881822] [pass]
comparison: 0.6634430489881822 vs 0.6634085010605153  delta +3.45479e-05  (close)
```

Raw R² delta (skrub minus original): `+3.4547927666883638e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py`

### Replica and same computation

The same four-member init_code_4 stack plus CatBoost(500 iterations,lr=.02,depth4,l2=5,seed42). Stack RidgeCV alphas [.1,1,10], cv5, n_jobs=-1, passthrough=False.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`28:31:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py`

```python
28:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
29:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
30:         split_kwargs={},
31:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`36:53:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py`

```python
36:     categoricals = X.select_dtypes(include=["object"])
37:     encoded = categoricals.astype(str).skb.apply(
38:         OrdinalEncoder(
39:             handle_unknown="use_encoded_value",
40:             unknown_value=-1,
41:         ).set_output(transform="pandas"),
42:         no_wrap=True,
43:     )
44:     with_encoding = (
45:         X.drop(columns=categoricals.columns)
46:         .skb.concat([encoded], axis=1)
47:         .reindex(columns=X.columns)
48:     )
49:     features = (categoricals.shape[1] > 0).skb.if_else(with_encoding, X)
50:     features = features.astype(np.float32)
51: 
52:     # Keep the stack's internal 5-fold CV and ElasticNetCV's own 5-fold CV.
53:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`93:93:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py`

```python
93:                     RobustScaler(),
```

Source stack scope preserved:

`96:102:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0.py`

```python
96:     stacking_reg = StackingRegressor(
97:         estimators=estimators,
98:         final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
99:         cv=5,
100:         n_jobs=-1,
101:         passthrough=False,
102:     )
```

Plan stack node:

`53:62:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py`

```python
53:     model = StackingRegressor(
54:         estimators=[
55:             (
56:                 "lgb",
57:                 lgb.LGBMRegressor(
58:                     n_estimators=300,
59:                     learning_rate=0.02,
60:                     max_depth=3,
61:                     colsample_bytree=0.6,
62:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651746005531776] [pass]
original score(s): [0.6651867245602362] [pass]
stratum score (best): [0.6651746005531776] [pass]
comparison: 0.6651746005531776 vs 0.6651867245602362  delta -1.2124e-05  (close)
```

Raw R² delta (skrub minus original): `-1.2124007058633701e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py`

### Replica and same computation

Exactly the four-member init_code_4 stack, including RobustScaler inside KRR/ElasticNet pipelines, RidgeCV([.1,1,10]), five stacking folds, n_jobs=-1, passthrough=False.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`21:24:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py`

```python
21:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
22:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
23:         split_kwargs={},
24:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`22:26:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_0.py`

```python
22: if cat_cols:
23:   encoder = OrdinalEncoder(
24:       handle_unknown='use_encoded_value', unknown_value=-1
25:   )
26:   X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`28:48:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py`

```python
28:     categorical = X.select_dtypes(include=["object"])
29:     other = X.drop(columns=categorical.columns)
30: 
31:     # ColumnTransformer skips the encoder when there are no object columns.
32:     encoder = ColumnTransformer(
33:         [
34:             (
35:                 "ordinal",
36:                 OrdinalEncoder(
37:                     handle_unknown="use_encoded_value", unknown_value=-1
38:                 ),
39:                 slice(None),
40:             )
41:         ],
42:         verbose_feature_names_out=False,
43:     ).set_output(transform="pandas")
44:     encoded = categorical.astype(str).skb.apply(encoder, no_wrap=True)
45:     combined = skrub.deferred(pd.concat)([other, encoded], axis=1)
46:     features = combined[X.columns].astype(np.float32)
47: 
48:     # Keep the stacking CV and ElasticNetCV internal to the estimator.
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`78:78:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py`

```python
78:                     RobustScaler(),
```

Source stack scope preserved:

`84:90:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_0.py`

```python
84:   stacking_reg = StackingRegressor(
85:       estimators=estimators,
86:       final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
87:       cv=5,
88:       n_jobs=-1,
89:       passthrough=False,
90:   )
```

Plan stack node:

`49:58:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py`

```python
49:     model = StackingRegressor(
50:         estimators=[
51:             (
52:                 "lgb",
53:                 lgb.LGBMRegressor(
54:                     n_estimators=300,
55:                     learning_rate=0.02,
56:                     max_depth=3,
57:                     colsample_bytree=0.6,
58:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6634430489881822] [pass]
original score(s): [0.6634085010605153] [pass]
stratum score (best): [0.6634430489881822] [pass]
comparison: 0.6634430489881822 vs 0.6634085010605153  delta +3.45479e-05  (close)
```

Raw R² delta (skrub minus original): `+3.4547927666883638e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py`

### Replica and same computation

Exactly the five-member train0 stack, including CatBoost(500,.02,depth4,l2=5,seed42), RobustScaler in KRR/ElasticNet, RidgeCV([.1,1,10]), five stacking folds, n_jobs=-1, passthrough=False.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`29:32:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py`

```python
29:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
30:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
31:         split_kwargs={},
32:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_1.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`38:48:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py`

```python
38:     categorical = X.select_dtypes(include=["object"]).astype(str).astype(object)
39:     other = X.select_dtypes(exclude=["object"])
40:     combined = other.skb.concat([categorical], axis=1)
41:     encoded = combined.skb.apply(
42:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
43:         cols=s.has_dtype(np.dtype("object")),
44:     )
45:     features = encoded[X.columns].astype(np.float32)
46: 
47:     # Keep both the stack's internal CV and ElasticNetCV's own CV unchanged.
48:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`88:88:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py`

```python
88:                     RobustScaler(),
```

Source stack scope preserved:

`96:102:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_1.py`

```python
96:     stacking_reg = StackingRegressor(
97:         estimators=estimators,
98:         final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
99:         cv=5,
100:         n_jobs=-1,
101:         passthrough=False,
102:     )
```

Plan stack node:

`48:57:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py`

```python
48:     model = StackingRegressor(
49:         estimators=[
50:             (
51:                 "lgb",
52:                 lgb.LGBMRegressor(
53:                     n_estimators=300,
54:                     learning_rate=0.02,
55:                     max_depth=3,
56:                     colsample_bytree=0.6,
57:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651746005531776] [pass]
original score(s): [0.6651867245602362] [pass]
stratum score (best): [0.6651746005531776] [pass]
comparison: 0.6651746005531776 vs 0.6651867245602362  delta -1.2124e-05  (close)
```

Raw R² delta (skrub minus original): `-1.2124007058633701e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

### Replica and same computation

Five-member train0 stack on float32 ordinal features plus the init_code_1 XGB reference on raw/PCA/ICA/SVD dummy features. Scored prediction remains .55*stack + .45*reference, with eval-mode-gated arithmetic. PCA/ICA/SVD are separate graph nodes in the reference branch.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`127:130:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
127:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
128:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
129:         split_kwargs={},
130:     )
```
### Differences — leak still in the plan

**L1: the source's scored-batch dummy encoder remains.** The stored training column list does not freeze the dropped validation category. Validation category membership changes existing rows' feature values.

Original:

`46:50:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py`

```python
46: X_tr_enc = pd.get_dummies(X_train_raw, columns=cat_cols, drop_first=True)
47: X_val_enc = pd.get_dummies(
48:     X_val_raw, columns=cat_cols, drop_first=True
49: ).reindex(columns=X_tr_enc.columns, fill_value=0)
50: 
```

Plan:

`17:25:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
17: class AlignDummyColumns(TransformerMixin, BaseEstimator):
18:     """Align independently dummy-encoded validation rows to the training schema."""
19: 
20:     def fit(self, X, y=None):
21:         self.columns_ = X.columns.copy()
22:         return self
23: 
24:     def transform(self, X):
25:         return X.reindex(columns=self.columns_, fill_value=0)
```
`155:160:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
155:     # Encode each split independently with drop_first=True, then align to the
156:     # training dummy columns, including when a split drops a different level.
157:     dummies = X.skb.apply_func(
158:         pd.get_dummies, columns=categorical_columns.tolist(), drop_first=True
159:     )
160:     X_encoded = dummies.skb.apply(AlignDummyColumns(), no_wrap=True)
```

Proposed correction L1: fit category vocabulary and drop-first baseline solely on training rows, transform scored rows with that frozen encoding, and preserve original training dummy ordering. Keep PCA/ICA/SVD and XGB hyperparameters unchanged. This is an allowed leak fix and requires a new `skrubify_improve/1/train0_3.py`, leaving the converter output unchanged.

**Allowed leak fix — early stopping (separate from residual L1).** Source reference XGB uses the outer scored holdout for stopping. Plan keeps 1000 rounds, .005 learning rate and patience50, and draws stopping rows using GetXY from the outer training rows after feature fitting. This fixes target-based stopping leakage; it does not fix L1.

`137:163:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py`

```python
137:     )
138:     return stacking_reg
139: 
140: 
141: # Train Base Stacking Ensemble
142: base_stacking_model = build_stacking_ensemble()
143: base_stacking_model.fit(X_train_base, y_train)
144: y_val_pred_base = base_stacking_model.predict(X_val_base)
145: 
146: # Train Reference XGBoost Regressor
147: ref_xgb_model = xgb.XGBRegressor(
148:     n_estimators=1000,
149:     learning_rate=0.005,
150:     max_depth=4,
151:     subsample=0.8,
152:     colsample_bytree=0.7,
153:     reg_alpha=1.0,
154:     reg_lambda=1.0,
155:     random_state=42,
156:     early_stopping_rounds=50,
157:     eval_metric='rmse',
158: )
159: 
160: ref_xgb_model.fit(
161:     X_train_decomp,
162:     y_train,
163:     eval_set=[(X_val_decomp, y_val)],
```
`183:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
183:     # The original early-stopped on the scored hold-out. Reserve 20% of the
184:     # outer training rows for early stopping instead. The feature transforms
185:     # are fitted on the outer training rows, not on the scored hold-out.
186:     parts = X_decomp.skb.apply(GetXY(), y=y, no_wrap=True)
187:     pred_ref = parts["X"].skb.apply(
188:         xgb.XGBRegressor(
189:             n_estimators=1000,
190:             learning_rate=0.005,
191:             max_depth=4,
192:             subsample=0.8,
193:             colsample_bytree=0.7,
194:             reg_alpha=1.0,
195:             reg_lambda=1.0,
196:             random_state=42,
197:             early_stopping_rounds=50,
198:             eval_metric="rmse",
199:         ),
200:         y=parts.get("y", y),
201:         fit_kwargs={
202:             "eval_set": [(parts["X_val"], parts["y_val"])],
203:             "verbose": False,
204:         },
205:     )
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`92:92:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
92:                     RobustScaler(),
```

Source stack scope preserved:

`131:137:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py`

```python
131:     stacking_reg = StackingRegressor(
132:         estimators=estimators,
133:         final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
134:         cv=5,
135:         n_jobs=-1,
136:         passthrough=False,
137:     )
```

Plan stack node:

`52:61:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
52:     return StackingRegressor(
53:         estimators=[
54:             (
55:                 "lgb",
56:                 lgb.LGBMRegressor(
57:                     n_estimators=300,
58:                     learning_rate=0.02,
59:                     max_depth=3,
60:                     colsample_bytree=0.6,
61:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Additional faithfulness defect — M1

**Not a one-to-one preprocessing replica on missing categories.** The source casts categoricals with `astype(str)`; the plan additionally fills missing values with the literal `"nan"`. In installed pandas 3.0.2 the cast itself preserves NaN, so this added fill conflates missing and literal `"nan"` categories. No encoder or model was fitted for this counterexample. No current-data score impact is asserted because current categories are null-free.

Original:

`33:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py`

```python
33: if cat_cols:
34:     encoder = OrdinalEncoder(
35:         handle_unknown='use_encoded_value', unknown_value=-1
36:     )
37:     X_train_base[cat_cols] = encoder.fit_transform(
38:         X_train_base[cat_cols].astype(str)
39:     )
40:     X_val_base[cat_cols] = encoder.transform(X_val_base[cat_cols].astype(str))
```

Plan:

`138:145:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py`

```python
138:     # The original astype(str) represented missing CSV values as "nan".
139:     # Fill explicitly because pandas 3's string cast can preserve missing values.
140:     ordinal = X_categorical.fillna("nan").astype(str).skb.apply(
141:         OrdinalEncoder(
142:             handle_unknown="use_encoded_value", unknown_value=-1
143:         ).set_output(transform="pandas"),
144:         no_wrap=True,
145:     )
```

Proposed correction M1: remove the added literal-null fill, preserve the source's `astype(str)` conversion, and retain all other approved leakage fixes. For train0_improve2 remove the obsolete cat_fill helper as well. This is a separate defect from graph visibility and scored-batch dummy encoding.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6631718966107919] [pass]
original score(s): [0.6598361557332098] [pass]
stratum score (best): [0.6631718966107919] [pass]
comparison: 0.6631718966107919 vs 0.6598361557332098  delta +0.00333574  (DIFFERENT)
```

Raw R² delta (skrub minus original): `+0.0033357408775821495`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for L1 (remaining scored-batch encoder leak) and G1. M1 is an additional unapproved preprocessing change. Numerical agreement cannot override these contract defects.

## 1/train0_improve0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py`

### Replica and same computation

Eight-member stack: original LGB/XGB/CB/KRR/ElasticNet, plus RobustScaler→PCA(.95,seed42)→ElasticNetCV, RobustScaler→Huber(max_iter1000), and RobustScaler→SVR(C20,epsilon=.008,gamma=.0003). Meta RidgeCV logspace(-3,4,30); five folds and n_jobs=-1.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`30:33:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py`

```python
30:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
31:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
32:         split_kwargs={},
33:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`25:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve0.py`

```python
25: if cat_cols:
26:     encoder = OrdinalEncoder(
27:         handle_unknown='use_encoded_value', unknown_value=-1
28:     )
29:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`37:53:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py`

```python
37:     categorical = X.select_dtypes(include=["object"])
38:     encoded = categorical.astype(str).skb.apply(
39:         OrdinalEncoder(
40:             handle_unknown="use_encoded_value", unknown_value=-1
41:         ).set_output(transform="pandas"),
42:         no_wrap=True,
43:     )
44:     noncategorical = X.drop(columns=categorical.columns)
45:     encoded_X = noncategorical.skb.concat([encoded], axis=1).reindex(
46:         columns=X.columns
47:     )
48:     features = (categorical.shape[1] > 0).skb.if_else(encoded_X, X).astype(
49:         np.float32
50:     )
51: 
52:     # Keep the stack's internal five-fold CV and each base estimator's pipeline.
53:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`93:93:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py`

```python
93:                     RobustScaler(),
```

Source stack scope preserved:

`122:128:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve0.py`

```python
122:     stacking_reg = StackingRegressor(
123:         estimators=estimators,
124:         final_estimator=RidgeCV(alphas=np.logspace(-3, 4, 30)),
125:         cv=5,
126:         n_jobs=-1,
127:         passthrough=False,
128:     )
```

Plan stack node:

`53:62:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py`

```python
53:     model = StackingRegressor(
54:         estimators=[
55:             (
56:                 "lgb",
57:                 lgb.LGBMRegressor(
58:                     n_estimators=300,
59:                     learning_rate=0.02,
60:                     max_depth=3,
61:                     colsample_bytree=0.6,
62:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6648421460505141] [pass]
original score(s): [0.6647474150564369] [pass]
stratum score (best): [0.6648421460505141] [pass]
comparison: 0.6648421460505141 vs 0.6647474150564369  delta +9.4731e-05  (close)
```

Raw R² delta (skrub minus original): `+9.4730994077196762e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_improve1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py`

### Replica and same computation

LGB/XGB add subsample=.8; CB500/depth4; KRR, ElasticNetCV and RidgeCV(logspace(-2,3,20)) each use VarianceThreshold→RobustScaler. Stack meta LinearRegression(positive=True), cv5, n_jobs=-1, passthrough=False.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`29:32:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py`

```python
29:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
30:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
31:         split_kwargs={},
32:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`25:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve1.py`

```python
25: if cat_cols:
26:     encoder = OrdinalEncoder(
27:         handle_unknown='use_encoded_value', unknown_value=-1
28:     )
29:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`37:50:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py`

```python
37:     categorical = X.select_dtypes(include=["object"])
38:     other = X.select_dtypes(exclude=["object"])
39:     encoded = categorical.astype(str).skb.apply(
40:         OrdinalEncoder(
41:             handle_unknown="use_encoded_value",
42:             unknown_value=-1,
43:         ).set_output(transform="pandas"),
44:         no_wrap=True,
45:     )
46:     ordered = other.skb.concat([encoded], axis=1)[X.columns]
47:     features = (categorical.shape[1] > 0).skb.if_else(ordered, X).astype(np.float32)
48: 
49:     # Keep the stack's internal five-fold CV and each base learner's pipeline.
50:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`92:92:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py`

```python
92:                     VarianceThreshold(),
```

Source stack scope preserved:

`110:116:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve1.py`

```python
110:     stacking_reg = StackingRegressor(
111:         estimators=estimators,
112:         final_estimator=LinearRegression(positive=True),
113:         cv=5,
114:         n_jobs=-1,
115:         passthrough=False,
116:     )
```

Plan stack node:

`50:59:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py`

```python
50:     model = StackingRegressor(
51:         estimators=[
52:             (
53:                 "lgb",
54:                 lgb.LGBMRegressor(
55:                     n_estimators=300,
56:                     learning_rate=0.02,
57:                     max_depth=3,
58:                     colsample_bytree=0.6,
59:                     subsample=0.8,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

Dropped only output work: test.csv inference, submission.csv and its os.path.exists guard. Test data do not contribute any scored training feature in this source.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6623521505674386] [pass]
original score(s): [0.662355600478588] [pass]
stratum score (best): [0.6623521505674386] [pass]
comparison: 0.6623521505674386 vs 0.662355600478588  delta -3.44991e-06  (close)
```

Raw R² delta (skrub minus original): `-3.4499111494223911e-06`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_improve2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

### Replica and same computation

Six-member LGB/XGB/CB/KRR/Huber/ElasticNet stack. Each base branch refits identity/PCA/SVD/ICA/GRP with 8 components; linear branches also contain the source ColumnTransformer and RobustScaler. LGB leaves7; CB depth3; Huber(epsilon1.35,alpha10,max_iter1000); ElasticNet adds .95 and max_iter2000. Meta positive LassoCV alphas [.0001,.001,.01,.1,1,10], cv5,seed42,max_iter2000. Original redundant imports removed only.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`187:190:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

```python
187:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
188:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
189:         split_kwargs={},
190:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve2.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`195:208:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

```python
195:     cat_cols = X.select_dtypes(include=["object", "string"]).columns
196:     cat_fill = cat_cols.skb.apply_func(dict.fromkeys, "nan")
197:     cat_as_str = cat_cols.skb.apply_func(dict.fromkeys, str)
198:     cat_as_object = cat_cols.skb.apply_func(dict.fromkeys, object)
199:     X_strings = X.fillna(cat_fill).astype(cat_as_str).astype(cat_as_object)
200: 
201:     # Fit the ordinal encoder only on the outer training rows, rather than
202:     # learning the validation vocabulary before the split.
203:     X_encoded = X_strings.skb.apply(
204:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
205:         cols=s.has_dtype(np.dtype("object")),
206:     )
207:     features = X_encoded[X.columns].astype(np.float32)
208:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`40:48:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

```python
40:     decomp_union = FeatureUnion(
41:         [
42:             ("identity", Pipeline([("passthrough", "passthrough")])),
43:             ("pca", PCA(n_components=8, random_state=42)),
44:             ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
45:             ("ica", FastICA(n_components=8, random_state=42, max_iter=1000)),
46:             ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
47:         ]
48:     )
```

Source stack scope preserved:

`219:225:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve2.py`

```python
219:     stacking_reg = StackingRegressor(
220:         estimators=estimators,
221:         final_estimator=meta_learner,
222:         cv=5,
223:         n_jobs=-1,
224:         passthrough=False,
225:     )
```

Plan stack node:

`172:178:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

```python
172:     return StackingRegressor(
173:         estimators=estimators,
174:         final_estimator=meta_learner,
175:         cv=5,
176:         n_jobs=-1,
177:         passthrough=False,
178:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Additional faithfulness defect — M1

**Not a one-to-one preprocessing replica on missing categories.** The source casts categoricals with `astype(str)`; the plan additionally fills missing values with the literal `"nan"`. In installed pandas 3.0.2 the cast itself preserves NaN, so this added fill conflates missing and literal `"nan"` categories. No encoder or model was fitted for this counterexample. No current-data score impact is asserted because current categories are null-free.

Original:

`21:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve2.py`

```python
21: # Identify categorical columns and apply Ordinal Encoding
22: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`192:199:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py`

```python
192:     # 3. Newer pandas versions can infer a dedicated string dtype for CSV
193:     #    columns that were object in the original. Include both, preserving
194:     #    the original astype(str) treatment of CSV missing values as "nan".
195:     cat_cols = X.select_dtypes(include=["object", "string"]).columns
196:     cat_fill = cat_cols.skb.apply_func(dict.fromkeys, "nan")
197:     cat_as_str = cat_cols.skb.apply_func(dict.fromkeys, str)
198:     cat_as_object = cat_cols.skb.apply_func(dict.fromkeys, object)
199:     X_strings = X.fillna(cat_fill).astype(cat_as_str).astype(cat_as_object)
```

Proposed correction M1: remove the added literal-null fill, preserve the source's `astype(str)` conversion, and retain all other approved leakage fixes. For train0_improve2 remove the obsolete cat_fill helper as well. This is a separate defect from graph visibility and scored-batch dummy encoding.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6650991985381207] [pass]
original score(s): [0.6662466201351507] [pass]
stratum score (best): [0.6650991985381207] [pass]
comparison: 0.6650991985381207 vs 0.6662466201351507  delta -0.00114742  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0011474215970299628`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). M1 is an additional unapproved preprocessing change. Numerical agreement cannot override these contract defects.

## 1/train0_improve3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py`

### Replica and same computation

LGB/XGB/CB plus ExtraTrees(300,depth5,min_leaf4,max_features=.6,seed42,n_jobs=-1), SVR(C1,epsilon=.1), KRR, ElasticNetCV. Linear/kernel branches retain VarianceThreshold→RobustScaler. Meta positive LinearRegression, five stacking folds.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`29:32:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py`

```python
29:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
30:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
31:         split_kwargs={},
32:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`25:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve3.py`

```python
25: if cat_cols:
26:     encoder = OrdinalEncoder(
27:         handle_unknown='use_encoded_value', unknown_value=-1
28:     )
29:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`37:57:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py`

```python
37:     categorical = X.select_dtypes(include=["object"])
38:     categorical_columns = categorical.columns
39:     encoded = categorical.astype(str).skb.apply(
40:         OrdinalEncoder(
41:             handle_unknown="use_encoded_value",
42:             unknown_value=-1,
43:         ).set_output(transform="pandas"),
44:         no_wrap=True,
45:     )
46:     encoded_features = (
47:         X.drop(columns=categorical_columns)
48:         .skb.concat([encoded], axis=1)
49:         .reindex(columns=X.columns)
50:     )
51:     features = (categorical_columns.size > 0).skb.if_else(
52:         encoded_features, X
53:     ).astype(np.float32)
54: 
55:     # Keep the stack's internal five-fold CV and the preprocessing fitted
56:     # independently inside each SVR, kernel ridge, and ElasticNet pipeline.
57:     model = StackingRegressor(
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`108:108:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py`

```python
108:                     VarianceThreshold(),
```

Source stack scope preserved:

`119:125:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve3.py`

```python
119:     stacking_reg = StackingRegressor(
120:         estimators=estimators,
121:         final_estimator=LinearRegression(positive=True),
122:         cv=5,
123:         n_jobs=-1,
124:         passthrough=False,
125:     )
```

Plan stack node:

`57:66:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py`

```python
57:     model = StackingRegressor(
58:         estimators=[
59:             (
60:                 "lgb",
61:                 lgb.LGBMRegressor(
62:                     n_estimators=300,
63:                     learning_rate=0.02,
64:                     max_depth=3,
65:                     colsample_bytree=0.6,
66:                     reg_alpha=1.0,
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6601438668213302] [pass]
original score(s): [0.6601788005250786] [pass]
stratum score (best): [0.6601438668213303] [pass]
comparison: 0.6601438668213302 vs 0.6601788005250786  delta -3.49337e-05  (close)
```

Raw R² delta (skrub minus original): `-3.4933703748407652e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² differs by `+1.11e-16`, at floating-point rounding precision; both runs succeeded. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train0_improve4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py`

### Replica and same computation

LGB/XGB300 and CB500 plus KRR/Lasso/SVR/ElasticNet. Linear branches retain VarianceThreshold(0)→SelectPercentile(f_regression,60)→RobustScaler. LGB subsample_freq1 and lambda1; XGB lambda1; CB subsample=.8; SVR(C10,epsilon=.1). Meta RidgeCV(logspace(-2,3,30)), five folds.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`125:128:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py`

```python
125:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
126:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
127:         split_kwargs={},
128:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`25:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve4.py`

```python
25: if cat_cols:
26:     encoder = OrdinalEncoder(
27:         handle_unknown='use_encoded_value', unknown_value=-1
28:     )
29:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`132:140:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py`

```python
132:     categorical = X.select_dtypes(include=["object"])
133:     other = X.select_dtypes(exclude=["object"])
134:     encoded = categorical.astype(str).skb.apply(
135:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
136:         cols=s.all(),
137:     )
138:     reordered = other.skb.concat([encoded], axis=1).reindex(columns=X.columns)
139:     features = (categorical.shape[1] > 0).skb.if_else(reordered, X).astype(np.float32)
140:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`74:74:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py`

```python
74:                 VarianceThreshold(threshold=0.0),
```

Source stack scope preserved:

`126:134:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve4.py`

```python
126:     stacking_reg = StackingRegressor(
127:         estimators=estimators,
128:         final_estimator=RidgeCV(
129:             alphas=np.logspace(-2, 3, 30),
130:         ),
131:         cv=5,
132:         n_jobs=-1,
133:         passthrough=False,
134:     )
```

Plan stack node:

`110:116:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py`

```python
110:     return StackingRegressor(
111:         estimators=estimators,
112:         final_estimator=RidgeCV(alphas=np.logspace(-2, 3, 30)),
113:         cv=5,
114:         n_jobs=-1,
115:         passthrough=False,
116:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6656224729872102] [pass]
original score(s): [0.6656583150453028] [pass]
stratum score (best): [0.6656224729872102] [pass]
comparison: 0.6656224729872102 vs 0.6656583150453028  delta -3.58421e-05  (close)
```

Raw R² delta (skrub minus original): `-3.5842058092594442e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py`

### Replica and same computation

Same six-member decomposition stack as train0_improve2: 8-component identity/PCA/SVD/ICA/GRP per base fit, linear ColumnTransformer and RobustScaler, positive LassoCV meta learner with original alphas/cv/seed/max_iter. OptionalOrdinalEncoder only wraps one learned vocabulary and its empty-input branch.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`206:209:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py`

```python
206:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
207:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
208:         split_kwargs={},
209:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`23:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1.py`

```python
23: if cat_cols:
24:     encoder = OrdinalEncoder(
25:         handle_unknown='use_encoded_value', unknown_value=-1
26:     )
27:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`213:224:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py`

```python
213:     categorical = X.select_dtypes(include=["object"]).astype(str)
214:     encoded = categorical.skb.apply(OptionalOrdinalEncoder(), no_wrap=True)
215:     other = X.select_dtypes(exclude=["object"])
216:     features = (
217:         encoded.skb.concat([other], axis=1)
218:         .reindex(columns=X.columns)
219:         .astype(np.float32)
220:     )
221: 
222:     # Keep each base learner's preprocessing inside its pipeline so the
223:     # stacking estimator refits it when generating out-of-fold predictions.
224:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`60:68:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py`

```python
60:     decomp_union = FeatureUnion(
61:         [
62:             ("identity", Pipeline([("passthrough", "passthrough")])),
63:             ("pca", PCA(n_components=8, random_state=42)),
64:             ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
65:             ("ica", FastICA(n_components=8, random_state=42, max_iter=1000)),
66:             ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
67:         ]
68:     )
```

Source stack scope preserved:

`219:225:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1.py`

```python
219:     stacking_reg = StackingRegressor(
220:         estimators=estimators,
221:         final_estimator=meta_learner,
222:         cv=5,
223:         n_jobs=-1,
224:         passthrough=False,
225:     )
```

Plan stack node:

`191:197:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py`

```python
191:     return StackingRegressor(
192:         estimators=estimators,
193:         final_estimator=meta_learner,
194:         cv=5,
195:         n_jobs=-1,
196:         passthrough=False,
197:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6650991985381207] [pass]
original score(s): [0.6662466201351507] [pass]
stratum score (best): [0.6650991985381207] [pass]
comparison: 0.6650991985381207 vs 0.6662466201351507  delta -0.00114742  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0011474215970299628`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1_improve0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py`

### Replica and same computation

Six-member LGB/XGB/CB/KRR/Huber/ElasticNet stack, 8-component identity/PCA/SVD/ICA/GRP/FactorAnalysis features, RobustScaler on linear branches. Meta RidgeCV(logspace(-3,4,100),cv5). No source upstream OHE stage was added.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`162:165:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py`

```python
162:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
163:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
164:         split_kwargs={},
165:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`30:34:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve0.py`

```python
30: if cat_cols:
31:     encoder = OrdinalEncoder(
32:         handle_unknown="use_encoded_value", unknown_value=-1
33:     )
34:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`170:184:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py`

```python
170:     categorical = X.select_dtypes(include=["object"]).astype(str)
171:     noncategorical = X.select_dtypes(exclude=["object"])
172:     encoder = ColumnTransformer(
173:         [
174:             (
175:                 "ordinal",
176:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
177:                 make_column_selector(),
178:             )
179:         ],
180:         verbose_feature_names_out=False,
181:     ).set_output(transform="pandas")
182:     encoded = categorical.skb.apply(encoder, no_wrap=True)
183:     features = noncategorical.skb.concat([encoded], axis=1)[X.columns].astype(np.float32)
184:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`27:36:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py`

```python
27:     decomp_union = FeatureUnion(
28:         [
29:             ("identity", Pipeline([("passthrough", "passthrough")])),
30:             ("pca", PCA(n_components=8, random_state=42)),
31:             ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
32:             ("ica", FastICA(n_components=8, random_state=42, max_iter=1000)),
33:             ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
34:             ("fa", FactorAnalysis(n_components=8, random_state=42)),
35:         ]
36:     )
```

Source stack scope preserved:

`200:206:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve0.py`

```python
200:     stacking_reg = StackingRegressor(
201:         estimators=estimators,
202:         final_estimator=meta_learner,
203:         cv=5,
204:         n_jobs=-1,
205:         passthrough=False,
206:     )
```

Plan stack node:

`147:153:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py`

```python
147:     return StackingRegressor(
148:         estimators=estimators,
149:         final_estimator=RidgeCV(alphas=np.logspace(-3, 4, 100), cv=5),
150:         cv=5,
151:         n_jobs=-1,
152:         passthrough=False,
153:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6694375309947317] [pass]
original score(s): [0.6684857670789526] [pass]
stratum score (best): [0.6694375309947317] [pass]
comparison: 0.6694375309947317 vs 0.6684857670789526  delta +0.000951764  (close)
```

Raw R² delta (skrub minus original): `+0.00095176391577911357`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1_improve1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py`

### Replica and same computation

Seven-member stack adds ExtraTrees(200,depth6,min_split4,min_leaf2,seed42,n_jobs=-1). Every branch retains VarianceThreshold; 12-component PCA/SVD/ICA/GRP; linear OHE and RobustScaler. Meta RidgeCV([.001,.01,.1,1,10,100],cv5).

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`208:211:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py`

```python
208:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
209:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
210:         split_kwargs={},
211:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`27:31:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve1.py`

```python
27: if cat_cols:
28:     encoder = OrdinalEncoder(
29:         handle_unknown='use_encoded_value', unknown_value=-1
30:     )
31:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`215:235:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py`

```python
215:     object_columns = X.select_dtypes(include=["object"]).astype(str).astype(object)
216:     other_columns = X.select_dtypes(exclude=["object"])
217:     encoding_input = other_columns.skb.concat([object_columns], axis=1)
218: 
219:     # ColumnTransformer skips the encoder when no object columns exist. When
220:     # they do, it learns the vocabulary only from outer training rows, fixing
221:     # the original's pre-split fit. Restore original feature order before fitting.
222:     ordinal_encoding = ColumnTransformer(
223:         transformers=[
224:             (
225:                 "ordinal",
226:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
227:                 make_column_selector(dtype_include=["object"]),
228:             )
229:         ],
230:         remainder="passthrough",
231:         verbose_feature_names_out=False,
232:     ).set_output(transform="pandas")
233:     features = (
234:         encoding_input.skb.apply(ordinal_encoding, no_wrap=True)
235:         .reindex(columns=X.columns)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`41:49:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py`

```python
41:     decomp_union = FeatureUnion(
42:         [
43:             ("identity", Pipeline([("passthrough", "passthrough")])),
44:             ("pca", PCA(n_components=12, random_state=42)),
45:             ("tsvd", TruncatedSVD(n_components=12, random_state=42)),
46:             ("ica", FastICA(n_components=12, random_state=42, max_iter=1000)),
47:             ("grp", GaussianRandomProjection(n_components=12, random_state=42)),
48:         ]
49:     )
```

Source stack scope preserved:

`230:236:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve1.py`

```python
230:     stacking_reg = StackingRegressor(
231:         estimators=estimators,
232:         final_estimator=meta_learner,
233:         cv=5,
234:         n_jobs=-1,
235:         passthrough=False,
236:     )
```

Plan stack node:

`190:199:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py`

```python
190:     return StackingRegressor(
191:         estimators=estimators,
192:         final_estimator=RidgeCV(
193:             alphas=[1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
194:             cv=5,
195:         ),
196:         cv=5,
197:         n_jobs=-1,
198:         passthrough=False,
199:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6649266232310971] [pass]
original score(s): [0.665351451839567] [pass]
stratum score (best): [0.664926623231097] [pass]
comparison: 0.6649266232310971 vs 0.665351451839567  delta -0.000424829  (close)
```

Raw R² delta (skrub minus original): `-0.00042482860846992931`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² differs by `-1.11e-16`, at floating-point rounding precision; both runs succeeded. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1_improve2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py`

### Replica and same computation

Seven-member LGB/XGB/CB/KRR/SVR/BayesianRidge/ElasticNet stack, 6-component PCA/SVD/ICA/GRP/FactorAnalysis. Linear branches retain StandardScaler rather than RobustScaler. SVR(C3,epsilon=.05), default BayesianRidge, positive LinearRegression meta.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`189:192:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py`

```python
189:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
190:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
191:         split_kwargs={},
192:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`27:31:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve2.py`

```python
27: if cat_cols:
28:     encoder = OrdinalEncoder(
29:         handle_unknown='use_encoded_value', unknown_value=-1
30:     )
31:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`197:214:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py`

```python
197:     categorical = X.select_dtypes(include=["object"]).astype(str)
198:     other = X.select_dtypes(exclude=["object"])
199:     ordinal = ColumnTransformer(
200:         [
201:             (
202:                 "ordinal",
203:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
204:                 make_column_selector(),
205:             )
206:         ]
207:     )
208:     encoded = categorical.skb.apply(ordinal, no_wrap=True)
209:     encoded = encoded.skb.apply_func(
210:         pd.DataFrame, index=categorical.index, columns=categorical.columns
211:     )
212:     combined = skrub.deferred(pd.concat)([other, encoded], axis=1)
213:     features = combined[X.columns].astype(np.float32)
214:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`38:47:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py`

```python
38:     decomp_union = FeatureUnion(
39:         [
40:             ("identity", Pipeline([("passthrough", "passthrough")])),
41:             ("pca", PCA(n_components=6, random_state=42)),
42:             ("tsvd", TruncatedSVD(n_components=6, random_state=42)),
43:             ("ica", FastICA(n_components=6, random_state=42, max_iter=1000)),
44:             ("grp", GaussianRandomProjection(n_components=6, random_state=42)),
45:             ("fa", FactorAnalysis(n_components=6, random_state=42)),
46:         ]
47:     )
```

Source stack scope preserved:

`224:230:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve2.py`

```python
224:     stacking_reg = StackingRegressor(
225:         estimators=estimators,
226:         final_estimator=meta_learner,
227:         cv=5,
228:         n_jobs=-1,
229:         passthrough=False,
230:     )
```

Plan stack node:

`174:180:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py`

```python
174:     return StackingRegressor(
175:         estimators=estimators,
176:         final_estimator=LinearRegression(positive=True),
177:         cv=5,
178:         n_jobs=-1,
179:         passthrough=False,
180:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6640516204578766] [pass]
original score(s): [0.6640857084632219] [pass]
stratum score (best): [0.6640516204578766] [pass]
comparison: 0.6640516204578766 vs 0.6640857084632219  delta -3.4088e-05  (close)
```

Raw R² delta (skrub minus original): `-3.4088005345322969e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1_improve3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py`

### Replica and same computation

Six-member LGB/XGB/CB/KRR/Huber/BayesianRidge stack; 10-component PCA/SVD/ICA/GRP/SRP; linear ColumnTransformer and RobustScaler. BayesianRidge(max_iter1000,all four priors=1e-6); RidgeCV(logspace(-1,4,30),cv5).

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`202:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py`

```python
202:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
203:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
204:         split_kwargs={},
205:     )
```
### Differences and leakage

**Allowed leak fix — global ordinal vocabulary.** Source learns categories before its outer split; plan fits the same unknown-value=-1 ordinal encoder downstream of the marked X, then restores the source order and float32 dtype. No whole-table vocabulary is retained.

Original:

`35:39:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve3.py`

```python
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
```

Plan:

`210:216:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py`

```python
210:     object_features = X.select_dtypes(include=["object"])
211:     other_features = X.drop(columns=object_features.columns)
212:     encoded = object_features.astype(str).skb.apply(
213:         OptionalOrdinalEncoder(), no_wrap=True
214:     )
215:     features = other_features.skb.concat([encoded], axis=1)[X.columns].astype(np.float32)
216:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```
### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`58:67:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py`

```python
58:     decomp_union = FeatureUnion(
59:         [
60:             ("identity", Pipeline([("passthrough", "passthrough")])),
61:             ("pca", PCA(n_components=10, random_state=42)),
62:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
63:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
64:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
65:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
66:         ]
67:     )
```

Source stack scope preserved:

`224:230:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve3.py`

```python
224:     stacking_reg = StackingRegressor(
225:         estimators=estimators,
226:         final_estimator=meta_learner,
227:         cv=5,
228:         n_jobs=-1,
229:         passthrough=False,
230:     )
```

Plan stack node:

`187:193:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py`

```python
187:     return StackingRegressor(
188:         estimators=estimators,
189:         final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
190:         cv=5,
191:         n_jobs=-1,
192:         passthrough=False,
193:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6677738527812946] [pass]
original score(s): [0.6691908621073802] [pass]
stratum score (best): [0.6677738527812946] [pass]
comparison: 0.6677738527812946 vs 0.6691908621073802  delta -0.00141701  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0014170093260855721`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## 1/train1_improve4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py`

### Replica and same computation

Raw categorical input to each inner branch, ColumnTransformer(OHE categorical then numeric), VarianceThreshold(0), identity/PCA8/SVD8/ICA8(tol=.01,max_iter1000)/GRP8; RobustScaler only in linear branches. LGB/XGB colsample=.5; CB(rsm=.5,subsample=.8,bootstrap_type=Bernoulli). Positive LassoCV meta; no global ordinal stage exists in source or plan.

Same raw `y`, original ID/target exclusion, one unstratified 80/20 seed42 outer holdout and R² scoring. The holdout-loop identity is recorded here:

`189:192:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py`

```python
189:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
190:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
191:         split_kwargs={},
192:     )
```
### Differences and leakage

### Graph visibility — G1

**Independent preprocessing is hidden in the stack.** These nested sklearn steps are executed within one DataOps estimator node rather than separate recorded estimator/feature nodes. Internal OOF refitting is necessary but does not make preprocessing unrecordable.

`38:46:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py`

```python
38:     decomposition = FeatureUnion(
39:         [
40:             ("identity", FunctionTransformer()),
41:             ("pca", PCA(n_components=8, random_state=42)),
42:             ("tsvd", TruncatedSVD(n_components=8, random_state=42)),
43:             ("ica", FastICA(n_components=8, random_state=42, max_iter=1000, tol=1e-2)),
44:             ("grp", GaussianRandomProjection(n_components=8, random_state=42)),
45:         ]
46:     )
```

Source stack scope preserved:

`215:221:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve4.py`

```python
215:     stacking_reg = StackingRegressor(
216:         estimators=estimators,
217:         final_estimator=meta_learner,
218:         cv=5,
219:         n_jobs=-1,
220:         passthrough=False,
221:     )
```

Plan stack node:

`174:180:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py`

```python
174:     return StackingRegressor(
175:         estimators=estimators,
176:         final_estimator=meta_learner,
177:         cv=5,
178:         n_jobs=-1,
179:         passthrough=False,
180:     )
```

Proposed correction G1: expose each preprocessing fit/transform in the original five inner OOF folds and in the separate full-outer-training inference fits; then keep the same meta learner, matrix order, optional passthrough and prediction branch. Do not fit one shared preprocessor on all outer-training rows for inner OOF prediction. No change to model settings is needed.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6624329882468949] [pass]
original score(s): [0.6624329882468949] [pass]
stratum score (best): [0.6624329882468949] [pass]
comparison: 0.6624329882468949 vs 0.6624329882468949  delta +0  (identical)
```

Raw R² delta (skrub minus original): `+0`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Verdict

Reject for G1 (hidden independent preprocessing). Numerical agreement cannot override these contract defects.

## Proposed edit ledger

- G1: 20 new improved counterparts, covering every assigned stack plan (all assigned paths except init_code_1/2/3).
- L1: 2 new improved counterparts, init_code_1.py and train0_3.py; train0_3 also needs G1.
- M1: 2 new improved counterparts, train0_3.py and train0_improve2.py; both already need G1 (and train0_3 also needs L1). Remove added categorical null-token filling under pandas 3; no current null-free-data score effect claimed.
- No static pipeline correction proposed for init_code_2.py or init_code_3.py.
- No original or raw conversion edited. Specific repairs await approval under verify-skrubify.
