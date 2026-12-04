# Mercedes-Benz branch 2 and ensemble0: static verification

Scope: 19 original/conversion pairs from the uncovered raw-conversion manifest. Existing `skrubify_improve` counterparts and `.attemptN.py` records are excluded. Originals and raw converter outputs were read in full and not changed. Runtime results are attached below; predictive-model executions were serialized.

The user's scope takes priority: plain skrub is required. Stratum-only defects are to be documented with reproducers, not repaired in a faithful plain-skrub plan. The ACCEPT verdicts below include completed plain-skrub and Stratum scoring.

All 19 conversions retain `import skrub`, module-level `pred`, recorded train reads under eager_data_ops=False, raw `mark_as_y`, and `ShuffleSplit(n_splits=1,test_size=.2,random_state=42), split_kwargs={}` on `mark_as_X`; this reproduces the source hold-out rows. All request plain-skrub R² via pandas `mean_test_score`. No remaining direct influence from the outer scored rows was found in the fitted preprocessing/early-stopping branches. A rejected plan below can be leakage-free and still change a legitimate source feature or hide preprocessing.

A read-only check of the actual input tables found **3367 training-file rows and 842 external-test rows**, yielding **2693 outer-training / 674 scored rows**. Relative to the outer-training rows, external test data contributes X0 level `ac` (shifting 42 known label codes) and X2 level `j` (shifting 12). For example X0 `ad` is code 3 from fold-only labels and code 4 from fold+test labels; X2 `k` shifts from 29 to 30. Thus deleting the external test reference changes actual model inputs even after the legitimate exclusion of scored rows. Evidence: `/tmp/mercedes-review-branch2-vocabulary.json`. This was a category/row inspection, not model training.

The native-XGBoost representation findings use the installed library source: `1254:1268:.venv/lib/python3.14/site-packages/xgboost/sklearn.py` chooses QuantileDMatrix for hist unless overridden. They establish a training-representation/work difference, not a measured numeric score difference or added regularization.

**Factual clarification from repair verification.** This remains the historical raw-conversion review; verdicts, counts and score evidence below are unchanged. Missing-label behavior depends on the exact source API call. `LabelEncoder.fit(series)` preserves a pandas3 NaN as a distinct final class. The source's test-reference branch instead calls `LabelEncoder.fit(list(set(train_strings).union(set(test_strings))))`; sklearn coerces that mixed list to Unicode, merging NaN with a literal `"nan"` label. The direct-Series counterexample therefore does not establish a label-code change in every test-union branch. Added fills still change the source raw CatBoost, OHE, frequency/target-group or pair-string paths identified below. The implemented repairs preserve each exact source encoder call and its learned dtype, rather than applying a shared categorical imputation.

## 2/ablation_0_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_0_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py`

### Replica and shared computation

Exactly three variants: Full Ensemble (Baseline)=.5 CatBoost+.5 XGBoost; Ablation 1 (CatBoost Only - Disabling XGBoost)=CatBoost; Ablation 2 (XGBoost Only - Disabling CatBoost)=XGBoost. There is one choose_from, no invented cross-product. Both branches retain the source parameters: CatBoost 1200/.02/depth4/l2=5/subsample=.8/seed42/RMSE; native-DMatrix XGBoost 1500/.008/depth3/subsample=.75/colsample=.7/alpha2/lambda5/seed42/hist/RMSE/all-retained-trees. Both patience values remain 50. The gated blend retains exactly .5/.5.

This plan is rejected for the added categorical missing-token imputation documented below. Its former static-pass status is superseded; matching scores on null-free inputs do not clear this defect.

**Added categorical missing-value fill.** The source casts CatBoost categories with astype(str), separately fits LabelEncoder on that missing-preserving representation, and only then applies to_numeric(...).fillna(0) to the encoded numeric matrix. Plan L73 fills the shared categorical block before both branches. Raw CatBoost inputs and sorted integer label codes change; final numeric zero filling cannot undo those integer-code changes. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`19:30:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_0_sol2.py`

```python
19: # --- For CatBoost (Native Categorical Strings) ---
20: X_cb = X.copy()
21: for col in cat_features:
22:     X_cb[col] = X_cb[col].astype(str)
23: 
24: # --- For XGBoost (Label Encoded) ---
25: X_xgb = X.copy()
26: for col in cat_features:
27:     le = LabelEncoder()
28:     X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
29: 
30: X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)
```

Plan:

`69:78:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py`

```python
69:     cats = X.skb.select(non_numeric)
70:     cat_features = cats.columns.to_list()
71:     # Preserve the original stringification of missing CSV categories even
72:     # on pandas versions where astype(str) leaves missing values intact.
73:     cat_strings = cats.astype(str).fillna("nan")
74:     X_cb = (
75:         X.drop(columns=cat_features)
76:         .skb.concat([cat_strings], axis=1)
77:         .reindex(columns=X.columns)
78:     )
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table categorical vocabulary.** Fold-local OrdinalEncoder replaces LabelEncoder fit before the hold-out; source has no external test vocabulary.

Original:

`25:30:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_0_sol2.py`

```python
25: X_xgb = X.copy()
26: for col in cat_features:
27:     le = LabelEncoder()
28:     X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
29: 
30: X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)
```

Plan:

`78:96:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py`

```python
78:     )
79: 
80:     # OrdinalEncoder gives the same sorted per-column codes as LabelEncoder
81:     # for known strings. Learn those codes on the outer training rows only,
82:     # rather than leaking the scored rows' vocabulary; unseen strings get -1.
83:     X_xgb = (
84:         X_cb.skb.apply(
85:             OrdinalEncoder(
86:                 handle_unknown="use_encoded_value",
87:                 unknown_value=-1,
88:                 dtype=np.int64,
89:             ).set_output(transform="pandas"),
90:             cols=non_numeric,
91:         )
92:         .reindex(columns=X.columns)
93:         .apply(pd.to_numeric, errors="coerce")
94:         .fillna(0)
95:     )
96: 
```

**Early stopping on scored rows.** Both source eval sets are the scored hold-out. Both plan branches use identical inner 20% splits, retaining each budget and patience.

Original:

`39:54:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_0_sol2.py`

```python
39: 
40: # 3. Baseline Model Training
41: # CatBoost
42: cb_model = CatBoostRegressor(
43:     iterations=1200,
44:     learning_rate=0.02,
45:     depth=4,
46:     l2_leaf_reg=5.0,
47:     subsample=0.8,
48:     random_seed=42,
49:     cat_features=cat_features,
50:     eval_metric="RMSE",
51:     early_stopping_rounds=50,
52:     verbose=False,
53: )
54: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`98:123:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py`

```python
98:     # and round limits, but reserve an inner 20% of the outer training rows
99:     # for early stopping so neither model sees the scored rows during fit.
100:     cb_parts = X_cb.skb.apply(
101:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
102:     )
103:     cb_pred = cb_parts["X"].skb.apply(
104:         CloneableCatBoostRegressor(
105:             iterations=1200,
106:             learning_rate=0.02,
107:             depth=4,
108:             l2_leaf_reg=5.0,
109:             subsample=0.8,
110:             random_seed=42,
111:             eval_metric="RMSE",
112:             verbose=False,
113:         ),
114:         y=cb_parts.get("y", y),
115:         fit_kwargs={
116:             # Pass the dtype-discovered names at fit time, rather than
117:             # hard-coding them or reading the CSV while building the plan.
118:             "cat_features": cat_features,
119:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
120:             "early_stopping_rounds": 50,
121:             "verbose": False,
122:         },
123:     )
```

Ablation labels must be compared to their own score, with the original five-decimal printing tolerance. The grid is sorted by score; row positions are not variant identities.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.658494447556685, 0.6567492885181495, 0.6518412099257843] [pass]
original score(s): [0.65949, 0.65841, 0.65798] [pass]
stratum score (best): [0.658494447556685] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Ablation 2 | 0.65849444755668496 | 0.65798 | +0.00051445 |
| Baseline | 0.65674928851814951 | 0.65949 | -0.00274071 |
| Ablation 1 | 0.65184120992578432 | 0.65841 | -0.00656879 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Ablation 2 (XGBoost On… ┆ 0.658494 │
│ variant:Full Ensemble (Baselin… ┆ 0.656749 │
│ variant:Ablation 1 (CatBoost O… ┆ 0.651841 │
```

All 3 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/ablation_2_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py`

### Replica and shared computation

Exactly four feature-set variants remain: Baseline (Full Manifold: SVD + NMF + KMeans); Ablation 1 (Without SVD & NMF Features); Ablation 2 (Without KMeans Cluster Distances); Ablation 3 (Without Any Geometric/Latent Features). Each uses the unchanged .5/.5 CatBoost/XGBoost ensemble and source 80/20 split. SVD cap=6, NMF cap=4/init=nndsvda/max_iter=400, KMeans requested k=4/8/16, batch=1024, max_iter=100, seed=42+actual_k, n_init=auto, and row minima are retained as separate nodes. Models retain the common 1200/1500 budgets and patience=50.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Capped KMeans dictionary semantics lost.** Source inserts all cluster outputs into a single dictionary. When two requested k values cap to the same actual_k, repeated output names coalesce into one feature block. The plan concatenates all three frames and preserves repeated columns. This boundary-specific defect is not evidence of score movement on the available Mercedes training file (3367 rows), but the source's data-dependent behavior was not fully translated.

Original:

`58:74:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py`

```python
58: # MiniBatchKMeans Cluster Distance Features
59: kmeans_features = {}
60: k_granularities = [4, 8, 16]
61: for k in k_granularities:
62:     actual_k = min(k, len(Z_train))
63:     kmeans = MiniBatchKMeans(
64:         n_clusters=actual_k,
65:         batch_size=1024,
66:         max_iter=100,
67:         random_state=42 + actual_k,
68:         n_init="auto",
69:     )
70:     dist_train = kmeans.fit_transform(Z_train)
71:     for c_idx in range(actual_k):
72:         kmeans_features[f"dist_kmeans_k{actual_k}_c{c_idx}"] = dist_train[:, c_idx]
73:     kmeans_features[f"dist_kmeans_k{actual_k}_min"] = dist_train.min(axis=1)
74: df_kmeans = pd.DataFrame(kmeans_features, index=X.index)
```

Plan:

`232:235:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py`

```python
232:     dist_4 = add_minimum_distance(Z.skb.apply(ClusterDistances(4), no_wrap=True))
233:     dist_8 = add_minimum_distance(Z.skb.apply(ClusterDistances(8), no_wrap=True))
234:     dist_16 = add_minimum_distance(Z.skb.apply(ClusterDistances(16), no_wrap=True))
235:     df_kmeans = dist_4.skb.concat([dist_8, dist_16], axis=1)
```

Proposed correction: After concatenating the three distance/minimum blocks, reproduce source repeated-key coalescing while preserving first insertion order and the final values, as train2_sol2.py already attempts for its geometry block.

### Leak fixes, side by side

**Median, scaling, one-hot and manifold fits on full table.** The original learns median fills, MinMaxScaler, OHE and each latent/cluster fit before the hold-out. Each plan estimator sits after mark_as_X and learns outer-training rows; fit_transform/transform paths and numerical hyperparameters are retained.

Original:

`20:37:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py`

```python
20: 
21: # 2. Geometric Feature Extraction
22: ohe_train_parts = []
23: if len(num_cols) > 0:
24:     scaler = MinMaxScaler(feature_range=(0, 1))
25:     X_num_clean = X[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
26:     X_num_scaled = scaler.fit_transform(X_num_clean)
27:     ohe_train_parts.append(X_num_scaled)
28: 
29: if len(cat_features) > 0:
30:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
31:     X_cat_str = X[cat_features].astype(str)
32:     X_cat_ohe = ohe.fit_transform(X_cat_str)
33:     ohe_train_parts.append(X_cat_ohe)
34: 
35: if len(ohe_train_parts) > 0:
36:     Z_train = np.hstack(ohe_train_parts)
37: else:
```

Plan:

`190:229:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py`

```python
190:     categorical_text = categorical.astype(str)
191:     has_numeric = numeric.shape[1] > 0
192:     has_categorical = categorical.shape[1] > 0
193: 
194:     # Fit imputation, scaling, and encoders on the fold's training rows rather
195:     # than on the whole table. Keep the original zero fill for all-missing columns.
196:     numeric_scaled = numeric.skb.apply(
197:         SimpleImputer(strategy="median", keep_empty_features=True).set_output(
198:             transform="pandas"
199:         ),
200:         no_wrap=True,
201:     ).skb.apply(
202:         MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
203:         no_wrap=True,
204:     )
205:     numeric_geometry = has_numeric.skb.if_else(numeric_scaled, numeric)
206: 
207:     categorical_ohe = categorical_text.skb.apply(
208:         OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
209:             transform="pandas"
210:         ),
211:         no_wrap=True,
212:     )
213:     categorical_geometry = has_categorical.skb.if_else(
214:         categorical_ohe, categorical_text
215:     )
216: 
217:     Z = numeric_geometry.skb.concat([categorical_geometry], axis=1)
218:     Z = (Z.shape[1] > 0).skb.if_else(Z, Z.assign(_zero=0.0))
219: 
220:     # Each learned feature block has its own node. The NMF clip and distance
221:     # minima are recorded separately from the estimators that learn the blocks.
222:     df_svd = Z.skb.apply(
223:         LatentFeatures(TruncatedSVD(random_state=42), 6, "latent_svd_"),
224:         no_wrap=True,
225:     )
226:     df_nmf = Z.clip(lower=0).skb.apply(
227:         LatentFeatures(
228:             NMF(init="nndsvda", max_iter=400, random_state=42), 4, "latent_nmf_"
229:         ),
```

**Full-table categorical vocabulary.** Sorted fold-local OrdinalEncoder replaces pre-split LabelEncoder; unknown values follow the explicit zero fallback.

Original:

`90:96:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py`

```python
90:     X_xgb = X_augmented.copy()
91:     for col in cat_features:
92:         le = LabelEncoder()
93:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
94:     X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)
95: 
96:     # Split
```

Plan:

`237:253:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py`

```python
237:     # OrdinalEncoder assigns the same sorted per-column codes as LabelEncoder
238:     # on fitted values. A common prefix preserves string ordering and sorts any
239:     # missing values retained by astype(str) last, as LabelEncoder would.
240:     # Unseen hold-out values now need a fallback because the vocabulary is fit
241:     # without the hold-out; route them to the model input's zero-fill value.
242:     ordinal_input = categorical_text.radd("0").fillna("1")
243:     ordinal_codes = ordinal_input.skb.apply(
244:         OrdinalEncoder(
245:             dtype=np.int64, handle_unknown="use_encoded_value", unknown_value=-1
246:         ).set_output(transform="pandas"),
247:         no_wrap=True,
248:     ).replace(-1, 0)
249:     categorical_codes = has_categorical.skb.if_else(ordinal_codes, categorical_text)
250: 
251:     variants = {
252:         "Baseline (Full Manifold: SVD + NMF + KMeans)": make_blend(
253:             X.skb.concat([df_svd, df_nmf, df_kmeans], axis=1),
```

**Early stopping on scored rows.** GetXY creates aligned inner eval sets in both model branches, retaining source model budgets and 50-round patience.

Original:

`103:117:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py`

```python
103: 
104:     # Fit CatBoost
105:     cb_model = CatBoostRegressor(
106:         iterations=1200,
107:         learning_rate=0.02,
108:         depth=4,
109:         l2_leaf_reg=5.0,
110:         subsample=0.8,
111:         random_seed=42,
112:         cat_features=cat_features,
113:         eval_metric="RMSE",
114:         early_stopping_rounds=50,
115:         verbose=False,
116:     )
117:     cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`118:147:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py`

```python
118:     # The original stopped on the scored hold-out. Keep the stopping patience,
119:     # but split off 20% of the outer training rows for early stopping instead.
120:     # Identical seeds and row order give both models the same inner split.
121:     cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
122:     xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
123: 
124:     cb_pred = cb_parts["X"].skb.apply(
125:         CloneableCatBoostRegressor(
126:             iterations=1200,
127:             learning_rate=0.02,
128:             depth=4,
129:             l2_leaf_reg=5.0,
130:             subsample=0.8,
131:             random_seed=42,
132:             eval_metric="RMSE",
133:             verbose=False,
134:         ),
135:         y=cb_parts.get("y", y),
136:         fit_kwargs={
137:             "cat_features": categorical_names,
138:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
139:             "early_stopping_rounds": 50,
140:             "verbose": False,
141:         },
142:     )
143: 
144:     xgb_fit = xgb_parts["X"]
145:     xgb_y_fit = xgb_parts.get("y", y)
146:     xgb_pred = xgb_fit.skb.apply(
147:         NativePredictionXGBRegressor(
```

All four per-label scores are needed; five-decimal source printing limits comparison precision. The KMeans issue concerns capped row counts, not a change to the requested k hyperparameters.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.658788615912623, 0.6571718834243696, 0.6567492885181495, 0.6560924967523893] [pass]
original score(s): [0.66026, 0.65931, 0.66069, 0.65949] [pass]
stratum score (best): [0.658788615912623] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Ablation 2 | 0.65878861591262305 | 0.66069 | -0.00190138 |
| Ablation 1 | 0.65717188342436961 | 0.65931 | -0.00213812 |
| Ablation 3 | 0.65674928851814951 | 0.65949 | -0.00274071 |
| Baseline | 0.65609249675238934 | 0.66026 | -0.00416750 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Ablation 2 (Without KM… ┆ 0.658789 │
│ variant:Ablation 1 (Without SV… ┆ 0.657172 │
│ variant:Ablation 3 (Without An… ┆ 0.656749 │
│ variant:Baseline (Full Manifol… ┆ 0.656092 │
```

All 4 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/ablation_3_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

### Replica and shared computation

Exactly four labeled variants: Full Baseline (All Components Enabled); Ablation 1 (Without Feature Hygiene); Ablation 2 (Without Freq & OOF Target Encodings); Ablation 3 (Without Multi-View Decompositions). Frequency and OOF-target columns are interleaved per source category. Decomposition cap=5, PCA/SVD seed42, FastICA max_iter=300/tol=.001, FactorAnalysis max_iter=200. CatBoost 1000/.03/depth4/l2=5/subsample=.8/seed42 and native-DMatrix XGBoost 1200/.015/depth3/subsample=.8/colsample=.7/alpha2/lambda5/seed42/hist are retained, both patience=50, blend=.5/.5.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Two learned feature filters fused in one node.** FeatureHygiene.fit performs both nunique-based constant selection and duplicate-column selection inside a single estimator. These are separate learned preprocessing operations in the source and need separate graph nodes for attribution.

Original:

`27:39:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

```python
27: 
28:     # --- A. Strict Feature Hygiene (Constant & Duplicate Columns Removal) ---
29:     if enable_hygiene:
30:         constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
31:         if constant_cols:
32:             X = X.drop(columns=constant_cols)
33:             cat_features = [c for c in cat_features if c not in constant_cols]
34: 
35:         dup_mask = X.T.duplicated(keep="first")
36:         duplicate_cols = X.columns[dup_mask].tolist()
37:         if duplicate_cols:
38:             X = X.drop(columns=duplicate_cols)
39:             cat_features = [c for c in cat_features if c not in duplicate_cols]
```

Plan:

`12:19:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

```python
12: class FeatureHygiene(TransformerMixin, BaseEstimator):
13:     def fit(self, X, y=None):
14:         nonconstant = X.loc[:, X.nunique(dropna=False) > 1]
15:         self.columns_ = nonconstant.columns[~nonconstant.T.duplicated(keep="first")]
16:         return self
17: 
18:     def transform(self, X):
19:         return X.loc[:, self.columns_]
```

Proposed correction: Split constant-column selection and duplicate-column selection into sequential fitted nodes; preserve X.T.duplicated(keep="first") semantics and original surviving order in each of the three hygiene-enabled variants.

**Added categorical missing-value fill.** Source frequency and OOF-target inputs use astype(str), as do OHE (L85), native CatBoost (L128:130), and LabelEncoder (L133:137). Plan L180 inserts a literal token before all blocks, for every enabled variant. This changes missing-value group membership, OHE inputs and label codes; source post-map fallback and final numeric zero fills remain distinct. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`57:65:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

```python
57: 
58:         for col in cat_features:
59:             # Frequency encoding
60:             freq = X[col].astype(str).value_counts(normalize=True)
61:             df_enc[f"{col}_freq"] = X[col].astype(str).map(freq).fillna(0)
62: 
63:             # Regularized OOF Target encoding
64:             col_str = X[col].astype(str)
65:             oof_te = np.zeros(len(X))
```

Plan:

`177:180:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

```python
177:     numeric = base.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
178:     # Preserve the original string representation of missing CSV categories
179:     # on pandas versions where astype(str) now preserves missing values.
180:     categorical = base.drop(columns=numeric.columns).astype(str).fillna("nan")
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Pre-split feature hygiene and encodings.** Both column filters, frequencies and smoothed OOF target maps move behind mark_as_X. The target encoder uses 5 shuffled inner folds, smooth_weight=10 and seed42 on outer-training rows only; scored rows no longer contribute either targets or global prior.

Original:

`27:70:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

```python
27: 
28:     # --- A. Strict Feature Hygiene (Constant & Duplicate Columns Removal) ---
29:     if enable_hygiene:
30:         constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
31:         if constant_cols:
32:             X = X.drop(columns=constant_cols)
33:             cat_features = [c for c in cat_features if c not in constant_cols]
34: 
35:         dup_mask = X.T.duplicated(keep="first")
36:         duplicate_cols = X.columns[dup_mask].tolist()
37:         if duplicate_cols:
38:             X = X.drop(columns=duplicate_cols)
39:             cat_features = [c for c in cat_features if c not in duplicate_cols]
40: 
41:     num_cols = [c for c in X.columns if c not in cat_features]
42:     engineered_blocks = []
43: 
44:     # Row-wise active counts
45:     if len(num_cols) > 0:
46:         df_counts = pd.DataFrame(index=X.index)
47:         df_counts["active_non_zero_count"] = (X[num_cols].fillna(0) != 0).sum(axis=1)
48:         df_counts["active_positive_count"] = (X[num_cols].fillna(0) > 0).sum(axis=1)
49:         engineered_blocks.append(df_counts)
50: 
51:     # --- B. Frequency & Out-Of-Fold Regularized Target Encodings ---
52:     if enable_target_freq_enc and len(cat_features) > 0:
53:         df_enc = pd.DataFrame(index=X.index)
54:         global_mean = float(np.mean(target))
55:         smooth_weight = 10.0
56:         kf_te = KFold(n_splits=5, shuffle=True, random_state=42)
57: 
58:         for col in cat_features:
59:             # Frequency encoding
60:             freq = X[col].astype(str).value_counts(normalize=True)
61:             df_enc[f"{col}_freq"] = X[col].astype(str).map(freq).fillna(0)
62: 
63:             # Regularized OOF Target encoding
64:             col_str = X[col].astype(str)
65:             oof_te = np.zeros(len(X))
66:             for tr_idx, val_idx in kf_te.split(X, target):
67:                 X_tr_col, y_tr = col_str.iloc[tr_idx], target[tr_idx]
68:                 stats = pd.DataFrame({"cat": X_tr_col, "target": y_tr}).groupby("cat")["target"].agg(["count", "mean"])
69:                 smoothed_map = (stats["count"] * stats["mean"] + smooth_weight * global_mean) / (stats["count"] + smooth_weight)
70:                 oof_te[val_idx] = col_str.iloc[val_idx].map(smoothed_map).fillna(global_mean)
```

Plan:

`182:208:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

```python
182:     empty = base.iloc[:, :0]
183:     counts = empty.assign(
184:         active_non_zero_count=(numeric_filled != 0).sum(axis=1),
185:         active_positive_count=(numeric_filled > 0).sum(axis=1),
186:     )
187:     counts = (numeric.shape[1] > 0).skb.if_else(counts, empty)
188: 
189:     blocks = [counts]
190:     if target_freq:
191:         freq = categorical.skb.apply(FrequencyEncoder(), no_wrap=True)
192:         target = categorical.skb.apply(OOFTargetEncoder(), y=y, no_wrap=True)
193:         # Reproduce the original interleaved feature order for each category.
194:         enc_names = (
195:             categorical.columns.to_numpy(dtype=object).reshape(-1, 1)
196:             + np.array(["_freq", "_oof_te"], dtype=object)
197:         ).ravel()
198:         blocks.append(freq.skb.concat([target], axis=1)[enc_names])
199: 
200:     if multiview:
201:         scaled = numeric_filled.skb.apply(
202:             FrameTransformer(StandardScaler()), no_wrap=True
203:         )
204:         one_hot = categorical.skb.apply(
205:             FrameTransformer(
206:                 OneHotEncoder(handle_unknown="ignore", sparse_output=False),
207:                 prefix="one_hot",
208:             ),
```

**Pre-split scaler/OHE/decompositions.** The same numeric zero fill, StandardScaler, OHE and four decomposition recipes are refit from outer-training rows in separate nodes.

Original:

`76:115:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

```python
76:     if enable_multiview_decomp:
77:         decomp_parts = []
78:         if len(num_cols) > 0:
79:             scaler = StandardScaler()
80:             X_num_scaled = scaler.fit_transform(X[num_cols].fillna(0))
81:             decomp_parts.append(X_num_scaled)
82: 
83:         if len(cat_features) > 0:
84:             ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
85:             X_cat_ohe = ohe.fit_transform(X[cat_features].astype(str))
86:             decomp_parts.append(X_cat_ohe)
87: 
88:         if len(decomp_parts) > 0:
89:             Z = np.hstack(decomp_parts)
90:             n_comp = min(5, max(2, Z.shape[1] - 1)) if Z.shape[1] > 1 else 1
91:             df_decomp = {}
92: 
93:             # PCA
94:             pca = PCA(n_components=n_comp, random_state=42)
95:             pca_feats = pca.fit_transform(Z)
96:             for i in range(n_comp):
97:                 df_decomp[f"latent_pca_{i}"] = pca_feats[:, i]
98: 
99:             # TruncatedSVD
100:             svd = TruncatedSVD(n_components=n_comp, random_state=42)
101:             svd_feats = svd.fit_transform(Z)
102:             for i in range(n_comp):
103:                 df_decomp[f"latent_svd_{i}"] = svd_feats[:, i]
104: 
105:             # FastICA
106:             ica = FastICA(n_components=n_comp, random_state=42, max_iter=300, tol=1e-3)
107:             ica_feats = ica.fit_transform(Z)
108:             for i in range(n_comp):
109:                 df_decomp[f"latent_ica_{i}"] = ica_feats[:, i]
110: 
111:             # Factor Analysis
112:             fa = FactorAnalysis(n_components=n_comp, random_state=42, max_iter=200)
113:             fa_feats = fa.fit_transform(Z)
114:             for i in range(n_comp):
115:                 df_decomp[f"latent_fa_{i}"] = fa_feats[:, i]
```

Plan:

`210:245:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

```python
210:         )
211:         Z = scaled.skb.concat([one_hot], axis=1)
212:         pca = Z.skb.apply(
213:             FrameTransformer(PCA(random_state=42), prefix="latent_pca", latent=True),
214:             no_wrap=True,
215:         )
216:         svd = Z.skb.apply(
217:             FrameTransformer(
218:                 TruncatedSVD(random_state=42), prefix="latent_svd", latent=True
219:             ),
220:             no_wrap=True,
221:         )
222:         ica = Z.skb.apply(
223:             FrameTransformer(
224:                 FastICA(random_state=42, max_iter=300, tol=1e-3),
225:                 prefix="latent_ica",
226:                 latent=True,
227:             ),
228:             no_wrap=True,
229:         )
230:         fa = Z.skb.apply(
231:             FrameTransformer(
232:                 FactorAnalysis(random_state=42, max_iter=200),
233:                 prefix="latent_fa",
234:                 latent=True,
235:             ),
236:             no_wrap=True,
237:         )
238:         blocks.extend([pca, svd, ica, fa])
239: 
240:     raw_cb = numeric.skb.concat([categorical], axis=1).reindex(columns=base.columns)
241:     X_cb = raw_cb.skb.concat([*blocks], axis=1)
242: 
243:     # Per-column ordinal codes match LabelEncoder on the observed strings.
244:     # The old full-table fit leaked the validation vocabulary; unseen values
245:     # now receive -1 rather than changing the fold's learned codes.
```

**Early stopping on scored rows.** Both branches use GetXY for their aligned inner evaluation split with the source budgets and patience.

Original:

`150:164:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py`

```python
150: 
151:     # CatBoost
152:     cb_model = CatBoostRegressor(
153:         iterations=1000,
154:         learning_rate=0.03,
155:         depth=4,
156:         l2_leaf_reg=5.0,
157:         subsample=0.8,
158:         random_seed=42,
159:         cat_features=cat_features,
160:         early_stopping_rounds=50,
161:         verbose=False,
162:     )
163:     cb_model.fit(X_tr_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
164:     preds_cb = cb_model.predict(X_val_cb)
```

Plan:

`268:295:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py`

```python
268: 
269:     # The original early-stopped on the scored hold-out. Use the same split
270:     # fraction and seed inside the outer training rows instead. Both boosters
271:     # get the same inner rows because their views have the same row order.
272:     cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
273:     xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
274: 
275:     cb_pred = cb_parts["X"].skb.apply(
276:         CloneableCatBoostRegressor(
277:             iterations=1000,
278:             learning_rate=0.03,
279:             depth=4,
280:             l2_leaf_reg=5.0,
281:             subsample=0.8,
282:             random_seed=42,
283:             verbose=False,
284:         ),
285:         y=cb_parts.get("y", y),
286:         fit_kwargs={
287:             "cat_features": cat_features,
288:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
289:             "early_stopping_rounds": 50,
290:             "verbose": False,
291:         },
292:     )
293:     xgb_pred = xgb_parts["X"].skb.apply(
294:         NativePredictionXGBRegressor(
295:             n_estimators=1200,
```

Per-label comparisons are mandatory; the source prints five decimals. Helpers build graphs in Python; they are not deferred opaque feature-engineering functions. The fused FeatureHygiene estimator remains the visibility defect.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6588012732829697, 0.6560539402143066, 0.655573198575027, 0.6551806051220781] [pass]
original score(s): [0.65511, 0.65753, 0.65833, 0.65915] [pass]
stratum score (best): [0.6588012732829697] [pass]
```

Variant comparison by label (source prints five decimals; rounding tolerance is `0.000005`):

| Variant | Skrub R² | Original R² | Delta |
| --- | ---: | ---: | ---: |
| Ablation 2 | 0.65880127328296967 | 0.65833 | +0.00047127 |
| Baseline | 0.65605394021430663 | 0.65511 | +0.00094394 |
| Ablation 1 | 0.65557319857502705 | 0.65753 | -0.00195680 |
| Ablation 3 | 0.6551806051220781 | 0.65915 | -0.00396939 |

The raw harness parser can mistake `Delta R2` for a score or miss `R2 =`/table rows. This review extracts the actual labeled R² results; deltas printed by the source are not scores.

This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 

Stratum printed variant rows (its table rounds scores; the best score above is full precision):

```text
│ variant:Ablation 2 (Without Fr… ┆ 0.658801 │
│ variant:Full Baseline (All Com… ┆ 0.656054 │
│ variant:Ablation 1 (Without Fe… ┆ 0.655573 │
│ variant:Ablation 3 (Without Mu… ┆ 0.655181 │
```

All 4 variants agree at the six-decimal table precision: **True**. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/init_code_1_sol2.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_1_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py`

### Replica and shared computation

LightGBM hyperparameters remain n_estimators=1000, learning_rate=.01, depth=4, leaves=15, subsample=.8, colsample=.7, alpha=1, lambda=2, min_child_samples=20, seed=42, verbose=-1. Raw-column order is restored before appending numeric-only PCA(10), FastICA(10,max_iter=1000), TruncatedSVD(10), all seeded 42, in that exact order. The numeric model matrix remains float64. Source FeatureUnion is exposed as three estimator nodes.

No static faithfulness or graph-visibility defect was identified. The permitted changes are the leak fixes below and removal of output-only work. The completed runtime evidence below confirms plain-skrub execution and source-score comparison; Stratum reproduces the score.

### Leak fixes, side by side

**Full-table label vocabulary.** LabelEncoder fit on all training-file rows becomes lexical OrdinalEncoder fit after the outer X mark. Known strings retain sorted-code semantics; hold-out-only categories have an explicit unknown fallback.

Original:

`21:27:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_1_sol2.py`

```python
21: # Encode categorical columns using LabelEncoder
22: X_encoded = X.copy()
23: for col in categorical_cols:
24:     le = LabelEncoder()
25:     X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
26: 
27: # Ensure all columns are numeric
```

Plan:

`54:74:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py`

```python
54:     # categories seen only at validation get -1.
55:     encoder = ColumnTransformer(
56:         [
57:             (
58:                 "categorical",
59:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
60:                 make_column_selector(dtype_exclude=["number", "bool"]),
61:             )
62:         ],
63:         remainder="passthrough",
64:         verbose_feature_names_out=False,
65:     ).set_output(transform="pandas")
66: 
67:     encoded = typed.skb.apply(encoder, no_wrap=True, unsupervised=True)
68:     encoded = (
69:         encoded.reindex(columns=X.columns)
70:         .apply(pd.to_numeric, errors="coerce")
71:         .fillna(0)
72:         .astype(np.float64)
73:     )
74: 
```

**Early stopping on the scored hold-out.** The 50-round patience and 1000-round budget stay intact. GetXY draws an inner 20% from the outer training rows; it does not reuse the scored hold-out.

Original:

`67:73:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_1_sol2.py`

```python
67: model.fit(
68:     X_tr_feat,
69:     y_train,
70:     eval_set=[(X_va_feat, y_val)],
71:     callbacks=[lgb.early_stopping(50, verbose=False)],
72: )
73: 
```

Plan:

`98:108:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py`

```python
98: 
99:     # The original early-stopped on the rows it scored. Keep the 50-round
100:     # patience, but draw the eval set from the outer training rows instead.
101:     parts = features.skb.apply(
102:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
103:     )
104:     X_fit, X_val = parts["X"], parts["X_val"]
105:     # These nodes select rows from the raw target without changing its values.
106:     y_fit, y_val = parts["y"], parts["y_val"]
107: 
108:     model = lgb.LGBMRegressor(
```

Dropped test-only prediction and submission code is outside the scored path: its independent test encoder was created only after the validation score. No test categories contributed to the source validation encoding, so removing that branch is legitimate here.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6591581785818424] [pass]
original score(s): [0.6557934297966245] [pass]
stratum score (best): [0.6591581785818424] [pass]
comparison: 0.6591581785818424 vs 0.6557934297966245  delta +0.00336475  (DIFFERENT)
```

Raw R² delta (skrub minus original): `+0.0033647487852179747`. 
The source/plan differences identified above are permitted fold-local preprocessing and/or scored-set early-stopping repairs. Those changes explain why matching the original score is not required; no additional scored-computation difference was found. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/init_code_2_sol2.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_2_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py`

### Replica and shared computation

Native XGBoost DMatrix path and all-retained-round Booster.predict behavior are preserved by DMatrixRegressor. Objective=squarederror, metric=rmse, lr=.008, depth=3, subsample=.75, colsample=.7, alpha=2, lambda=5, seed=42, hist, 1500 rounds, patience=50 are retained. The test-table vocabulary is retained through FoldLabelEncoder.fit_transform_kwargs; column order and numeric coercion/fill remain explicit.

No static faithfulness or graph-visibility defect was identified. The permitted changes are the leak fixes below and removal of output-only work. The completed runtime evidence below confirms plain-skrub execution and source-score comparison; Stratum reproduces the score.

### Leak fixes, side by side

**Full-table label vocabulary.** The source sorted union of train+test labels becomes outer-training+test labels, excluding the scored rows while retaining the legitimate external test reference.

Original:

`36:47:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_2_sol2.py`

```python
36: for col in categorical_cols:
37:     le = LabelEncoder()
38:     if X_test is not None and col in X_test.columns:
39:         combined_vals = list(
40:             set(X[col].astype(str)).union(set(X_test[col].astype(str)))
41:         )
42:         le.fit(combined_vals)
43:         X_encoded[col] = le.transform(X_encoded[col].astype(str))
44:         X_test_encoded[col] = le.transform(X_test_encoded[col].astype(str))
45:     else:
46:         X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
47: 
```

Plan:

`97:111:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py`

```python
97:     #    A label found only in those rows gets the reserved code -1.
98:     nonnumeric = s.filter(lambda col: not pd.api.types.is_numeric_dtype(col))
99:     categorical = X.skb.select(nonnumeric).astype(str)
100:     shared_columns = test_data.columns.intersection(categorical.columns, sort=False)
101:     test_values = test_data[shared_columns].astype(str)
102:     encoded = categorical.skb.apply(
103:         FoldLabelEncoder(),
104:         no_wrap=True,
105:         fit_transform_kwargs={"test_values": test_values},
106:     )
107:     features = (
108:         X.drop(columns=categorical.columns)
109:         .skb.concat([encoded], axis=1)
110:         .reindex(columns=X.columns)
111:         .apply(pd.to_numeric, errors="coerce")
```

**Early stopping on scored rows.** The original 1500-round budget and 50-round patience remain; eval rows now come from the outer training fold via GetXY.

Original:

`69:77:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_2_sol2.py`

```python
69:     "max_depth": 3,
70:     "subsample": 0.75,
71:     "colsample_bytree": 0.7,
72:     "alpha": 2.0,
73:     "lambda": 5.0,
74:     "random_state": 42,
75:     "tree_method": "hist",
76: }
77: 
```

Plan:

`115:144:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py`

```python
115:     #    The original early-stopped on the scored rows. Keep the 50-round
116:     #    patience and 1,500-round cap, but use an inner 80/20 split instead.
117:     parts = features.skb.apply(GetXY(), y=y, no_wrap=True)
118:     X_fit, y_fit = parts["X"], parts.get("y", y)
119:     X_val, y_val = parts["X_val"], parts["y_val"]
120: 
121:     pred = X_fit.skb.apply(
122:         DMatrixRegressor(
123:             objective="reg:squarederror",
124:             eval_metric="rmse",
125:             learning_rate=0.008,
126:             max_depth=3,
127:             subsample=0.75,
128:             colsample_bytree=0.7,
129:             reg_alpha=2.0,
130:             reg_lambda=5.0,
131:             random_state=42,
132:             tree_method="hist",
133:             n_estimators=1500,
134:             early_stopping_rounds=50,
135:         ),
136:         y=y_fit,
137:         fit_kwargs={
138:             "eval_set": [(X_fit, y_fit), (X_val, y_val)],
139:             "verbose": False,
140:         },
141:     )
142: 
143:     # 4. Score R² on the original holdout, using the splitter on mark_as_X.
144:     if __name__ == "__main__":
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.658494447556685] [pass]
original score(s): [0.6579828474078695] [pass]
stratum score (best): [0.658494447556685] [pass]
comparison: 0.658494447556685 vs 0.6579828474078695  delta +0.0005116  (close)
```

Raw R² delta (skrub minus original): `+0.0005116001488154609`. 
The source/plan differences identified above are permitted fold-local preprocessing and/or scored-set early-stopping repairs. Those changes explain why matching the original score is not required; no additional scored-computation difference was found. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/init_code_3_sol2.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_3_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py`

### Replica and shared computation

The native categorical CatBoost model is preserved: 1200 iterations, lr=.02, depth=4, l2=5, subsample=.8, random_seed=42, RMSE, patience=50, verbose=False. Only nonnumeric columns are cast to strings, in original column order. cat_features is passed through fit_kwargs instead of being frozen at graph construction; the clone subclass changes cloning only.

No static faithfulness or graph-visibility defect was identified. The permitted changes are the leak fixes below and removal of output-only work. The completed runtime evidence below confirms plain-skrub execution and source-score comparison; Stratum reproduces the score.

### Leak fixes, side by side

**Early stopping on scored rows.** The source scored its eval_set. GetXY reserves 20% of outer-training rows and passes eval_set/patience through fit_kwargs. The raw y mark and model prediction domain stay unchanged.

Original:

`31:46:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_3_sol2.py`

```python
31: # Initialize CatBoostRegressor with native categorical support
32: model = CatBoostRegressor(
33:     iterations=1200,
34:     learning_rate=0.02,
35:     depth=4,
36:     l2_leaf_reg=5.0,
37:     subsample=0.8,
38:     random_seed=42,
39:     cat_features=cat_features,
40:     eval_metric="RMSE",
41:     early_stopping_rounds=50,
42:     verbose=False,
43: )
44: 
45: # Fit model
46: model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
```

Plan:

`79:88:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py`

```python
79:     # The original early-stopped on the scored hold-out. Instead, reserve 20%
80:     # of the outer training rows for early stopping. GetXY selects rows from
81:     # the raw target without changing its values or the prediction scale.
82:     parts = features.skb.apply(GetXY(), y=y, no_wrap=True)
83:     pred = record_model(
84:         parts["X"],
85:         parts.get("y", y),
86:         parts["X_val"],
87:         parts["y_val"],
88:         cat_features,
```

The optional test branch affects only predictions/submission in this source; dropping it is legitimate. There is no full-table fitted preprocessing vocabulary in the native-categorical source.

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
## 2/init_code_4_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_4_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py`

### Replica and shared computation

The outer hold-out, float64 matrix, drop_first dummy convention, two native stacking members, RobustScaler settings, PCA component counts (25 for ElasticNetCV, 20 for KernelRidge), ElasticNetCV l1_ratio=[.1,.5,.9]/cv=5/seed=42, RBF KernelRidge(alpha=1,gamma=.01), final ElasticNetCV(cv=5,seed=42), stack cv=5 and n_jobs=-1 are retained.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test vocabulary removed.** Source pd.get_dummies receives concatenated training and test rows before selecting the training block. The plan reads only train.csv and DummyVocabulary.fit sees only outer-training rows. Excluding the scored rows is an allowed leak fix; deleting the external test categories additionally changes dummy columns, the drop_first reference, and PCA/model inputs. A comment calling test categories a leak does not authorize that extra change.

Original:

`22:31:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_4_sol2.py`

```python
22: if test_df is not None:
23:     X_test_raw = (
24:         test_df.drop(columns=["ID"]) if "ID" in test_df.columns else test_df.copy()
25:     )
26:     combined = pd.concat([X_train_raw, X_test_raw], axis=0, ignore_index=True)
27:     combined_encoded = pd.get_dummies(combined, drop_first=True)
28:     X_encoded = combined_encoded.iloc[: len(train_df)].values.astype(np.float64)
29:     X_test_encoded = combined_encoded.iloc[len(train_df) :].values.astype(
30:         np.float64
31:     )
```

Plan:

`32:46:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py`

```python
32:     # 1. Load data lazily. The test-file branch and submission output are omitted.
33:     data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
34: 
35:     # 2. Mark the raw target and reproduce the original 80/20 hold-out.
36:     y = data["y"].skb.mark_as_y()
37:     X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
38:         cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
39:         split_kwargs={},
40:     )
41: 
42:     # 3. Learn the dummy vocabulary on the training rows only, rather than
43:     #    leaking categories from the hold-out and optional test table.
44:     X_categories = X.skb.apply(DummyVocabulary(), no_wrap=True)
45:     X_encoded = X_categories.skb.apply_func(pd.get_dummies, drop_first=True)
46:     features = X_encoded.to_numpy(dtype=np.float64)
```

Proposed correction: Fit the dummy vocabulary on outer-training plus the original test table, retaining source dummy names/order/drop_first semantics while excluding scored rows.

**Preprocessing hidden inside the native stack.** The conversion faithfully retains RobustScaler/PCA inside Pipeline objects handed to one StackingRegressor node. Consequently those learned preprocessing operations cannot be measured separately by the DataOps graph. This is a graph-visibility defect under the user's explicit requirement, independent of whether native stack predictions match.

Original:

`44:81:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_4_sol2.py`

```python
44: base_models = [
45:     (
46:         "elastic",
47:         Pipeline(
48:             [
49:                 ("scaler", RobustScaler()),
50:                 ("pca", PCA(n_components=25, random_state=42)),
51:                 (
52:                     "reg",
53:                     ElasticNetCV(
54:                         l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=42
55:                     ),
56:                 ),
57:             ]
58:         ),
59:     ),
60:     (
61:         "kernel_ridge",
62:         Pipeline(
63:             [
64:                 ("scaler", RobustScaler()),
65:                 ("pca", PCA(n_components=20, random_state=42)),
66:                 ("reg", KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01)),
67:             ]
68:         ),
69:     ),
70: ]
71: 
72: # Stacking Regressor
73: stacking_reg = StackingRegressor(
74:     estimators=base_models,
75:     final_estimator=ElasticNetCV(cv=5, random_state=42),
76:     cv=5,
77:     n_jobs=-1,
78: )
79: 
80: # Fit model
81: stacking_reg.fit(X_train, y_train)
```

Plan:

`48:81:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py`

```python
48:     # Keep scaling and PCA inside each base pipeline so stacking refits them
49:     # on its own internal training folds when generating out-of-fold predictions.
50:     base_models = [
51:         (
52:             "elastic",
53:             Pipeline(
54:                 [
55:                     ("scaler", RobustScaler()),
56:                     ("pca", PCA(n_components=25, random_state=42)),
57:                     (
58:                         "reg",
59:                         ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=42),
60:                     ),
61:                 ]
62:             ),
63:         ),
64:         (
65:             "kernel_ridge",
66:             Pipeline(
67:                 [
68:                     ("scaler", RobustScaler()),
69:                     ("pca", PCA(n_components=20, random_state=42)),
70:                     ("reg", KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01)),
71:                 ]
72:             ),
73:         ),
74:     ]
75:     model = StackingRegressor(
76:         estimators=base_models,
77:         final_estimator=ElasticNetCV(cv=5, random_state=42),
78:         cv=5,
79:         n_jobs=-1,
80:     )
81:     pred = features.skb.apply(model, y=y)
```

Proposed correction: Expose each of the five inner stacking folds, their own RobustScaler/PCA/model nodes, the OOF assembly, and the full-outer-training inference members. Preserve native StackingRegressor row order, its default unshuffled inner KFold, and final ElasticNetCV; do not move a single fitted scaler/PCA ahead of the inner folds.

### Leak fixes, side by side

**Full-table dummy vocabulary.** The vocabulary is now fitted after mark_as_X; this removes the scored hold-out contribution. That part is permitted, but the additional test deletion above is not.

Original:

`22:31:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_4_sol2.py`

```python
22: if test_df is not None:
23:     X_test_raw = (
24:         test_df.drop(columns=["ID"]) if "ID" in test_df.columns else test_df.copy()
25:     )
26:     combined = pd.concat([X_train_raw, X_test_raw], axis=0, ignore_index=True)
27:     combined_encoded = pd.get_dummies(combined, drop_first=True)
28:     X_encoded = combined_encoded.iloc[: len(train_df)].values.astype(np.float64)
29:     X_test_encoded = combined_encoded.iloc[len(train_df) :].values.astype(
30:         np.float64
31:     )
```

Plan:

`17:28:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py`

```python
17:     def fit(self, X, y=None):
18:         categorical = X.select_dtypes(include=["object", "string", "category"])
19:         self.category_dtypes_ = (
20:             categorical.apply(lambda column: column.astype("category").dtype).to_dict()
21:             if categorical.shape[1]
22:             else {}
23:         )
24:         return self
25: 
26:     def transform(self, X):
27:         # Unseen values become missing, which get_dummies encodes as all zeros.
28:         return X.astype(self.category_dtypes_)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6057012324629978] [pass]
original score(s): [0.6057665718308285] [pass]
stratum score (best): [0.6057012324629978] [pass]
comparison: 0.6057012324629978 vs 0.6057665718308285  delta -6.53394e-05  (close)
```

Raw R² delta (skrub minus original): `-6.5339367830707928e-05`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train0_0_sol2.py — ACCEPT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train0_0_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py`

### Replica and shared computation

The native categorical CatBoost model is preserved: 1200 iterations, lr=.02, depth=4, l2=5, subsample=.8, random_seed=42, RMSE, patience=50, verbose=False. Only nonnumeric columns are cast to strings, in original column order. cat_features is passed through fit_kwargs instead of being frozen at graph construction; the clone subclass changes cloning only.

No static faithfulness or graph-visibility defect was identified. The permitted changes are the leak fixes below and removal of output-only work. The completed runtime evidence below confirms plain-skrub execution and source-score comparison; Stratum reproduces the score.

### Leak fixes, side by side

**Early stopping on scored rows.** The source scored its eval_set. GetXY reserves 20% of outer-training rows and passes eval_set/patience through fit_kwargs. The raw y mark and model prediction domain stay unchanged.

Original:

`31:46:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train0_0_sol2.py`

```python
31: # Initialize CatBoostRegressor with native categorical support
32: model = CatBoostRegressor(
33:     iterations=1200,
34:     learning_rate=0.02,
35:     depth=4,
36:     l2_leaf_reg=5.0,
37:     subsample=0.8,
38:     random_seed=42,
39:     cat_features=cat_features,
40:     eval_metric="RMSE",
41:     early_stopping_rounds=50,
42:     verbose=False,
43: )
44: 
45: # Fit model
46: model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
```

Plan:

`52:77:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py`

```python
52:     # The original early-stopped on the scored hold-out. Keep the 50-round
53:     # patience, but reserve an inner 20% of the training rows for early stopping.
54:     split = features.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
55: 
56:     # Select the raw labels aligned to the inner fit rows. No target values are
57:     # transformed, and scoring still uses the original mark_as_y node.
58:     y = split.get("y", y)
59:     model = CloneableCatBoostRegressor(
60:         iterations=1200,
61:         learning_rate=0.02,
62:         depth=4,
63:         l2_leaf_reg=5.0,
64:         subsample=0.8,
65:         random_seed=42,
66:         eval_metric="RMSE",
67:         verbose=False,
68:     )
69:     pred = split["X"].skb.apply(
70:         model,
71:         y=y,
72:         fit_kwargs={
73:             "cat_features": cat_features,
74:             "eval_set": (split["X_val"], split["y_val"]),
75:             "early_stopping_rounds": 50,
76:             "verbose": False,
77:         },
```

The optional test branch affects only predictions/submission in this source; dropping it is legitimate. There is no full-table fitted preprocessing vocabulary in the native-categorical source.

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
## 2/train2_improve0_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

### Replica and shared computation

Raw-then-engineered ordering is retained: row_stat_sum/mean/std/zeros, SVD cap6, NMF cap4/init=nndsvda/max_iter400, PCA cap6, ICA cap4/max_iter500/tol=.001, all seed42. Population row std and np.isclose zero counting remain separate recorded ops. UnionLabelEncoder retains outer-training+test categories, and its fit_transform kwargs are correctly routed. Native DMatrix and all-retained-tree prediction are retained. The common CatBoost1200/XGBoost1500 parameter sets, patience50 and .5/.5 blend remain.

This plan is rejected for the added categorical missing-token imputation documented below. Its former static-pass status is superseded; matching scores on null-free inputs do not clear this defect.

**Added categorical missing-value fill.** The source sends astype(str) values directly to OHE (source L53:61), CatBoost (L137:145) and train/test LabelEncoder (L156:170). The plan adds fillna("nan") both to fold categorical_strings (L131) and external test_categories (L198). This changes OHE categories/order and latent inputs, plus raw CatBoost missingness. The source test-reference LabelEncoder call uses a list union and already coerces NaN to a Unicode "nan" label; the direct-Series label-code counterexample does not apply to that branch. Its no-reference fallback remains a direct-Series call. Source numeric zero filling occurs after encoding and cannot restore changed OHE or native-category inputs. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`53:61:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

```python
53: if len(cat_features) > 0:
54:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
55:     X_cat_str = X[cat_features].astype(str)
56:     X_cat_ohe = ohe.fit_transform(X_cat_str)
57:     ohe_train_parts.append(X_cat_ohe)
58: 
59:     if X_test is not None:
60:         X_test_cat_str = X_test[cat_features].astype(str)
61:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
```

Plan:

`130:131:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

```python
130:     # Preserve the original string representation of missing CSV categories.
131:     categorical_strings = categorical.astype(str).fillna("nan")
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table numeric imputation, scaling and OHE.** The same median then zero fill, MinMaxScaler range0..1 and OHE now fit outer-training rows.

Original:

`43:65:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

```python
43:     scaler = MinMaxScaler(feature_range=(0, 1))
44:     X_num_clean = X[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
45:     X_num_scaled = scaler.fit_transform(X_num_clean)
46:     ohe_train_parts.append(X_num_scaled)
47: 
48:     if X_test is not None:
49:         X_test_num_clean = X_test[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
50:         X_test_num_scaled = scaler.transform(X_test_num_clean)
51:         ohe_test_parts.append(X_test_num_scaled)
52: 
53: if len(cat_features) > 0:
54:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
55:     X_cat_str = X[cat_features].astype(str)
56:     X_cat_ohe = ohe.fit_transform(X_cat_str)
57:     ohe_train_parts.append(X_cat_ohe)
58: 
59:     if X_test is not None:
60:         X_test_cat_str = X_test[cat_features].astype(str)
61:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
62:         ohe_test_parts.append(X_test_cat_ohe)
63: 
64: if len(ohe_train_parts) > 0:
65:     Z_train = np.hstack(ohe_train_parts)
```

Plan:

`133:163:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

```python
133:     numeric_clean = numeric.skb.apply(
134:         SimpleImputer(strategy="median", keep_empty_features=True).set_output(
135:             transform="pandas"
136:         ),
137:         no_wrap=True,
138:     )
139:     numeric_scaled = numeric_clean.skb.apply(
140:         MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
141:         no_wrap=True,
142:     )
143:     categorical_ohe = categorical_strings.skb.apply(
144:         OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
145:             transform="pandas"
146:         ),
147:         no_wrap=True,
148:     )
149:     numeric_block = has_numeric.skb.if_else(numeric_scaled, empty)
150:     categorical_block = has_categorical.skb.if_else(categorical_ohe, empty)
151:     latent_input = (has_numeric | has_categorical).skb.if_else(
152:         concat([numeric_block, categorical_block], axis=1),
153:         empty.assign(_zero=0.0),
154:     )
155: 
156:     z = latent_input.to_numpy()
157:     row_summary = empty.assign(
158:         row_stat_sum=z.skb.apply_func(np.sum, axis=1),
159:         row_stat_mean=z.skb.apply_func(np.mean, axis=1),
160:         row_stat_std=z.skb.apply_func(np.std, axis=1),
161:         row_stat_zeros=z.skb.apply_func(np.isclose, 0.0).skb.apply_func(
162:             np.sum, axis=1
163:         ),
```

**Full-table decompositions.** Each decomposition is refit per fold using the same cap formula, constructor parameters and training fit_transform behavior.

Original:

`87:127:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

```python
87: n_comp_svd = min(6, max(2, Z_train.shape[1] - 1)) if Z_train.shape[1] > 1 else 1
88: svd = TruncatedSVD(n_components=n_comp_svd, random_state=42)
89: svd_train = svd.fit_transform(Z_train)
90: for i in range(n_comp_svd):
91:     geom_features_train[f"latent_svd_{i}"] = svd_train[:, i]
92: 
93: if Z_test is not None:
94:     svd_test = svd.transform(Z_test)
95:     for i in range(n_comp_svd):
96:         geom_features_test[f"latent_svd_{i}"] = svd_test[:, i]
97: 
98: # 3. Dense latent topic components via NMF (Non-negative Matrix Factorization)
99: n_comp_nmf = min(4, max(2, Z_train.shape[1] - 1)) if Z_train.shape[1] > 1 else 1
100: nmf = NMF(n_components=n_comp_nmf, init="nndsvda", max_iter=400, random_state=42)
101: nmf_train = nmf.fit_transform(np.clip(Z_train, 0, None))
102: for i in range(n_comp_nmf):
103:     geom_features_train[f"latent_nmf_{i}"] = nmf_train[:, i]
104: 
105: if Z_test is not None:
106:     nmf_test = nmf.transform(np.clip(Z_test, 0, None))
107:     for i in range(n_comp_nmf):
108:         geom_features_test[f"latent_nmf_{i}"] = nmf_test[:, i]
109: 
110: # 4. Orthogonal Variance Latent Components via PCA
111: n_comp_pca = min(6, max(2, Z_train.shape[1] - 1)) if Z_train.shape[1] > 1 else 1
112: pca = PCA(n_components=n_comp_pca, random_state=42)
113: pca_train = pca.fit_transform(Z_train)
114: for i in range(n_comp_pca):
115:     geom_features_train[f"latent_pca_{i}"] = pca_train[:, i]
116: 
117: if Z_test is not None:
118:     pca_test = pca.transform(Z_test)
119:     for i in range(n_comp_pca):
120:         geom_features_test[f"latent_pca_{i}"] = pca_test[:, i]
121: 
122: # 5. Statistically Independent Signal Components via FastICA
123: n_comp_ica = min(4, max(2, Z_train.shape[1] - 1)) if Z_train.shape[1] > 1 else 1
124: ica = FastICA(n_components=n_comp_ica, max_iter=500, random_state=42, tol=1e-3)
125: ica_train = ica.fit_transform(Z_train)
126: for i in range(n_comp_ica):
127:     geom_features_train[f"latent_ica_{i}"] = ica_train[:, i]
```

Plan:

`176:201:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

```python
176:     )
177:     pca = latent_input.skb.apply(
178:         LatentComponents(PCA(random_state=42), 6, "latent_pca_"),
179:         no_wrap=True,
180:     )
181:     ica = latent_input.skb.apply(
182:         LatentComponents(
183:             FastICA(max_iter=500, random_state=42, tol=1e-3), 4, "latent_ica_"
184:         ),
185:         no_wrap=True,
186:     )
187:     geometry = concat([row_summary, svd, nmf, pca, ica], axis=1)
188: 
189:     cb_raw = concat([numeric, categorical_strings], axis=1)[X.columns]
190:     cb_features = concat([cb_raw, geometry], axis=1)
191: 
192:     # Only test columns that exist contribute labels. Reindex after casting so
193:     # an absent column doesn't introduce the literal category "nan".
194:     shared_cat_cols = categorical.columns.intersection(test_data.columns, sort=False)
195:     test_categories = (
196:         test_data[shared_cat_cols]
197:         .astype(str)
198:         .fillna("nan")
199:         .reindex(columns=categorical.columns)
200:     )
201:     # A value appearing only on the scored rows is now unknown, not something
```

**Full-table label vocabulary.** UnionLabelEncoder retains the legitimate external test reference but removes scored outer rows.

Original:

`156:166:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

```python
156: for col in cat_features:
157:     le = LabelEncoder()
158:     if X_test is not None and col in X_test.columns:
159:         combined_vals = list(
160:             set(X[col].astype(str)).union(set(X_test[col].astype(str)))
161:         )
162:         le.fit(combined_vals)
163:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
164:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
165:     else:
166:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
```

Plan:

`203:217:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

```python
203:     # for the training/test vocabulary.
204:     encoded_categories = categorical_strings.skb.apply(
205:         UnionLabelEncoder(),
206:         no_wrap=True,
207:         fit_transform_kwargs={"test_categories": test_categories},
208:     )
209:     xgb_raw = concat(
210:         [numeric, has_categorical.skb.if_else(encoded_categories, empty)], axis=1
211:     )[X.columns]
212:     xgb_features = (
213:         concat([xgb_raw, geometry], axis=1)
214:         .apply(pd.to_numeric, errors="coerce")
215:         .fillna(0)
216:     )
217: 
```

**Early stopping on scored rows.** GetXY reserves inner eval rows; the 1200/1500 budgets and patience50 remain.

Original:

`180:194:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py`

```python
180: # 3. Model Training
181: # --- Train CatBoost ---
182: cb_model = CatBoostRegressor(
183:     iterations=1200,
184:     learning_rate=0.02,
185:     depth=4,
186:     l2_leaf_reg=5.0,
187:     subsample=0.8,
188:     random_seed=42,
189:     cat_features=cat_features,
190:     eval_metric="RMSE",
191:     early_stopping_rounds=50,
192:     verbose=False,
193: )
194: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`218:241:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py`

```python
218:     # The original early-stopped on the same rows it scored. Keep the patience
219:     # and round limits, but reserve a matching 20% inner split from the outer
220:     # training rows. The shared seed gives both models the same inner rows.
221:     cb_split = cb_features.skb.apply(GetXY(), y=y, no_wrap=True)
222:     cb_model = CloneableCatBoostRegressor(
223:         iterations=1200,
224:         learning_rate=0.02,
225:         depth=4,
226:         l2_leaf_reg=5.0,
227:         subsample=0.8,
228:         random_seed=42,
229:         eval_metric="RMSE",
230:         verbose=False,
231:     )
232:     cb_pred = cb_split["X"].skb.apply(
233:         cb_model,
234:         y=cb_split.get("y", y),
235:         fit_kwargs={
236:             "cat_features": categorical.columns.tolist(),
237:             "eval_set": (cb_split["X_val"], cb_split["y_val"]),
238:             "early_stopping_rounds": 50,
239:             "verbose": False,
240:         },
241:     )
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6592372293739062] [pass]
original score(s): [0.6596540329711031] [pass]
stratum score (best): [0.6592372293739062] [pass]
comparison: 0.6592372293739062 vs 0.6596540329711031  delta -0.000416804  (close)
```

Raw R² delta (skrub minus original): `-0.00041680359719697968`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train2_improve2_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

### Replica and shared computation

Feature families remain median-filled PowerTransformer/whole-block log fallback, per-column percentile ranks, KBinsDiscretizer using the original n_bins sizing rule, first-five-numeric pair differences/ratios with denominator abs+1e-6, followed by inf-to-NaN/zero cleanup and VarianceThreshold(1e-4). The discovered-column interaction transformer qualifies for the contract exception: it preserves source-generated names/order. The common CatBoost/XGBoost parameters and .5/.5 blend remain.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** Source LabelEncoder uses train+test union; StringLabelCodes.fit uses only outer-training categories. Deleting test vocabulary goes beyond removing the scored rows.

Original:

`132:140:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

```python
132: for col in cat_features:
133:     le = LabelEncoder()
134:     if has_test and col in X_test.columns:
135:         combined_vals = list(set(X[col].astype(str)).union(set(X_test[col].astype(str))))
136:         le.fit(combined_vals)
137:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
138:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
139:     else:
140:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
```

Plan:

`256:261:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

```python
256:     # Do not learn the XGBoost vocabulary from validation rows or test.csv.
257:     cat_codes = cat_strings.skb.apply(StringLabelCodes(), no_wrap=True)
258:     xgb_raw = concat_columns([raw_num, cat_codes], axis=1).reindex(
259:         columns=X.columns
260:     )
261:     X_xgb = (
```

Proposed correction: Retain external test categories in the fitted code map while excluding scored rows.

**Native DMatrix training representation changed.** AllRoundsXGBRegressor only changes prediction iteration_range. It inherits the installed XGBRegressor._create_dmatrix, which chooses QuantileDMatrix for tree_method="hist". Source xgb.train constructs DMatrix. This changes the input-construction work/representation and may alter histogram behavior; no numeric impact is claimed without a controlled measurement.

Original:

`170:194:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

```python
170: # --- Train XGBoost ---
171: dtrain = xgb.DMatrix(X_train_xgb, label=y_train)
172: dval = xgb.DMatrix(X_val_xgb, label=y_val)
173: 
174: xgb_params = {
175:     "objective": "reg:squarederror",
176:     "eval_metric": "rmse",
177:     "learning_rate": 0.008,
178:     "max_depth": 3,
179:     "subsample": 0.75,
180:     "colsample_bytree": 0.7,
181:     "alpha": 2.0,
182:     "lambda": 5.0,
183:     "random_state": 42,
184:     "tree_method": "hist",
185: }
186: xgb_model = xgb.train(
187:     xgb_params,
188:     dtrain,
189:     num_boost_round=1500,
190:     evals=[(dtrain, "train"), (dval, "val")],
191:     early_stopping_rounds=50,
192:     verbose_eval=False,
193: )
194: 
```

Plan:

`187:194:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

```python
187: class AllRoundsXGBRegressor(xgb.XGBRegressor):
188:     def predict(self, X, **kwargs):
189:         # Native Booster.predict used every retained tree. The sklearn API
190:         # otherwise defaults to best_iteration after early stopping.
191:         kwargs.setdefault(
192:             "iteration_range", (0, self.get_booster().num_boosted_rounds())
193:         )
194:         return super().predict(X, **kwargs)
```

Proposed correction: Keep the explicit all-retained-trees prediction behavior and adapt _create_dmatrix to source DMatrix, or use an equally small native xgb.train adapter. Do not change any booster parameter.

**Added categorical missing-value fill.** Source native categorical handling is astype(str) only. Its test-reference LabelEncoder branch consumes a list union of those strings (source L132:144), which already coerces NaN to Unicode "nan"; only the no-reference fallback uses a direct-Series fit. Plan L250 changes raw CatBoost missingness by filling before the branches, independently of the separately rejected test-vocabulary deletion. A label-code change cannot be inferred merely from that fill in the list-union branch. Numeric-feature PowerTransformer/rank/bin/variance logic does not justify a new raw categorical fill. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`113:121:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

```python
113: # --- For CatBoost (Native Categorical Strings + Transformed Numerical Features) ---
114: X_cb = pd.concat([X.copy(), engineered_train], axis=1)
115: for col in cat_features:
116:     X_cb[col] = X_cb[col].astype(str)
117: 
118: if has_test:
119:     X_test_cb = pd.concat([X_test.copy(), engineered_test], axis=1)
120:     for col in cat_features:
121:         X_test_cb[col] = X_test_cb[col].astype(str)
```

Plan:

`247:251:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

```python
247:     # Preserve raw columns in their original order ahead of the engineered block.
248:     # Use literal "nan" for missing CSV strings, including on pandas versions
249:     # where astype(str) preserves missing values.
250:     cat_strings = raw_cat.astype(str).fillna("nan")
251:     cb_raw = concat_columns([raw_num, cat_strings], axis=1).reindex(
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table learned numeric features.** Median, power/log state, training rank distribution, bin edges and variance selection are now trained inside outer folds. The rank transformer retains average training ranks and the source test-path left-insertion-rank mapping for unseen rows. n_bins is intentionally still based on loaded-row count, not silently retuned.

Original:

`45:90:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

```python
45:     X_num_test = X_test[num_cols].copy() if has_test else None
46: 
47:     med_vals = X_num_train.median(numeric_only=True).fillna(0)
48:     X_num_train_clean = X_num_train.fillna(med_vals)
49:     X_num_test_clean = X_num_test.fillna(med_vals) if has_test else None
50: 
51:     # 1. Non-linear Yeo-Johnson / Power Transformations on Skewed Numerical Features
52:     pt = PowerTransformer(method="yeo-johnson", standardize=True)
53:     try:
54:         pt_train = pt.fit_transform(X_num_train_clean)
55:         for i, col in enumerate(num_cols):
56:             engineered_train[f"{col}_yj"] = pt_train[:, i]
57:             if has_test:
58:                 engineered_test[f"{col}_yj"] = pt.transform(X_num_test_clean)[:, i]
59:     except Exception:
60:         # Fallback to log1p if power transformer encounters numerical issues
61:         for col in num_cols:
62:             min_val = X_num_train_clean[col].min()
63:             shift = max(0.0, -min_val + 1e-5)
64:             engineered_train[f"{col}_log1p"] = np.log1p(X_num_train_clean[col] + shift)
65:             if has_test:
66:                 engineered_test[f"{col}_log1p"] = np.log1p(X_num_test_clean[col] + shift)
67: 
68:     # 2. Robust Rank/Percentile Encodings
69:     for col in num_cols:
70:         train_vals = X_num_train_clean[col].values
71:         # Compute percentile rank based on training distribution
72:         engineered_train[f"{col}_pct_rank"] = pd.Series(train_vals, index=X.index).rank(pct=True).values
73:         if has_test:
74:             test_vals = X_num_test_clean[col].values
75:             # Target-agnostic percentile mapping from training quantiles
76:             engineered_test[f"{col}_pct_rank"] = np.searchsorted(np.sort(train_vals), test_vals) / float(len(train_vals))
77: 
78:     # 3. Quantile Binning & Categorical-Continuous Interactions
79:     n_bins = min(8, max(3, len(X) // 100))
80:     kbd = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile", random_state=42)
81:     try:
82:         binned_train = kbd.fit_transform(X_num_train_clean)
83:         for i, col in enumerate(num_cols):
84:             engineered_train[f"{col}_qbin"] = binned_train[:, i]
85:             if has_test:
86:                 engineered_test[f"{col}_qbin"] = kbd.transform(X_num_test_clean)[:, i]
87:     except Exception:
88:         pass
89: 
90:     # 4. Pairwise Numerical Ratios/Differences for high-variance pairs
```

Plan:

`217:245:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

```python
217:         split_kwargs={},
218:     )
219: 
220:     # 3. Preprocess and fit — all learned feature statistics now use only the
221:     #    outer fold's training rows, rather than the full table.
222:     numeric = s.filter(is_numeric_column)
223:     raw_num = X.skb.select(numeric)
224:     raw_cat = X.skb.select(~numeric)
225:     num = raw_num.skb.apply(MedianFill(), no_wrap=True)
226: 
227:     power = num.skb.apply(PowerOrLogFeatures(), no_wrap=True)
228:     ranks = num.skb.apply(PercentileRankFeatures(), no_wrap=True)
229: 
230:     # Keep the original bin-count rule based on the number of loaded rows.
231:     # Only this sizing rule uses the full row count; bin edges are fit per fold.
232:     n_bins = (data.shape[0] // 100).skb.apply_func(np.clip, 3, 8)
233:     bins = num.skb.apply(
234:         QuantileBinFeatures(),
235:         no_wrap=True,
236:         fit_transform_kwargs={"n_bins": n_bins},
237:     )
238:     pairs = num.skb.apply(PairwiseNumericFeatures(), no_wrap=True)
239: 
240:     concat_columns = skrub.deferred(pd.concat)
241:     engineered = concat_columns([power, ranks, bins, pairs], axis=1)
242:     engineered = engineered.replace([np.inf, -np.inf], np.nan).fillna(0)
243:     engineered = engineered.skb.apply(
244:         EngineeredVarianceFilter(threshold=1e-4), no_wrap=True
245:     )
```

**Early stopping on scored rows.** Each booster now gets an aligned inner 20% eval set; source budgets and patience remain.

Original:

`154:168:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py`

```python
154: # 3. Model Training
155: # --- Train CatBoost ---
156: cb_model = CatBoostRegressor(
157:     iterations=1200,
158:     learning_rate=0.02,
159:     depth=4,
160:     l2_leaf_reg=5.0,
161:     subsample=0.8,
162:     random_seed=42,
163:     cat_features=cat_features,
164:     eval_metric="RMSE",
165:     early_stopping_rounds=50,
166:     verbose=False,
167: )
168: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`267:292:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py`

```python
267:     # The original early-stopped on the same rows it scored. Instead, both
268:     # boosters use the same inner 80/20 split of the outer training rows, so
269:     # neither booster sees the scored hold-out during fitting.
270:     cb_parts = X_cb.skb.apply(
271:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
272:     )
273:     xgb_parts = X_xgb.skb.apply(
274:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
275:     )
276: 
277:     cb_model = CloneableCatBoostRegressor(
278:         iterations=1200,
279:         learning_rate=0.02,
280:         depth=4,
281:         l2_leaf_reg=5.0,
282:         subsample=0.8,
283:         random_seed=42,
284:         eval_metric="RMSE",
285:         verbose=False,
286:     )
287:     pred_cb = cb_parts["X"].skb.apply(
288:         cb_model,
289:         y=cb_parts.get("y", y),
290:         fit_kwargs={
291:             "cat_features": raw_cat.columns.to_list(),
292:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6554289139156843] [pass]
original score(s): [0.6588601718262783] [pass]
stratum score (best): [0.6554289139156843] [pass]
comparison: 0.6554289139156843 vs 0.6588601718262783  delta -0.00343126  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0034312579105940655`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train2_improve3_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

### Replica and shared computation

Source block order is retained: raw columns, six numeric row stats, missing indicators, first-five-numeric product/difference/ratio triples (abs+1e-5), category frequencies, first-four-category pair strings, smoothed OOF target encodings, SVD/NMF/KMeans outputs. Target encoding retains smooth_weight10/5 shuffled folds/seed42. Geometric caps and model hyperparameters/50-round patience/.5 blend remain. Discovered-column pair transformers preserve source names/order and qualify for the narrow exception.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test frequencies and label vocabulary removed.** Source normalized frequencies use concatenated train+test values; plan FrequencyEncoding.fit uses only outer-training X. Test categories also contribute to source label codes (253:258), but plan OrdinalEncoder sees only all_categories (309:317). The test table is entirely omitted.

Original:

`88:99:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
88: if len(cat_features) > 0:
89:     for col in cat_features:
90:         if X_test is not None:
91:             combined_series = pd.concat([X[col], X_test[col]]).astype(str)
92:         else:
93:             combined_series = X[col].astype(str)
94:         freq_map = combined_series.value_counts(normalize=True).to_dict()
95: 
96:         X_enhanced_train[f"{col}_freq"] = X[col].astype(str).map(freq_map).fillna(0)
97:         if X_test is not None:
98:             X_enhanced_test[f"{col}_freq"] = X_test[col].astype(str).map(freq_map).fillna(0)
99: 
```

Plan:

`72:80:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
72: 
73: class FrequencyEncoding(TransformerMixin, BaseEstimator):
74:     def fit(self, X, y=None):
75:         counts = long_categories(X).groupby(["feature", "value"], sort=False).size()
76:         self.frequencies_ = counts / len(X)
77:         return self
78: 
79:     def transform(self, X):
80:         return category_lookup(X, self.frequencies_, 0.0, "_freq")
```

Proposed correction: Pass the external test table through the same category-pair generation and preserve its contribution to both normalized frequencies and code vocabularies, while excluding outer-scored rows.

**Missing-indicator eligibility drops test nulls.** Source creates a numeric <col>_isnan feature when train OR test has nulls. The plan selects only s.has_nulls() from fold training. A test-only null can therefore delete a source feature even after the legitimate exclusion of scored rows.

Original:

`61:65:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
61:         X_enhanced_test = pd.concat([X_enhanced_test, row_stats_test], axis=1)
62: 
63:     for col in num_cols:
64:         if X[col].isnull().sum() > 0 or (X_test is not None and X_test[col].isnull().sum() > 0):
65:             X_enhanced_train[f"{col}_isnan"] = X[col].isnull().astype(float)
```

Plan:

`254:254:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
254:     missing = num.skb.select(s.has_nulls()).isna().astype(float).add_suffix("_isnan")
```

Proposed correction: Fit and freeze numeric indicator eligibility using outer-training OR external-test missingness, retaining source numeric-column order.

**Native DMatrix training representation changed.** AllTreesXGBRegressor overrides prediction only. Its inherited hist fit uses QuantileDMatrix, while source explicitly trains xgb.train on DMatrix. No score effect is asserted solely from this static difference.

Original:

`288:312:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
288: # --- Train XGBoost ---
289: dtrain = xgb.DMatrix(X_train_xgb, label=y_train)
290: dval = xgb.DMatrix(X_val_xgb, label=y_val)
291: 
292: xgb_params = {
293:     "objective": "reg:squarederror",
294:     "eval_metric": "rmse",
295:     "learning_rate": 0.008,
296:     "max_depth": 3,
297:     "subsample": 0.75,
298:     "colsample_bytree": 0.7,
299:     "alpha": 2.0,
300:     "lambda": 5.0,
301:     "random_state": 42,
302:     "tree_method": "hist",
303: }
304: xgb_model = xgb.train(
305:     xgb_params,
306:     dtrain,
307:     num_boost_round=1500,
308:     evals=[(dtrain, "train"), (dval, "val")],
309:     early_stopping_rounds=50,
310:     verbose_eval=False,
311: )
312: 
```

Plan:

`202:206:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
202: class AllTreesXGBRegressor(xgb.XGBRegressor):
203:     def predict(self, X):
204:         # The original Booster.predict uses all built trees, unlike the
205:         # sklearn XGBoost interface's default after early stopping.
206:         return self.get_booster().predict(xgb.DMatrix(X))
```

Proposed correction: Preserve the source DMatrix construction path in addition to the current all-retained-round predict behavior.

**Capped-cluster dictionary coalescing lost.** The source uses one feature dictionary; plan concatenates three distance/minimum blocks without collapsing repeated names when requested cluster counts cap to the same actual_k. This is a small-row boundary case, not an observed full-data delta.

Original:

`201:217:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
201: k_granularities = [4, 8, 16]
202: for k in k_granularities:
203:     actual_k = min(k, len(Z_train))
204:     kmeans = MiniBatchKMeans(
205:         n_clusters=actual_k,
206:         batch_size=1024,
207:         max_iter=100,
208:         random_state=42 + actual_k,
209:         n_init="auto",
210:     )
211:     dist_train = kmeans.fit_transform(Z_train)
212:     for c_idx in range(actual_k):
213:         geom_features_train[f"dist_kmeans_k{actual_k}_c{c_idx}"] = dist_train[:, c_idx]
214:     geom_features_train[f"dist_kmeans_k{actual_k}_min"] = dist_train.min(axis=1)
215: 
216:     if Z_test is not None:
217:         dist_test = kmeans.transform(Z_test)
```

Plan:

`291:306:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
291:     nmf = Z.clip(lower=0).skb.apply(
292:         LatentProjection("nmf", max_components=4), no_wrap=True
293:     )
294:     dist4 = Z.skb.apply(ClusterDistances(k=4), no_wrap=True)
295:     dist8 = Z.skb.apply(ClusterDistances(k=8), no_wrap=True)
296:     dist16 = Z.skb.apply(ClusterDistances(k=16), no_wrap=True)
297:     min4 = dist4.min(axis=1).to_frame(dist4.columns[0].rsplit("_", 1)[0] + "_min")
298:     min8 = dist8.min(axis=1).to_frame(dist8.columns[0].rsplit("_", 1)[0] + "_min")
299:     min16 = dist16.min(axis=1).to_frame(dist16.columns[0].rsplit("_", 1)[0] + "_min")
300: 
301:     base = concat([num, cat], axis=1).reindex(columns=X.columns)
302:     X_cb = concat(
303:         [
304:             base, row_stats, missing, interactions, frequencies, pairs,
305:             target_encodings, svd, nmf, dist4, min4, dist8, min8, dist16, min16,
306:         ],
```

Proposed correction: Preserve dictionary repeated-key coalescing and insertion order when assembling capped cluster blocks.

**Added categorical missing-value fill.** Source astype(str) leaves missing values in normalized frequency inputs (source L88:99), pair strings (L101:108), OOF-target inputs (L121), OHE (L158:165), native CatBoost (L233:242) and LabelEncoder (L250:262). Plan L238 instead applies astype("string").fillna("nan").astype(object) before these blocks. The fill changes normalization counts, missing-pair propagation, target-group identity and geometry inputs. The source raw-category test-union LabelEncoder already coerces NaN to a Unicode "nan" label, so that raw-label branch does not support a blanket code-change claim. Pair-label codes can nevertheless change: filling operands first creates strings such as "nan_a", whereas the source propagates a missing pair and only later coerces that whole missing label. Source post-map/global-prior and numeric zero fills occur later and are different operations. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`88:108:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
88: if len(cat_features) > 0:
89:     for col in cat_features:
90:         if X_test is not None:
91:             combined_series = pd.concat([X[col], X_test[col]]).astype(str)
92:         else:
93:             combined_series = X[col].astype(str)
94:         freq_map = combined_series.value_counts(normalize=True).to_dict()
95: 
96:         X_enhanced_train[f"{col}_freq"] = X[col].astype(str).map(freq_map).fillna(0)
97:         if X_test is not None:
98:             X_enhanced_test[f"{col}_freq"] = X_test[col].astype(str).map(freq_map).fillna(0)
99: 
100: # 6. Out-Of-Fold Smoothed Target Encoding (Single & Interaction Pairs)
101: target_enc_cols = list(cat_features)
102: cat_pairs = []
103: if len(cat_features) >= 2:
104:     for c1, c2 in itertools.combinations(cat_features[:min(4, len(cat_features))], 2):
105:         pair_col = f"{c1}_x_{c2}"
106:         X_enhanced_train[pair_col] = X[c1].astype(str) + "_" + X[c2].astype(str)
107:         if X_test is not None:
108:             X_enhanced_test[pair_col] = X_test[c1].astype(str) + "_" + X_test[c2].astype(str)
```

Plan:

`236:238:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
236:     numeric = s.filter(is_numeric)
237:     num = X.skb.select(numeric)
238:     cat = X.skb.select(~numeric).astype("string").fillna("nan").astype(object)
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table medians and target prior/mappings.** The plan recomputes median fills and smoothed OOF target features within outer training. The global prior no longer includes scored targets; training OOF branch and held-out full-map branch are separate.

Original:

`115:140:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
115: global_mean = float(target_series.mean())
116: smoothing_weight = 10.0
117: 
118: kf = KFold(n_splits=5, shuffle=True, random_state=42)
119: 
120: for col in all_target_enc_cols:
121:     col_series = X_enhanced_train[col].astype(str).reset_index(drop=True)
122:     oof_te = np.full(len(X_enhanced_train), global_mean, dtype=float)
123: 
124:     for train_idx, val_idx in kf.split(X_enhanced_train, target_series):
125:         tr_col, tr_target = col_series.iloc[train_idx], target_series.iloc[train_idx]
126:         stats = tr_target.groupby(tr_col).agg(["count", "mean"])
127:         smoothed = (stats["count"] * stats["mean"] + smoothing_weight * global_mean) / (
128:             stats["count"] + smoothing_weight
129:         )
130:         oof_te[val_idx] = col_series.iloc[val_idx].map(smoothed).fillna(global_mean).values
131: 
132:     X_enhanced_train[f"{col}_te"] = oof_te
133: 
134:     if X_test is not None:
135:         full_stats = target_series.groupby(col_series).agg(["count", "mean"])
136:         full_smoothed = (full_stats["count"] * full_stats["mean"] + smoothing_weight * global_mean) / (
137:             full_stats["count"] + smoothing_weight
138:         )
139:         X_enhanced_test[f"{col}_te"] = (
140:             X_enhanced_test[col].astype(str).map(full_smoothed).fillna(global_mean).values
```

Plan:

`83:123:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
83: class OOFTargetEncoding(TransformerMixin, BaseEstimator):
84:     def __init__(self, smoothing_weight=10.0, n_splits=5, random_state=42):
85:         self.smoothing_weight = smoothing_weight
86:         self.n_splits = n_splits
87:         self.random_state = random_state
88: 
89:     def _learn_mapping(self, X, y):
90:         long = long_categories(X)
91:         long = long.assign(target=y[long["row"].to_numpy(dtype=np.intp)])
92:         stats = long.groupby(["feature", "value"], sort=False)["target"].agg(
93:             ["count", "mean"]
94:         )
95:         return (
96:             stats["count"] * stats["mean"] + self.smoothing_weight * self.global_mean_
97:         ) / (stats["count"] + self.smoothing_weight)
98: 
99:     def fit(self, X, y):
100:         target = np.asarray(y)
101:         self.global_mean_ = float(pd.Series(target).mean())
102:         self.mapping_ = self._learn_mapping(X, target) if X.shape[1] else None
103:         return self
104: 
105:     def fit_transform(self, X, y):
106:         self.fit(X, y)
107:         if X.shape[1] == 0:
108:             return X.copy()
109: 
110:         target = np.asarray(y)
111:         oof = np.full(X.shape, self.global_mean_, dtype=float)
112:         folds = KFold(
113:             n_splits=self.n_splits, shuffle=True, random_state=self.random_state
114:         )
115:         for train_idx, val_idx in folds.split(X, target):
116:             mapping = self._learn_mapping(X.iloc[train_idx], target[train_idx])
117:             oof[val_idx] = category_lookup(
118:                 X.iloc[val_idx], mapping, self.global_mean_, "_te"
119:             ).to_numpy()
120:         return pd.DataFrame(oof, index=X.index, columns=X.columns).add_suffix("_te")
121: 
122:     def transform(self, X):
123:         return category_lookup(X, self.mapping_, self.global_mean_, "_te")
```

**Full-table scaler/OHE/manifold fits.** The same estimator formulas and seeds now fit only outer-training rows.

Original:

`145:180:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
145: ohe_test_parts = []
146: 
147: if len(num_cols) > 0:
148:     scaler = MinMaxScaler(feature_range=(0, 1))
149:     X_num_clean = X[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
150:     X_num_scaled = scaler.fit_transform(X_num_clean)
151:     ohe_train_parts.append(X_num_scaled)
152: 
153:     if X_test is not None:
154:         X_test_num_clean = X_test[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
155:         X_test_num_scaled = scaler.transform(X_test_num_clean)
156:         ohe_test_parts.append(X_test_num_scaled)
157: 
158: if len(cat_features) > 0:
159:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
160:     X_cat_str = X[cat_features].astype(str)
161:     X_cat_ohe = ohe.fit_transform(X_cat_str)
162:     ohe_train_parts.append(X_cat_ohe)
163: 
164:     if X_test is not None:
165:         X_test_cat_str = X_test[cat_features].astype(str)
166:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
167:         ohe_test_parts.append(X_test_cat_ohe)
168: 
169: if len(ohe_train_parts) > 0:
170:     Z_train = np.hstack(ohe_train_parts)
171:     Z_test = np.hstack(ohe_test_parts) if X_test is not None else None
172: else:
173:     Z_train = np.zeros((len(X), 1))
174:     Z_test = np.zeros((len(X_test), 1)) if X_test is not None else None
175: 
176: geom_features_train = {}
177: geom_features_test = {}
178: 
179: n_comp_svd = min(6, max(2, Z_train.shape[1] - 1)) if Z_train.shape[1] > 1 else 1
180: svd = TruncatedSVD(n_components=n_comp_svd, random_state=42)
```

Plan:

`269:295:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
269:     num_scaled = has_num.skb.if_else(
270:         num_clean.skb.apply(
271:             MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas"),
272:             no_wrap=True,
273:         ),
274:         empty,
275:     )
276:     cat_ohe = has_cat.skb.if_else(
277:         cat.skb.apply(
278:             OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
279:                 transform="pandas"
280:             ),
281:             no_wrap=True,
282:         ),
283:         empty,
284:     )
285:     Z = (has_num | has_cat).skb.if_else(
286:         concat([num_scaled, cat_ohe], axis=1),
287:         empty.assign(_geometry_zero=0.0),
288:     )
289: 
290:     svd = Z.skb.apply(LatentProjection("svd", max_components=6), no_wrap=True)
291:     nmf = Z.clip(lower=0).skb.apply(
292:         LatentProjection("nmf", max_components=4), no_wrap=True
293:     )
294:     dist4 = Z.skb.apply(ClusterDistances(k=4), no_wrap=True)
295:     dist8 = Z.skb.apply(ClusterDistances(k=8), no_wrap=True)
```

**Early stopping on scored rows.** Aligned GetXY inner eval sets retain model budgets and 50-round patience.

Original:

`272:286:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py`

```python
272: # 9. Model Training
273: # --- Train CatBoost ---
274: cb_model = CatBoostRegressor(
275:     iterations=1200,
276:     learning_rate=0.02,
277:     depth=4,
278:     l2_leaf_reg=5.0,
279:     subsample=0.8,
280:     random_seed=42,
281:     cat_features=cb_cat_cols,
282:     eval_metric="RMSE",
283:     early_stopping_rounds=50,
284:     verbose=False,
285: )
286: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`327:356:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py`

```python
327: 
328:     # The original early-stopped on the scored rows. Both models now use the
329:     # same inner 80/20 split of the outer training rows, never the scored rows.
330:     cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
331:     xgb_parts = X_xgb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
332:     X_cb_fit, y_cb_fit = cb_parts["X"], cb_parts.get("y", y)
333:     X_xgb_fit, y_xgb_fit = xgb_parts["X"], xgb_parts.get("y", y)
334: 
335:     cb_pred = X_cb_fit.skb.apply(
336:         CloneableCatBoostRegressor(
337:             iterations=1200,
338:             learning_rate=0.02,
339:             depth=4,
340:             l2_leaf_reg=5.0,
341:             subsample=0.8,
342:             random_seed=42,
343:             eval_metric="RMSE",
344:             verbose=False,
345:         ),
346:         y=y_cb_fit,
347:         fit_kwargs={
348:             "cat_features": cat_names,
349:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
350:             "early_stopping_rounds": 50,
351:             "verbose": False,
352:         },
353:     )
354:     xgb_pred = X_xgb_fit.skb.apply(
355:         AllTreesXGBRegressor(
356:             objective="reg:squarederror",
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6540678741605144] [pass]
original score(s): [0.6565948808337043] [pass]
stratum score (best): [0.6540678741605144] [pass]
comparison: 0.6540678741605144 vs 0.6565948808337043  delta -0.00252701  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0025270066731899465`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train2_improve4_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

### Replica and shared computation

The final scored path remains the outer 80/20 .5 CatBoost+.5 native-DMatrix XGBoost blend. The four-model OOF blend earlier in the original was not read by this final score; omitting it is legitimate output-independent work. Separate constant/duplicate filters, active_non_zero/positive counts, category frequencies then OOF target encodings, median/StandardScaler/OHE, and PCA/SVD/ICA/FactorAnalysis retain ordering and parameters: cap6, ICA max_iter400/tol=.001, FA max_iter300. CatBoost1200 and XGBoost1500 parameter sets/patience50 remain.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** Source LabelEncoder uses external test categories. Plan ordinal encoding reads only fold-local categorical values; unknowns then receive the input zero fallback. This additionally changes a source feature beyond excluding the scored rows.

Original:

`217:225:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

```python
217: for col in cat_features:
218:     le = LabelEncoder()
219:     if X_test is not None and col in X_test.columns:
220:         combined_vals = list(set(X[col].astype(str)).union(set(X_test[col].astype(str))))
221:         le.fit(combined_vals)
222:         X_num_all[col] = le.transform(X_num_all[col].astype(str))
223:         X_test_num_all[col] = le.transform(X_test_num_all[col].astype(str))
224:     else:
225:         X_num_all[col] = le.fit_transform(X_num_all[col].astype(str))
```

Plan:

`287:297:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

```python
287:     # OrdinalEncoder gives each column LabelEncoder's sorted string codes.
288:     # Categories unseen in the fold become missing, then follow the zero fill.
289:     ordinal = categorical.skb.apply(
290:         FitIfColumns(
291:             OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
292:         ),
293:         no_wrap=True,
294:     )
295:     X_xgb = numeric.skb.concat([ordinal], axis=1)[clean.columns]
296:     X_xgb = X_xgb.skb.concat([engineered], axis=1)
297:     X_xgb = X_xgb.apply(pd.to_numeric, errors="coerce").fillna(0)
```

Proposed correction: Retain external test categories in label vocabulary, after applying the fold-fitted source column filters; do not reinstate the unused four-model OOF fit.

**Added categorical missing-value fill.** Source frequencies, OOF-target strings, OHE (L129:136), CatBoost (L201:209) and label codes (L217:228) use astype(str) without categorical fill. Plan L231 fills the common category block first. A missing value that the original frequency/target group ignores or maps to a fallback becomes a learned literal category, and OHE/native categorical inputs change. The source test-union label call already coerces NaN to a Unicode "nan" label; that branch must not be described as necessarily changing codes merely because of the added fill. The no-reference fallback is a direct-Series call. Source to_numeric(...).fillna(0) only acts on the assembled numeric matrix afterwards. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`81:96:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

```python
81: 
82: # Frequency Encodings on primary categorical features
83: for col in cat_features:
84:     freq = X[col].astype(str).value_counts(normalize=True)
85:     df_enc_train[f"{col}_freq"] = X[col].astype(str).map(freq).fillna(0)
86:     if X_test is not None:
87:         df_enc_test[f"{col}_freq"] = X_test[col].astype(str).map(freq).fillna(0)
88: 
89: # Out-of-fold Regularized Target Encoding (Smoothing prior: weight = 10)
90: if "y" in globals() and y is not None and len(cat_features) > 0:
91:     global_mean = np.mean(y)
92:     smooth_weight = 10.0
93:     kf_te = KFold(n_splits=5, shuffle=True, random_state=42)
94: 
95:     for col in cat_features:
96:         col_str = X[col].astype(str)
```

Plan:

`227:231:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

```python
227:     numeric_selector = s.filter(is_numeric_column)
228:     numeric = clean.skb.select(numeric_selector)
229:     # Retain the original string representation of CSV missing values even
230:     # on pandas versions where astype(str) preserves missingness.
231:     categorical = clean.skb.select(~numeric_selector).astype(str).fillna("nan")
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Pre-split column filters, frequencies and target maps.** Both feature filters and category frequency/target maps are fitted within outer-training rows. Smoothed OOF encoding retains five shuffled folds, seed42 and prior weight10; scored targets are excluded.

Original:

`44:58:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

```python
44: constant_cols = [col for col in X.columns if X[col].nunique(dropna=False) <= 1]
45: if constant_cols:
46:     X = X.drop(columns=constant_cols)
47:     if X_test is not None:
48:         X_test = X_test.drop(columns=constant_cols, errors="ignore")
49:     cat_features = [c for c in cat_features if c not in constant_cols]
50: 
51: # B. Remove duplicate columns (including duplicate binary columns)
52: # Transpose sample or full dataframe to check duplicated column signatures
53: dup_mask = X.T.duplicated(keep="first")
54: duplicate_cols = X.columns[dup_mask].tolist()
55: if duplicate_cols:
56:     X = X.drop(columns=duplicate_cols)
57:     if X_test is not None:
58:         X_test = X_test.drop(columns=duplicate_cols, errors="ignore")
```

Plan:

`223:246:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

```python
223:     # 3. Preprocess and fit — learn column filters, encodings, medians and
224:     #    decompositions only from the outer training rows, not the full table.
225:     clean = X.skb.apply(DropConstantColumns(), no_wrap=True)
226:     clean = clean.skb.apply(DropDuplicateColumns(), no_wrap=True)
227:     numeric_selector = s.filter(is_numeric_column)
228:     numeric = clean.skb.select(numeric_selector)
229:     # Retain the original string representation of CSV missing values even
230:     # on pandas versions where astype(str) preserves missingness.
231:     categorical = clean.skb.select(~numeric_selector).astype(str).fillna("nan")
232:     empty = clean.iloc[:, :0]
233: 
234:     filled = numeric.fillna(0)
235:     nonzero = filled.ne(0).sum(axis=1).rename("active_non_zero_count").to_frame()
236:     positive = filled.gt(0).sum(axis=1).rename("active_positive_count").to_frame()
237:     counts = (numeric.shape[1] > 0).skb.if_else(
238:         nonzero.skb.concat([positive], axis=1), empty
239:     )
240: 
241:     frequency = categorical.skb.apply(FrequencyEncoder(), no_wrap=True)
242:     target_encoding = categorical.skb.apply(
243:         OOFTargetEncoder(smooth_weight=10.0, n_splits=5, random_state=42),
244:         y=y,
245:         no_wrap=True,
246:     )
```

**Pre-split imputer/scaler/OHE/decompositions.** Independent learned numeric/one-hot/projection operations are separate nodes after the mark.

Original:

`123:148:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

```python
123: 
124:     if X_test is not None:
125:         X_test_num_clean = X_test[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
126:         X_test_num_scaled = scaler.transform(X_test_num_clean)
127:         decomp_test_parts.append(X_test_num_scaled)
128: 
129: if len(cat_features) > 0:
130:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
131:     X_cat_str = X[cat_features].astype(str)
132:     X_cat_ohe = ohe.fit_transform(X_cat_str)
133:     decomp_train_parts.append(X_cat_ohe)
134: 
135:     if X_test is not None:
136:         X_test_cat_str = X_test[cat_features].astype(str)
137:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
138:         decomp_test_parts.append(X_test_cat_ohe)
139: 
140: if len(decomp_train_parts) > 0:
141:     Z_train = np.hstack(decomp_train_parts)
142:     Z_test = np.hstack(decomp_test_parts) if X_test is not None else None
143: else:
144:     Z_train = np.zeros((len(X), 1))
145:     Z_test = np.zeros((len(X_test), 1)) if X_test is not None else None
146: 
147: df_decomp_train = {}
148: df_decomp_test = {}
```

Plan:

`248:279:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

```python
248:     numeric_imputed = numeric.skb.apply(
249:         FitIfColumns(SimpleImputer(strategy="median", keep_empty_features=True)),
250:         no_wrap=True,
251:     ).fillna(0)
252:     numeric_scaled = numeric_imputed.skb.apply(
253:         FitIfColumns(StandardScaler()), no_wrap=True
254:     )
255:     one_hot = categorical.skb.apply(
256:         FitIfColumns(OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
257:         no_wrap=True,
258:     )
259:     decomposition_input = numeric_scaled.skb.concat([one_hot], axis=1)
260:     Z = (decomposition_input.shape[1] > 0).skb.if_else(
261:         decomposition_input, empty.assign(_zero=0.0)
262:     )
263: 
264:     pca = Z.skb.apply(
265:         LatentProjection(PCA(random_state=42), "latent_pca_"), no_wrap=True
266:     )
267:     svd = Z.skb.apply(
268:         LatentProjection(TruncatedSVD(random_state=42), "latent_svd_"), no_wrap=True
269:     )
270:     ica = Z.skb.apply(
271:         LatentProjection(
272:             FastICA(random_state=42, max_iter=400, tol=1e-3), "latent_ica_"
273:         ),
274:         no_wrap=True,
275:     )
276:     fa = Z.skb.apply(
277:         LatentProjection(FactorAnalysis(random_state=42, max_iter=300), "latent_fa_"),
278:         no_wrap=True,
279:     )
```

**Early stopping on scored rows.** The original validation-set stopping is replaced with aligned GetXY inner evaluation sets while preserving rounds and patience.

Original:

`297:311:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py`

```python
297: # 3. Model Training
298: # --- Train CatBoost ---
299: cb_model = CatBoostRegressor(
300:     iterations=1200,
301:     learning_rate=0.02,
302:     depth=4,
303:     l2_leaf_reg=5.0,
304:     subsample=0.8,
305:     random_seed=42,
306:     cat_features=cat_features,
307:     eval_metric="RMSE",
308:     early_stopping_rounds=50,
309:     verbose=False,
310: )
311: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`299:320:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py`

```python
299:     # The original early-stopped on the scored hold-out. Keep its 50-round
300:     # patience and use an aligned 80/20 split of the outer training rows instead.
301:     cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
302:     cb_pred = cb_parts["X"].skb.apply(
303:         CloneableCatBoostRegressor(
304:             iterations=1200,
305:             learning_rate=0.02,
306:             depth=4,
307:             l2_leaf_reg=5.0,
308:             subsample=0.8,
309:             random_seed=42,
310:             eval_metric="RMSE",
311:             verbose=False,
312:         ),
313:         y=cb_parts.get("y", y),
314:         fit_kwargs={
315:             "cat_features": categorical.columns.tolist(),
316:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
317:             "early_stopping_rounds": 50,
318:             "verbose": False,
319:         },
320:     )
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6535013506183105] [pass]
original score(s): [0.6567462597046304] [pass]
stratum score (best): [0.6535013506183105] [pass]
comparison: 0.6535013506183105 vs 0.6567462597046304  delta -0.00324491  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0032449090863199137`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train2_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py`

### Replica and shared computation

Raw-then-geometry feature order is retained: SVD cap6, NMF cap4, then each KMeans distance block and its row minimum for requested k4/8/16. Numeric median/MinMaxScaler and categorical OHE have their own nodes. NamedProjection adapts one learned projection per node, retaining fit_transform versus transform and the width/count formula. Source 1200-iteration CatBoost plus native-DMatrix 1500-round XGBoost, all hyperparameters, .5/.5 blend, and R² hold-out remain.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** The source label codes are fitted on train+test categories. The conversion reads only train.csv and explicitly fits its ordinal encoder without test categories. Excluding outer scored rows is allowed; removing test categories as well is a separate feature change.

Original:

`142:152:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py`

```python
142: for col in cat_features:
143:     le = LabelEncoder()
144:     if X_test is not None and col in X_test.columns:
145:         combined_vals = list(
146:             set(X[col].astype(str)).union(set(X_test[col].astype(str)))
147:         )
148:         le.fit(combined_vals)
149:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
150:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
151:     else:
152:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
```

Plan:

`211:226:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py`

```python
211:     # OrdinalEncoder gives the same sorted string codes as per-column
212:     # LabelEncoder on known values. Use -1 for unseen values rather than
213:     # leaking the held-out categories (or reading test.csv to build a vocabulary).
214:     category_codes = category_strings.skb.apply(
215:         OptionalColumns(
216:             OrdinalEncoder(
217:                 dtype=np.int64,
218:                 handle_unknown="use_encoded_value",
219:                 unknown_value=-1,
220:             ).set_output(transform="pandas")
221:         ),
222:         no_wrap=True,
223:         unsupervised=True,
224:     )
225:     xgb_base = concat([numeric, category_codes], axis=1).reindex(columns=X.columns)
226:     X_xgb = concat([xgb_base, geometry], axis=1).apply(
```

Proposed correction: Retain the test CSV as an external vocabulary and fit each label encoder on outer-training+test categories, preserving sorted code assignment and raw-feature order.

**Added categorical missing-value fill.** The source sends astype(str) values directly into OHE (source L54:62), native CatBoost (L123:131), and train/test LabelEncoder (L142:156). Plan L155 inserts a literal missing token before every one of these branches. It changes OHE/geometry inputs and native categorical missingness. The source test-union LabelEncoder already coerces NaN to a Unicode "nan" label, so a code change from this fill alone is not established for that branch; the no-reference Series branch has different missing-code behavior. Downstream to_numeric(...).fillna(0) cannot restore changed OHE/native inputs. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`54:62:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py`

```python
54: if len(cat_features) > 0:
55:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
56:     X_cat_str = X[cat_features].astype(str)
57:     X_cat_ohe = ohe.fit_transform(X_cat_str)
58:     ohe_train_parts.append(X_cat_ohe)
59: 
60:     if X_test is not None:
61:         X_test_cat_str = X_test[cat_features].astype(str)
62:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
```

Plan:

`152:155:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py`

```python
152: 
153:     numeric = X.select_dtypes(include=["number", "bool"], exclude=["timedelta"])
154:     categorical = X.drop(columns=numeric.columns)
155:     category_strings = categorical.astype(str).fillna("nan")
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table learned geometry.** Median fill, scaler, OHE, SVD, NMF and independent KMeans fits are fold-local after mark_as_X. The formula/caps, random seeds and transform semantics stay intact.

Original:

`37:68:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py`

```python
37: num_cols = [c for c in X.columns if c not in cat_features]
38: 
39: # Prepare scaled representation for geometric feature extraction
40: ohe_train_parts = []
41: ohe_test_parts = []
42: 
43: if len(num_cols) > 0:
44:     scaler = MinMaxScaler(feature_range=(0, 1))
45:     X_num_clean = X[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
46:     X_num_scaled = scaler.fit_transform(X_num_clean)
47:     ohe_train_parts.append(X_num_scaled)
48: 
49:     if X_test is not None:
50:         X_test_num_clean = X_test[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
51:         X_test_num_scaled = scaler.transform(X_test_num_clean)
52:         ohe_test_parts.append(X_test_num_scaled)
53: 
54: if len(cat_features) > 0:
55:     ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
56:     X_cat_str = X[cat_features].astype(str)
57:     X_cat_ohe = ohe.fit_transform(X_cat_str)
58:     ohe_train_parts.append(X_cat_ohe)
59: 
60:     if X_test is not None:
61:         X_test_cat_str = X_test[cat_features].astype(str)
62:         X_test_cat_ohe = ohe.transform(X_test_cat_str)
63:         ohe_test_parts.append(X_test_cat_ohe)
64: 
65: if len(ohe_train_parts) > 0:
66:     Z_train = np.hstack(ohe_train_parts)
67:     Z_test = np.hstack(ohe_test_parts) if X_test is not None else None
68: else:
```

Plan:

`156:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py`

```python
156: 
157:     numeric_clean = numeric.skb.apply(
158:         OptionalColumns(
159:             SimpleImputer(strategy="median", keep_empty_features=True).set_output(
160:                 transform="pandas"
161:             )
162:         ),
163:         no_wrap=True,
164:         unsupervised=True,
165:     ).fillna(0)
166:     numeric_scaled = numeric_clean.skb.apply(
167:         OptionalColumns(
168:             MinMaxScaler(feature_range=(0, 1)).set_output(transform="pandas")
169:         ),
170:         no_wrap=True,
171:         unsupervised=True,
172:     )
173:     category_ohe = category_strings.skb.apply(
174:         OptionalColumns(
175:             OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(
176:                 transform="pandas"
177:             )
178:         ),
179:         no_wrap=True,
180:         unsupervised=True,
181:     )
182:     Z = concat([numeric_scaled, category_ohe], axis=1)
183:     zero_block = make_frame(0.0, index=X.index, columns=["__zero__"])
184:     Z = (Z.shape[1] > 0).skb.if_else(Z, zero_block)
185: 
186:     # Component counts and cluster caps depend on the fold's encoded width
187:     # and row count, so each projection applies the original formula at fit.
188:     svd = Z.skb.apply(SVDFeatures(), no_wrap=True, unsupervised=True)
189:     nmf = Z.clip(lower=0).skb.apply(NMFFeatures(), no_wrap=True, unsupervised=True)
190: 
191:     dist4 = Z.skb.apply(ClusterDistances(4), no_wrap=True, unsupervised=True)
192:     dist8 = Z.skb.apply(ClusterDistances(8), no_wrap=True, unsupervised=True)
193:     dist16 = Z.skb.apply(ClusterDistances(16), no_wrap=True, unsupervised=True)
194:     min4 = dist4.min(axis=1).to_frame(
195:         name=dist4.columns[0].removesuffix("_c0") + "_min"
196:     )
197:     min8 = dist8.min(axis=1).to_frame(
198:         name=dist8.columns[0].removesuffix("_c0") + "_min"
199:     )
200:     min16 = dist16.min(axis=1).to_frame(
201:         name=dist16.columns[0].removesuffix("_c0") + "_min"
202:     )
203:     geometry = concat([svd, nmf, dist4, min4, dist8, min8, dist16, min16], axis=1)
204:     # If two cluster counts are capped at the same value, their names and
205:     # values coincide. The original feature dictionary kept one copy.
```

**Early stopping on scored rows.** Both booster branches use the same inner 80/20 seed42 split of outer-training rows; budgets and 50-round patience are retained.

Original:

`166:180:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py`

```python
166: # 3. Model Training
167: # --- Train CatBoost ---
168: cb_model = CatBoostRegressor(
169:     iterations=1200,
170:     learning_rate=0.02,
171:     depth=4,
172:     l2_leaf_reg=5.0,
173:     subsample=0.8,
174:     random_seed=42,
175:     cat_features=cat_features,
176:     eval_metric="RMSE",
177:     early_stopping_rounds=50,
178:     verbose=False,
179: )
180: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`230:267:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py`

```python
230:     # The original early-stopped on the scored hold-out. Keep the same round
231:     # limits and patience, but draw a shared 20% eval split from training rows
232:     # only. The outer hold-out is used exclusively for scoring.
233:     cb_split = X_cb.skb.apply(
234:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
235:     )
236:     xgb_split = X_xgb.skb.apply(
237:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
238:     )
239:     X_fit_cb, y_fit_cb = cb_split["X"], cb_split.get("y", y)
240:     X_fit_xgb, y_fit_xgb = xgb_split["X"], xgb_split.get("y", y)
241: 
242:     cb_pred = X_fit_cb.skb.apply(
243:         CloneableCatBoostRegressor(
244:             iterations=1200,
245:             learning_rate=0.02,
246:             depth=4,
247:             l2_leaf_reg=5.0,
248:             subsample=0.8,
249:             random_seed=42,
250:             eval_metric="RMSE",
251:             verbose=False,
252:         ),
253:         y=y_fit_cb,
254:         fit_kwargs={
255:             "cat_features": category_strings.columns.tolist(),
256:             "eval_set": (cb_split["X_val"], cb_split["y_val"]),
257:             "early_stopping_rounds": 50,
258:             "verbose": False,
259:         },
260:     )
261:     xgb_pred = X_fit_xgb.skb.apply(
262:         DMatrixXGBRegressor(
263:             n_estimators=1500,
264:             objective="reg:squarederror",
265:             eval_metric="rmse",
266:             learning_rate=0.008,
267:             max_depth=3,
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6560924967523893] [pass]
original score(s): [0.6602550432398859] [pass]
stratum score (best): [0.6560924967523893] [pass]
comparison: 0.6560924967523893 vs 0.6602550432398859  delta -0.00416255  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0041625464874965878`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train3_improve0_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

### Replica and shared computation

Numeric zero fill and five row stats preserve NumPy population std. First-five-category pairs preserve discovered-name combinations order and names inter_<left>_<right>. CatBoost retains bootstrap_type=Bernoulli in addition to the common1200/.02/depth4/l2=5/subsample=.8/seed42 settings. XGBoost retains1500/.008/depth3/subsample=.75/colsample=.7/alpha2/lambda5/seed42/hist, patience50, all-trees predictions and blend.5/.5.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** Source fits label codes on original+interaction train/test strings; conversion drops test.csv and fits ordinal codes solely on fold rows. Excluding scored rows does not require deleting external test categories.

Original:

`87:101:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

```python
87: 
88: for col in all_cat_features:
89:     le = LabelEncoder()
90:     if X_test_xgb is not None and col in X_test_xgb.columns:
91:         combined_vals = list(
92:             set(X_work_train[col].astype(str)).union(
93:                 set(X_work_test[col].astype(str))
94:             )
95:         )
96:         le.fit(combined_vals)
97:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
98:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
99:     else:
100:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
101: 
```

Plan:

`105:119:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

```python
105:         features.columns
106:     ]
107: 
108:     # OrdinalEncoder gives the same sorted string codes as LabelEncoder for
109:     # known categories. Learn them on this fold's training rows only, not
110:     # from validation or test data; unseen categories receive -1.
111:     X_xgb = X_cb.skb.apply(
112:         OrdinalEncoder(
113:             dtype=np.int64,
114:             handle_unknown="use_encoded_value",
115:             unknown_value=-1,
116:         ).set_output(transform="pandas"),
117:         cols=s.filter(lambda col: not pd.api.types.is_numeric_dtype(col)),
118:     )
119:     X_xgb = X_xgb[features.columns].apply(pd.to_numeric, errors="coerce").fillna(0)
```

Proposed correction: Generate the original first-five-category pairs for the external test reference and fit code vocabularies on outer-training+test.

**Native DMatrix training representation changed.** FullBoosterXGBRegressor changes predict only. Hist training therefore inherits QuantileDMatrix rather than the source xgb.train DMatrix path.

Original:

`131:155:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

```python
131: # --- Train XGBoost ---
132: dtrain = xgb.DMatrix(X_train_xgb, label=y_train)
133: dval = xgb.DMatrix(X_val_xgb, label=y_val)
134: 
135: xgb_params = {
136:     "objective": "reg:squarederror",
137:     "eval_metric": "rmse",
138:     "learning_rate": 0.008,
139:     "max_depth": 3,
140:     "subsample": 0.75,
141:     "colsample_bytree": 0.7,
142:     "alpha": 2.0,
143:     "lambda": 5.0,
144:     "random_state": 42,
145:     "tree_method": "hist",
146: }
147: xgb_model = xgb.train(
148:     xgb_params,
149:     dtrain,
150:     num_boost_round=1500,
151:     evals=[(dtrain, "train"), (dval, "val")],
152:     early_stopping_rounds=50,
153:     verbose_eval=False,
154: )
155: 
```

Plan:

`57:61:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

```python
57: class FullBoosterXGBRegressor(xgb.XGBRegressor):
58:     def predict(self, X):
59:         # The original used Booster.predict, which uses all retained trees.
60:         # XGBRegressor.predict would instead stop at best_iteration.
61:         return self.get_booster().predict(xgb.DMatrix(X))
```

Proposed correction: Retain the current all-retained-trees prediction and restore native DMatrix construction without changing booster parameters.

**Added categorical missing-value fill.** The source concatenates astype(str) category columns directly into interaction strings, so a missing operand propagates missing; native CatBoost then casts category columns without filling. Plan L25/L27 fills each pair operand, and L103 fills the complete categorical block again. This turns missing pairs into strings such as nan_a and changes native categorical inputs. Source test-union LabelEncoder already merges a whole NaN label with Unicode "nan", so the raw-category label path does not imply a code change from filling alone. Pair-label identities can still differ because the source propagates NaN through concatenation before that final coercion, rather than creating "nan_a". Source label encoding followed by to_numeric(...).fillna(0) (L87:104) cannot undo changed pair strings. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`60:75:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

```python
60:         inter_col = f"inter_{col1}_{col2}"
61:         cat_interaction_cols.append(inter_col)
62:         X_work_train[inter_col] = (
63:             X_work_train[col1].astype(str) + "_" + X_work_train[col2].astype(str)
64:         )
65:         if X_work_test is not None:
66:             X_work_test[inter_col] = (
67:                 X_work_test[col1].astype(str) + "_" + X_work_test[col2].astype(str)
68:             )
69: 
70: all_cat_features = cat_features + cat_interaction_cols
71: 
72: # --- For CatBoost (Native Categorical Strings + Sparsity Statistics) ---
73: X_cb = X_work_train.copy()
74: for col in all_cat_features:
75:     X_cb[col] = X_cb[col].astype(str)
```

Plan:

`21:29:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

```python
21:         result = X.copy()
22:         categorical = X.select_dtypes(exclude=["number", "bool"]).columns[:5]
23:         for left, right in itertools.combinations(categorical, 2):
24:             result[f"inter_{left}_{right}"] = (
25:                 result[left].astype(str).fillna("nan")
26:                 + "_"
27:                 + result[right].astype(str).fillna("nan")
28:             )
29:         return result
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Full-table label encoding.** Fitting the code map after mark_as_X removes the scored-row vocabulary leak; the extra external test removal remains a defect.

Original:

`87:101:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

```python
87: 
88: for col in all_cat_features:
89:     le = LabelEncoder()
90:     if X_test_xgb is not None and col in X_test_xgb.columns:
91:         combined_vals = list(
92:             set(X_work_train[col].astype(str)).union(
93:                 set(X_work_test[col].astype(str))
94:             )
95:         )
96:         le.fit(combined_vals)
97:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
98:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
99:     else:
100:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
101: 
```

Plan:

`105:119:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

```python
105:         features.columns
106:     ]
107: 
108:     # OrdinalEncoder gives the same sorted string codes as LabelEncoder for
109:     # known categories. Learn them on this fold's training rows only, not
110:     # from validation or test data; unseen categories receive -1.
111:     X_xgb = X_cb.skb.apply(
112:         OrdinalEncoder(
113:             dtype=np.int64,
114:             handle_unknown="use_encoded_value",
115:             unknown_value=-1,
116:         ).set_output(transform="pandas"),
117:         cols=s.filter(lambda col: not pd.api.types.is_numeric_dtype(col)),
118:     )
119:     X_xgb = X_xgb[features.columns].apply(pd.to_numeric, errors="coerce").fillna(0)
```

**Early stopping on scored rows.** The same inner20% seed42 GetXY split is used for both boosters, retaining Bernoulli and the 50-round patience.

Original:

`114:129:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py`

```python
114: # 3. Model Training
115: # --- Train CatBoost ---
116: cb_model = CatBoostRegressor(
117:     iterations=1200,
118:     learning_rate=0.02,
119:     depth=4,
120:     l2_leaf_reg=5.0,
121:     bootstrap_type="Bernoulli",
122:     subsample=0.8,
123:     random_seed=42,
124:     cat_features=all_cat_features,
125:     eval_metric="RMSE",
126:     early_stopping_rounds=50,
127:     verbose=False,
128: )
129: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`120:151:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py`

```python
120: 
121:     # The original early-stopped on the scored holdout. Keep the stopping
122:     # patience, but use a separate 80/20 split of the fold's training rows.
123:     # Using the same seed in both branches gives both models the same rows.
124:     cb_parts = X_cb.skb.apply(GetXY(), y=y, no_wrap=True)
125:     xgb_parts = X_xgb.skb.apply(GetXY(), y=y, no_wrap=True)
126: 
127:     cb_pred = cb_parts["X"].skb.apply(
128:         CloneableCatBoostRegressor(
129:             iterations=1200,
130:             learning_rate=0.02,
131:             depth=4,
132:             l2_leaf_reg=5.0,
133:             bootstrap_type="Bernoulli",
134:             subsample=0.8,
135:             random_seed=42,
136:             eval_metric="RMSE",
137:             verbose=False,
138:         ),
139:         y=cb_parts.get("y", y),
140:         fit_kwargs={
141:             "cat_features": cat_features,
142:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
143:             "early_stopping_rounds": 50,
144:             "verbose": False,
145:         },
146:     )
147: 
148:     xgb_pred = xgb_parts["X"].skb.apply(
149:         FullBoosterXGBRegressor(
150:             n_estimators=1500,
151:             objective="reg:squarederror",
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6560405988610742] [pass]
original score(s): [0.6575771654877176] [pass]
stratum score (best): [0.6560405988610742] [pass]
comparison: 0.6560405988610742 vs 0.6575771654877176  delta -0.00153657  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0015365666266433653`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train3_improve1_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py`

### Replica and shared computation

Source numeric-only constant+tuple-duplicate semantics are reflected, including not equating separately boxed NaNs. Retained raw order, numeric zero-filled row sum/mean/sample std, SVD/PCA/optionalICA/GaussianProjection cap8/seed42, ICA max_iter500/tol=.001, Gaussian eps=.1, count features, common model parameters and blend remain. NativeXGBRegressor faithfully adapts xgb.train/DMatrix/all-round prediction; its wrapper contains no preprocessing or inner splitting.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test counts and vocabulary removed.** Source freq_<col> counts training+test values and codes use the same external vocabulary (159:170). CategoryCounts and SortedCategoryCodes now fit on fold X only. A fold-local training scope is right, but removing the external contribution additionally changes the source features.

Original:

`117:126:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py`

```python
117: # 4. Category Frequency / Count Encodings
118: for col in cat_features:
119:     if X_test is not None:
120:         combined_cat = pd.concat([X[col].astype(str), X_test[col].astype(str)], axis=0)
121:         freq_map = combined_cat.value_counts()
122:     else:
123:         freq_map = X[col].astype(str).value_counts()
124: 
125:     engineered_train[f"freq_{col}"] = X[col].astype(str).map(freq_map).fillna(0).values
126:     if X_test is not None:
```

Plan:

`87:114:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py`

```python
87:         keys = pd.MultiIndex.from_frame(
88:             X.melt(var_name="column", value_name="category")
89:         )
90:         values = self.counts_.reindex(keys, fill_value=0).to_numpy()
91:         return pd.DataFrame(
92:             values.reshape(X.shape, order="F"), index=X.index, columns=X.columns
93:         ).add_prefix("freq_")
94: 
95: 
96: class SortedCategoryCodes(TransformerMixin, BaseEstimator):
97:     """Match per-column LabelEncoder codes for the observed strings."""
98: 
99:     def fit(self, X, y=None):
100:         self.encoder_ = None
101:         if X.shape[1]:
102:             self.encoder_ = OrdinalEncoder(
103:                 handle_unknown="use_encoded_value", unknown_value=-1
104:             ).fit(X)
105:             self.nonmissing_counts_ = X.nunique().to_numpy()
106:         return self
107: 
108:     def transform(self, X):
109:         if self.encoder_ is None:
110:             return X
111:         codes = self.encoder_.transform(X)
112:         # LabelEncoder puts an observed missing value after the sorted strings.
113:         codes = np.where(np.isnan(codes), self.nonmissing_counts_, codes)
114:         return pd.DataFrame(codes.astype(np.int64), index=X.index, columns=X.columns)
```

Proposed correction: Retain the original external test contribution in both count and label encoders while removing outer-scored rows.

**Independent numeric filters fused.** NumericColumnFilter.fit performs nunique constant selection followed by tuple-equivalent duplicate selection in one node. The two preprocessing fits cannot be timed independently.

Original:

`38:51:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py`

```python
38: 
39: # 1. Eliminate zero-variance and duplicated binary/numerical columns
40: constant_cols = [c for c in num_cols if X[c].nunique() <= 1]
41: valid_num_cols = [c for c in num_cols if c not in constant_cols]
42: 
43: # Find duplicated columns on train
44: dup_cols = []
45: seen_series = {}
46: for col in valid_num_cols:
47:     vals_tuple = tuple(X[col].values)
48:     if vals_tuple in seen_series:
49:         dup_cols.append(col)
50:     else:
51:         seen_series[vals_tuple] = col
```

Plan:

`14:30:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py`

```python
14: class NumericColumnFilter(TransformerMixin, BaseEstimator):
15:     """Learn which base columns to keep from the fold's training rows."""
16: 
17:     def fit(self, X, y=None):
18:         numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
19:         nonconstant = numeric.loc[:, numeric.nunique() > 1]
20: 
21:         # The original tuple-key comparison does not equate separately boxed
22:         # NaNs. Only complete numeric columns can match another column that way.
23:         complete = nonconstant.loc[:, nonconstant.notna().all(axis=0)]
24:         duplicates = complete.columns[complete.astype(object).T.duplicated()]
25:         constants = numeric.columns.difference(nonconstant.columns, sort=False)
26:         self.columns_ = X.columns.drop(constants.append(duplicates))
27:         return self
28: 
29:     def transform(self, X):
30:         return X.loc[:, self.columns_]
```

Proposed correction: Split numeric constant selection and numeric duplicate selection into separate fitted nodes, preserving tuple/NaN semantics and source order.

### Leak fixes, side by side

**Full-table numeric pruning/decompositions.** The same numeric selection and decomposition recipes are learned on outer-training rows. Existing optional ICA behavior and component-count formulas are kept.

Original:

`38:76:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py`

```python
38: 
39: # 1. Eliminate zero-variance and duplicated binary/numerical columns
40: constant_cols = [c for c in num_cols if X[c].nunique() <= 1]
41: valid_num_cols = [c for c in num_cols if c not in constant_cols]
42: 
43: # Find duplicated columns on train
44: dup_cols = []
45: seen_series = {}
46: for col in valid_num_cols:
47:     vals_tuple = tuple(X[col].values)
48:     if vals_tuple in seen_series:
49:         dup_cols.append(col)
50:     else:
51:         seen_series[vals_tuple] = col
52: 
53: cleaned_num_cols = [c for c in valid_num_cols if c not in dup_cols]
54: 
55: # 2. Row-wise active sum and aggregate statistics on cleaned numeric/binary columns
56: engineered_train = {}
57: engineered_test = {}
58: 
59: if len(cleaned_num_cols) > 0:
60:     X_num_clean = X[cleaned_num_cols].fillna(0)
61:     engineered_train["row_active_sum"] = X_num_clean.sum(axis=1).values
62:     engineered_train["row_active_mean"] = X_num_clean.mean(axis=1).values
63:     engineered_train["row_active_std"] = X_num_clean.std(axis=1).values
64: 
65:     if X_test is not None:
66:         X_test_num_clean = X_test[cleaned_num_cols].fillna(0)
67:         engineered_test["row_active_sum"] = X_test_num_clean.sum(axis=1).values
68:         engineered_test["row_active_mean"] = X_test_num_clean.mean(axis=1).values
69:         engineered_test["row_active_std"] = X_test_num_clean.std(axis=1).values
70: 
71:     # 3. Linear decomposition embeddings on cleaned binary/numeric space
72:     n_decomp_comp = min(8, max(2, len(cleaned_num_cols) - 1)) if len(cleaned_num_cols) > 1 else 1
73: 
74:     # TruncatedSVD
75:     svd = TruncatedSVD(n_components=n_decomp_comp, random_state=42)
76:     svd_train = svd.fit_transform(X_num_clean)
```

Plan:

`199:231:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py`

```python
199:         row_active_std=numeric.std(axis=1),
200:     )
201:     # The original added no statistics or embeddings when no numeric columns
202:     # survived. The decomposition nodes also return empty frames in that case.
203:     stats = stats.iloc[:, : 3 * (numeric.shape[1] > 0)]
204: 
205:     svd = numeric.skb.apply(
206:         DecompositionBlock(TruncatedSVD(random_state=42), "svd_"),
207:         no_wrap=True,
208:     )
209:     pca = numeric.skb.apply(
210:         DecompositionBlock(PCA(random_state=42), "pca_"),
211:         no_wrap=True,
212:     )
213:     ica = numeric.skb.apply(
214:         DecompositionBlock(
215:             FastICA(random_state=42, max_iter=500, tol=1e-3),
216:             "ica_",
217:             optional=True,
218:         ),
219:         no_wrap=True,
220:     )
221:     grp = numeric.skb.apply(
222:         DecompositionBlock(
223:             GaussianRandomProjection(eps=0.1, random_state=42), "grp_"
224:         ),
225:         no_wrap=True,
226:     )
227:     counts = categorical.skb.apply(CategoryCounts(), no_wrap=True)
228:     engineered = stats.skb.concat([svd, pca, ica, grp, counts], axis=1)
229: 
230:     cat_dtypes = categorical.columns.skb.apply_func(dict.fromkeys, str)
231:     X_cb = base.astype(cat_dtypes).skb.concat([engineered], axis=1)
```

**Early stopping on scored rows.** GetXY carves aligned inner eval sets with the source model budgets and patience50. The native XGB adapter only supplies the library API, not hidden preprocessing.

Original:

`183:197:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py`

```python
183: # 3. Model Training
184: # --- Train CatBoost ---
185: cb_model = CatBoostRegressor(
186:     iterations=1200,
187:     learning_rate=0.02,
188:     depth=4,
189:     l2_leaf_reg=5.0,
190:     subsample=0.8,
191:     random_seed=42,
192:     cat_features=cat_features,
193:     eval_metric="RMSE",
194:     early_stopping_rounds=50,
195:     verbose=False,
196: )
197: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`246:276:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py`

```python
246:     # fraction inside the outer training fold instead, retaining both models'
247:     # iteration budgets and 50-round patience. Both branches use the same rows.
248:     cb_parts = X_cb.skb.apply(
249:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
250:     )
251:     xgb_parts = X_xgb.skb.apply(
252:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
253:     )
254: 
255:     cb_pred = cb_parts["X"].skb.apply(
256:         CloneableCatBoostRegressor(
257:             iterations=1200,
258:             learning_rate=0.02,
259:             depth=4,
260:             l2_leaf_reg=5.0,
261:             subsample=0.8,
262:             random_seed=42,
263:             eval_metric="RMSE",
264:             verbose=False,
265:         ),
266:         y=cb_parts.get("y", y),
267:         fit_kwargs={
268:             "cat_features": cat_names,
269:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
270:             "early_stopping_rounds": 50,
271:             "verbose": False,
272:         },
273:     )
274:     xgb_pred = xgb_parts["X"].skb.apply(
275:         NativeXGBRegressor(
276:             params={
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6589732681480299] [pass]
original score(s): [0.6615357047839574] [pass]
stratum score (best): [0.6589732681480299] [pass]
comparison: 0.6589732681480299 vs 0.6615357047839574  delta -0.00256244  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0025624366359274786`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train3_improve3_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve3_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py`

### Replica and shared computation

Separate constant and duplicate filters preserve source all-column hygiene. Normalized training category frequency, median/MinMaxScaler/OHE, NumPy row active count/mean/population variance/sparsity, SVD/PCA cap6, KMeans k=min(6,n), seed42, batch1024/max_iter100/n_init=auto/min-distance, raw feature order, model parameters and blend remain. DMatrixXGBRegressor preserves native matrix construction and explicitly predicts all retained rounds.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** The source includes external test strings in its label vocabulary. Plan FrameEncoder(OrdinalEncoder) reads only outer-training categoricals, in addition to correctly excluding scored rows.

Original:

`180:190:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve3_sol2.py`

```python
180: for col in cat_features:
181:     le = LabelEncoder()
182:     if X_test is not None and col in X_test.columns:
183:         combined_vals = list(
184:             set(X[col].astype(str)).union(set(X_test[col].astype(str)))
185:         )
186:         le.fit(combined_vals)
187:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
188:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
189:     else:
190:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
```

Plan:

`216:229:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py`

```python
216:     # OrdinalEncoder matches LabelEncoder's sorted codes for known strings.
217:     # Unseen strings get -1 instead of learning a vocabulary from held-out rows
218:     # or from test.csv.
219:     label_encoded = categoricals.skb.apply(
220:         FrameEncoder(
221:             OrdinalEncoder(
222:                 handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64
223:             )
224:         ),
225:         no_wrap=True,
226:     )
227:     xgb_raw = concat([numeric, label_encoded], axis=1)[pruned.columns]
228:     xgb_features = (
229:         concat([xgb_raw, engineered], axis=1)
```

Proposed correction: Retain the external test code vocabulary after applying fold-fitted hygiene, while preserving source sorted encoding and raw/engineered order.

### Leak fixes, side by side

**Full-table hygiene/frequency/scaler/OHE/manifold fits.** Each fit now uses outer-training rows. Learned filters and projection/cluster operations are separate nodes, and stateless summary/minimum arithmetic remains recorded.

Original:

`37:67:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve3_sol2.py`

```python
37: constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
38: if constant_cols:
39:     X = X.drop(columns=constant_cols)
40:     if X_test is not None:
41:         X_test = X_test.drop(columns=[c for c in constant_cols if c in X_test.columns])
42:     cat_features = [c for c in cat_features if c not in constant_cols]
43: 
44: dup_mask = X.T.duplicated()
45: if dup_mask.any():
46:     dup_cols = X.columns[dup_mask].tolist()
47:     X = X.drop(columns=dup_cols)
48:     if X_test is not None:
49:         X_test = X_test.drop(columns=[c for c in dup_cols if c in X_test.columns])
50:     cat_features = [c for c in cat_features if c not in dup_cols]
51: 
52: num_cols = [c for c in X.columns if c not in cat_features]
53: 
54: # 2. Frequency encoding for categorical features
55: freq_features_train = {}
56: freq_features_test = {}
57: for col in cat_features:
58:     freq = X[col].astype(str).value_counts(normalize=True)
59:     freq_features_train[f"{col}_freq"] = X[col].astype(str).map(freq).fillna(0).values
60:     if X_test is not None:
61:         freq_features_test[f"{col}_freq"] = X_test[col].astype(str).map(freq).fillna(0).values
62: 
63: # 3. Scaled dense representation for row-wise summary stats and latent decompositions
64: ohe_train_parts = []
65: ohe_test_parts = []
66: 
67: if len(num_cols) > 0:
```

Plan:

`166:213:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py`

```python
166: 
167:     # 3. Preprocess and fit — learn pruning, encodings, and decompositions on
168:     #    outer training rows only, rather than on the full training CSV.
169:     concat = skrub.deferred(pd.concat)
170:     nonconstant = X.skb.select(s.filter(lambda c: c.nunique(dropna=False) > 1))
171:     pruned = nonconstant.skb.apply(DropDuplicateColumns(), no_wrap=True)
172: 
173:     numeric_selector = s.filter(pd.api.types.is_numeric_dtype)
174:     numeric = pruned.skb.select(numeric_selector)
175:     categoricals = pruned.skb.select(~numeric_selector).astype(str)
176: 
177:     frequencies = categoricals.skb.apply(FrequencyEncoder(), no_wrap=True)
178:     scaled = numeric.skb.apply(MedianFill(), no_wrap=True).skb.apply(
179:         FrameEncoder(MinMaxScaler(feature_range=(0, 1))), no_wrap=True
180:     )
181:     one_hot = categoricals.skb.apply(
182:         FrameEncoder(
183:             OneHotEncoder(handle_unknown="ignore", sparse_output=False),
184:             preserve_columns=False,
185:         ),
186:         no_wrap=True,
187:     )
188: 
189:     Z = concat([scaled, one_hot], axis=1, ignore_index=True)
190:     # Match the original one-column zero fallback when both groups are empty.
191:     Z = Z.reindex(columns=Z.columns.union(pd.RangeIndex(1), sort=False), fill_value=0.0)
192: 
193:     z_values = Z.to_numpy()
194:     stats = Z[[]].assign(
195:         row_active_sum=(z_values > 0).sum(axis=1),
196:         row_mean=z_values.mean(axis=1),
197:         row_var=z_values.var(axis=1),
198:         row_sparsity=(z_values == 0).mean(axis=1),
199:     )
200: 
201:     svd = Z.skb.apply(
202:         LatentProjection(TruncatedSVD(random_state=42), "latent_svd_"),
203:         no_wrap=True,
204:     )
205:     pca = Z.skb.apply(
206:         LatentProjection(PCA(random_state=42), "latent_pca_"),
207:         no_wrap=True,
208:     )
209:     distances = Z.skb.apply(KMeansDistances(), no_wrap=True)
210:     distances = distances.assign(dist_kmeans_min=distances.min(axis=1))
211:     engineered = concat([frequencies, stats, svd, pca, distances], axis=1)
212: 
213:     cb_raw = concat([numeric, categoricals], axis=1)[pruned.columns]
```

**Early stopping on scored rows.** Aligned GetXY inner stopping sets retain source budgets and patience50.

Original:

`204:218:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve3_sol2.py`

```python
204: # 3. Model Training
205: # --- Train CatBoost ---
206: cb_model = CatBoostRegressor(
207:     iterations=1200,
208:     learning_rate=0.02,
209:     depth=4,
210:     l2_leaf_reg=5.0,
211:     subsample=0.8,
212:     random_seed=42,
213:     cat_features=cat_features,
214:     eval_metric="RMSE",
215:     early_stopping_rounds=50,
216:     verbose=False,
217: )
218: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`234:260:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py`

```python
234:     # The original early-stopped on the rows it scored. Both boosters now use
235:     # the same inner 80/20 split of the outer training rows for early stopping.
236:     cb_parts = cb_features.skb.apply(GetXY(), y=y, no_wrap=True)
237:     xgb_parts = xgb_features.skb.apply(GetXY(), y=y, no_wrap=True)
238: 
239:     cb_model = CloneableCatBoostRegressor(
240:         iterations=1200,
241:         learning_rate=0.02,
242:         depth=4,
243:         l2_leaf_reg=5.0,
244:         subsample=0.8,
245:         random_seed=42,
246:         eval_metric="RMSE",
247:         verbose=False,
248:     )
249:     cb_pred = cb_parts["X"].skb.apply(
250:         cb_model,
251:         y=cb_parts.get("y", y),
252:         fit_kwargs={
253:             "cat_features": categoricals.columns.tolist(),
254:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
255:             "early_stopping_rounds": 50,
256:             "verbose": False,
257:         },
258:     )
259: 
260:     xgb_model = DMatrixXGBRegressor(
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6575220169831547] [pass]
original score(s): [0.6600325748197372] [pass]
stratum score (best): [0.6575220169831547] [pass]
comparison: 0.6575220169831547 vs 0.6600325748197372  delta -0.00251056  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0025105578365824943`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train3_improve4_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

### Replica and shared computation

Optional-ID handling, all-column constant/Series.equals duplicate pruning with dtype-sensitive keys, first-ten combinations over all categories, raw+pair then frequency/target/row/PCA/SVD/optionalICA block order, smooth-weight10/5fold/seed42 target encoding, median/stat/StandardScaler recipes, decomposition cap6/ICA500/tol=.001, common model parameters and blend remain. Native DMatrix and all-retained-round prediction are preserved. Numeric raw columns still use zero filling; median-filled values feed only engineered features as in source.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test label vocabulary removed.** Source LabelEncoder includes external test values for raw and paired categorical columns. FoldLabelEncoding now learns only the fold's active_categories and the file reads no test table.

Original:

`193:201:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

```python
193: for col in active_cat_cols:
194:     le = LabelEncoder()
195:     if X_test is not None and col in X_test.columns:
196:         combined_vals = list(set(X[col].astype(str)).union(set(X_test[col].astype(str))))
197:         le.fit(combined_vals)
198:         X_xgb[col] = le.transform(X_xgb[col].astype(str))
199:         X_test_xgb[col] = le.transform(X_test_xgb[col].astype(str))
200:     else:
201:         X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
```

Plan:

`285:294:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

```python
285:             prefix="decomp_ica_",
286:             skip_on_fit_error=True,
287:         ),
288:         no_wrap=True,
289:     )
290: 
291:     # Median-filled values feed only the engineered features. The original
292:     # numeric columns still use zero fill in both model matrices.
293:     numeric_base = numeric.apply(pd.to_numeric, errors="coerce").fillna(0)
294:     cb_base = numeric_base.skb.concat([categories], axis=1)[kept.columns]
```

Proposed correction: Retain test categories and generate the same ten pair columns for the reference; fit sorted code maps on outer-training+test after fold-fitted hygiene.

**Added categorical missing-value fill.** Source pair construction, frequency maps, target maps (L94), native CatBoost categories (L168:175), and label encoding (L193:205) use astype(str) without category fill. Plan L251 fills before pair/frequency/target/ordinal/native branches, changing pair propagation, learned frequency/target groups and native categorical inputs. Source test-union LabelEncoder already coerces a whole missing label to Unicode "nan"; the raw-label branch does not establish a code change from filling alone. Pair-label identities can still change when operands are filled before concatenation. Its raw numeric zero fill (L293) correctly preserves the source noncategorical branch; that separate operation does not authorize these category changes. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`63:85:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

```python
63: 
64: for col1, col2 in cat_pairs:
65:     pair_name = f"{col1}_x_{col2}"
66:     inter_train_dict[pair_name] = X[col1].astype(str) + "_" + X[col2].astype(str)
67:     if X_test is not None:
68:         inter_test_dict[pair_name] = X_test[col1].astype(str) + "_" + X_test[col2].astype(str)
69:     active_cat_cols.append(pair_name)
70: 
71: if inter_train_dict:
72:     X = pd.concat([X, pd.DataFrame(inter_train_dict, index=X.index)], axis=1)
73:     if X_test is not None:
74:         X_test = pd.concat([X_test, pd.DataFrame(inter_test_dict, index=X_test.index)], axis=1)
75: 
76: # 4. Feature Engineering (Frequency, Target Encoding, Row Statistics, Decompositions)
77: eng_train_dict = {}
78: eng_test_dict = {}
79: 
80: # Frequency Encodings
81: for col in active_cat_cols:
82:     freq_map = X[col].astype(str).value_counts(normalize=True).to_dict()
83:     eng_train_dict[f"{col}_freq"] = X[col].astype(str).map(freq_map).fillna(0).values
84:     if X_test is not None:
85:         eng_test_dict[f"{col}_freq"] = X_test[col].astype(str).map(freq_map).fillna(0).values
```

Plan:

`248:253:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

```python
248:     kept = kept.skb.apply(DropDuplicateColumns(), no_wrap=True)
249:     numeric = kept.skb.select(NUMERIC)
250:     # Preserve legacy astype(str) behavior for CSV NaNs under pandas 3.
251:     categories = kept.skb.select(~NUMERIC).astype(str).fillna("nan")
252:     interactions = categories.skb.apply(CategoricalInteractions(), no_wrap=True)
253:     active_categories = categories.skb.concat([interactions], axis=1)
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Pre-split feature hygiene/frequency/OOF target maps.** Fitted filters and category maps now exclude scored rows. The OOF training recipe and held-out full-map transform are preserved; the global prior does not include scored labels.

Original:

`36:107:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

```python
36: if len(constant_cols) > 0:
37:     X = X.drop(columns=constant_cols)
38:     if X_test is not None:
39:         X_test = X_test.drop(columns=[c for c in constant_cols if c in X_test.columns])
40: 
41: dup_cols = []
42: cols_to_check = list(X.columns)
43: for i in range(len(cols_to_check)):
44:     for j in range(i + 1, len(cols_to_check)):
45:         col_i = cols_to_check[i]
46:         col_j = cols_to_check[j]
47:         if col_j not in dup_cols and X[col_i].equals(X[col_j]):
48:             dup_cols.append(col_j)
49: 
50: if len(dup_cols) > 0:
51:     X = X.drop(columns=dup_cols)
52:     if X_test is not None:
53:         X_test = X_test.drop(columns=[c for c in dup_cols if c in X_test.columns])
54: 
55: cat_features = [c for c in cat_features if c in X.columns]
56: num_cols = [c for c in X.columns if c not in cat_features]
57: 
58: # 3. Categorical Interaction Features
59: active_cat_cols = list(cat_features)
60: cat_pairs = list(combinations(cat_features, 2))[:10]
61: inter_train_dict = {}
62: inter_test_dict = {}
63: 
64: for col1, col2 in cat_pairs:
65:     pair_name = f"{col1}_x_{col2}"
66:     inter_train_dict[pair_name] = X[col1].astype(str) + "_" + X[col2].astype(str)
67:     if X_test is not None:
68:         inter_test_dict[pair_name] = X_test[col1].astype(str) + "_" + X_test[col2].astype(str)
69:     active_cat_cols.append(pair_name)
70: 
71: if inter_train_dict:
72:     X = pd.concat([X, pd.DataFrame(inter_train_dict, index=X.index)], axis=1)
73:     if X_test is not None:
74:         X_test = pd.concat([X_test, pd.DataFrame(inter_test_dict, index=X_test.index)], axis=1)
75: 
76: # 4. Feature Engineering (Frequency, Target Encoding, Row Statistics, Decompositions)
77: eng_train_dict = {}
78: eng_test_dict = {}
79: 
80: # Frequency Encodings
81: for col in active_cat_cols:
82:     freq_map = X[col].astype(str).value_counts(normalize=True).to_dict()
83:     eng_train_dict[f"{col}_freq"] = X[col].astype(str).map(freq_map).fillna(0).values
84:     if X_test is not None:
85:         eng_test_dict[f"{col}_freq"] = X_test[col].astype(str).map(freq_map).fillna(0).values
86: 
87: # Smooth Out-Of-Fold Target Encoding
88: y_series = pd.Series(y, index=X.index).astype(float)
89: global_mean = y_series.mean()
90: smooth_weight = 10.0
91: kf = KFold(n_splits=5, shuffle=True, random_state=42)
92: 
93: for col in active_cat_cols:
94:     col_str = X[col].astype(str)
95:     oof_te = np.full(len(X), global_mean)
96:     
97:     for tr_idx, val_idx in kf.split(X, y_series):
98:         X_tr_col, y_tr = col_str.iloc[tr_idx], y_series.iloc[tr_idx]
99:         stats = y_tr.groupby(X_tr_col).agg(["count", "mean"])
100:         smoothed = (stats["count"] * stats["mean"] + smooth_weight * global_mean) / (stats["count"] + smooth_weight)
101:         oof_te[val_idx] = col_str.iloc[val_idx].map(smoothed).fillna(global_mean).values
102: 
103:     eng_train_dict[f"{col}_target_enc"] = oof_te
104: 
105:     if X_test is not None:
106:         full_stats = y_series.groupby(col_str).agg(["count", "mean"])
107:         full_smoothed = (full_stats["count"] * full_stats["mean"] + smooth_weight * global_mean) / (full_stats["count"] + smooth_weight)
```

Plan:

`245:260:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

```python
245:     # 3. Preprocess and fit. Pruning, encoding, imputation, scaling, and
246:     # decompositions now learn from outer training rows, not the full CSV.
247:     kept = X.skb.select(s.filter(lambda col: col.nunique(dropna=False) > 1))
248:     kept = kept.skb.apply(DropDuplicateColumns(), no_wrap=True)
249:     numeric = kept.skb.select(NUMERIC)
250:     # Preserve legacy astype(str) behavior for CSV NaNs under pandas 3.
251:     categories = kept.skb.select(~NUMERIC).astype(str).fillna("nan")
252:     interactions = categories.skb.apply(CategoricalInteractions(), no_wrap=True)
253:     active_categories = categories.skb.concat([interactions], axis=1)
254: 
255:     frequencies = active_categories.skb.apply(FrequencyEncoding(), no_wrap=True)
256:     target_encodings = active_categories.skb.apply(
257:         SmoothOOFTargetEncoding(smooth_weight=10.0, n_splits=5, random_state=42),
258:         y=y,
259:         no_wrap=True,
260:     )
```

**Pre-split median/scaler/decomposition fits.** The same statistics, scaling and independent projection recipes are learned within folds.

Original:

`112:157:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

```python
112: if len(num_cols) > 0:
113:     eng_train_dict["row_sum"] = numeric_clean_train.sum(axis=1).values
114:     eng_train_dict["row_mean"] = numeric_clean_train.mean(axis=1).values
115:     eng_train_dict["row_std"] = numeric_clean_train.std(axis=1).fillna(0).values
116:     eng_train_dict["row_zero_count"] = (numeric_clean_train == 0).sum(axis=1).values
117:     eng_train_dict["row_sparsity"] = (numeric_clean_train == 0).mean(axis=1).values
118: 
119:     if X_test is not None:
120:         numeric_clean_test = X_test[num_cols].fillna(X[num_cols].median(numeric_only=True)).fillna(0)
121:         eng_test_dict["row_sum"] = numeric_clean_test.sum(axis=1).values
122:         eng_test_dict["row_mean"] = numeric_clean_test.mean(axis=1).values
123:         eng_test_dict["row_std"] = numeric_clean_test.std(axis=1).fillna(0).values
124:         eng_test_dict["row_zero_count"] = (numeric_clean_test == 0).sum(axis=1).values
125:         eng_test_dict["row_sparsity"] = (numeric_clean_test == 0).mean(axis=1).values
126: 
127: # Dimensionality Reductions (PCA, TruncatedSVD, FastICA)
128: scaler = StandardScaler()
129: scaled_train_num = scaler.fit_transform(numeric_clean_train)
130: if X_test is not None:
131:     scaled_test_num = scaler.transform(numeric_clean_test)
132: 
133: n_components = min(6, max(2, scaled_train_num.shape[1] - 1)) if scaled_train_num.shape[1] > 1 else 1
134: 
135: pca = PCA(n_components=n_components, random_state=42)
136: pca_tr = pca.fit_transform(scaled_train_num)
137: for i in range(n_components):
138:     eng_train_dict[f"decomp_pca_{i}"] = pca_tr[:, i]
139: if X_test is not None:
140:     pca_te = pca.transform(scaled_test_num)
141:     for i in range(n_components):
142:         eng_test_dict[f"decomp_pca_{i}"] = pca_te[:, i]
143: 
144: svd = TruncatedSVD(n_components=n_components, random_state=42)
145: svd_tr = svd.fit_transform(scaled_train_num)
146: for i in range(n_components):
147:     eng_train_dict[f"decomp_svd_{i}"] = svd_tr[:, i]
148: if X_test is not None:
149:     svd_te = svd.transform(scaled_test_num)
150:     for i in range(n_components):
151:         eng_test_dict[f"decomp_svd_{i}"] = svd_te[:, i]
152: 
153: try:
154:     ica = FastICA(n_components=n_components, random_state=42, max_iter=500, tol=1e-3)
155:     ica_tr = ica.fit_transform(scaled_train_num)
156:     for i in range(n_components):
157:         eng_train_dict[f"decomp_ica_{i}"] = ica_tr[:, i]
```

Plan:

`262:284:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

```python
262:     numeric_clean = numeric.skb.apply(NumericMedianFill(), no_wrap=True)
263:     zeros = numeric_clean == 0
264:     row_statistics = numeric_clean.iloc[:, :0].assign(
265:         row_sum=numeric_clean.sum(axis=1),
266:         row_mean=numeric_clean.mean(axis=1),
267:         row_std=numeric_clean.std(axis=1).fillna(0),
268:         row_zero_count=zeros.sum(axis=1),
269:         row_sparsity=zeros.mean(axis=1),
270:     )
271:     scaled = numeric_clean.skb.apply(
272:         StandardScaler().set_output(transform="pandas"), no_wrap=True
273:     )
274:     pca = scaled.skb.apply(
275:         NamedDecomposition(PCA(random_state=42), prefix="decomp_pca_"),
276:         no_wrap=True,
277:     )
278:     svd = scaled.skb.apply(
279:         NamedDecomposition(TruncatedSVD(random_state=42), prefix="decomp_svd_"),
280:         no_wrap=True,
281:     )
282:     ica = scaled.skb.apply(
283:         NamedDecomposition(
284:             FastICA(random_state=42, max_iter=500, tol=1e-3),
```

**Early stopping on scored rows.** Both boosters reserve aligned inner evaluation rows, retaining budgets and patience50.

Original:

`215:229:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py`

```python
215: # 6. Model Training
216: # --- CatBoost ---
217: cb_model = CatBoostRegressor(
218:     iterations=1200,
219:     learning_rate=0.02,
220:     depth=4,
221:     l2_leaf_reg=5.0,
222:     subsample=0.8,
223:     random_seed=42,
224:     cat_features=active_cat_cols,
225:     eval_metric="RMSE",
226:     early_stopping_rounds=50,
227:     verbose=False,
228: )
229: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`308:339:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py`

```python
308:     # The source early-stopped on the scored hold-out. Keep the patience and
309:     # round limits, but carve an eval set out of the outer training rows.
310:     # The two GetXY nodes use the same seed and row order, so their splits align.
311:     cb_parts = X_cb.skb.apply(GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True)
312:     xgb_parts = X_xgb.skb.apply(
313:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
314:     )
315:     cb_pred = cb_parts["X"].skb.apply(
316:         CloneableCatBoostRegressor(
317:             iterations=1200,
318:             learning_rate=0.02,
319:             depth=4,
320:             l2_leaf_reg=5.0,
321:             subsample=0.8,
322:             random_seed=42,
323:             eval_metric="RMSE",
324:             verbose=False,
325:         ),
326:         y=cb_parts.get("y", y),
327:         fit_kwargs={
328:             "cat_features": active_categories.columns.tolist(),
329:             "eval_set": (cb_parts["X_val"], cb_parts["y_val"]),
330:             "early_stopping_rounds": 50,
331:             "verbose": False,
332:         },
333:     )
334:     xgb_pred = xgb_parts["X"].skb.apply(
335:         NativePredictionXGBRegressor(
336:             objective="reg:squarederror",
337:             eval_metric="rmse",
338:             learning_rate=0.008,
339:             max_depth=3,
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6524722375954393] [pass]
original score(s): [0.6598708951799758] [pass]
stratum score (best): [0.6524722375954393] [pass]
comparison: 0.6524722375954393 vs 0.6598708951799758  delta -0.00739866  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0073986575845365055`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## 2/train4_sol2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

### Replica and shared computation

Same scored source as train3_improve1_sol2: numeric-only constant+tuple-duplicate filtering; raw order; numeric zero-filled row sum/mean/sample std; SVD/PCA/optionalICA/GaussianProjection cap8/seed42, ICA500/tol=.001, Gaussian eps=.1; frequency counts; common CatBoost1200/XGBoost1500 parameter sets, patience50 and .5 blend. The conversion adds explicit unknown-code zero fallback as part of fold-local encoding.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Legitimate test counts and label vocabulary removed.** Source count features use train+test and source labels do too (159:170). Both fitted category encoders in this plan receive only fold strings, and test.csv is omitted.

Original:

`117:126:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
117: # 4. Category Frequency / Count Encodings
118: for col in cat_features:
119:     if X_test is not None:
120:         combined_cat = pd.concat([X[col].astype(str), X_test[col].astype(str)], axis=0)
121:         freq_map = combined_cat.value_counts()
122:     else:
123:         freq_map = X[col].astype(str).value_counts()
124: 
125:     engineered_train[f"freq_{col}"] = X[col].astype(str).map(freq_map).fillna(0).values
126:     if X_test is not None:
```

Plan:

`81:129:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
81:     """Learn separate string counts for each categorical column."""
82: 
83:     @staticmethod
84:     def _keys(X):
85:         return pd.MultiIndex.from_arrays(
86:             [
87:                 np.repeat(np.arange(X.shape[1]), len(X)),
88:                 X.to_numpy().ravel(order="F"),
89:             ],
90:             names=["column_position", "category"],
91:         )
92: 
93:     def fit(self, X, y=None):
94:         self.counts_ = (
95:             pd.Series(1, index=self._keys(X), dtype=np.int64)
96:             .groupby(level=[0, 1], sort=False)
97:             .sum()
98:         )
99:         return self
100: 
101:     def transform(self, X):
102:         counts = self.counts_.reindex(self._keys(X), fill_value=0)
103:         return pd.DataFrame(
104:             counts.to_numpy().reshape(X.shape, order="F"),
105:             columns="freq_" + X.columns,
106:             index=X.index,
107:         )
108: 
109: 
110: class CategoryLabels(TransformerMixin, BaseEstimator):
111:     """Use LabelEncoder's sorted string order independently in each column."""
112: 
113:     def fit(self, X, y=None):
114:         self.encoder_ = None
115:         if X.shape[1]:
116:             self.encoder_ = OrdinalEncoder(
117:                 dtype=np.int64,
118:                 handle_unknown="use_encoded_value",
119:                 unknown_value=-1,
120:             ).fit(X)
121:         return self
122: 
123:     def transform(self, X):
124:         if self.encoder_ is None:
125:             return X
126:         return pd.DataFrame(
127:             self.encoder_.transform(X), columns=X.columns, index=X.index
128:         )
129: 
```

Proposed correction: Retain external test counts and sorted vocabulary while excluding outer-scored rows.

**Independent numeric filters fused.** DropConstantAndDuplicateNumerics.fit combines nunique constant selection and tuple-equivalent duplicate detection inside one node.

Original:

`38:51:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
38: 
39: # 1. Eliminate zero-variance and duplicated binary/numerical columns
40: constant_cols = [c for c in num_cols if X[c].nunique() <= 1]
41: valid_num_cols = [c for c in num_cols if c not in constant_cols]
42: 
43: # Find duplicated columns on train
44: dup_cols = []
45: seen_series = {}
46: for col in valid_num_cols:
47:     vals_tuple = tuple(X[col].values)
48:     if vals_tuple in seen_series:
49:         dup_cols.append(col)
50:     else:
51:         seen_series[vals_tuple] = col
```

Plan:

`14:34:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
14: class DropConstantAndDuplicateNumerics(TransformerMixin, BaseEstimator):
15:     """Learn which original columns to retain, without changing their order."""
16: 
17:     def fit(self, X, y=None):
18:         numeric = X.loc[:, X.dtypes.map(pd.api.types.is_numeric_dtype)]
19:         constant = numeric.nunique().le(1)
20:         varying = numeric.loc[:, ~constant]
21: 
22:         # In the original tuple comparison, distinct float NaNs do not compare
23:         # equal. Keep columns with NaNs out of duplicate detection, not out of X.
24:         comparable = varying.loc[:, ~varying.isna().any(axis=0)]
25:         transposed = comparable.astype(object).T
26:         duplicates = transposed.index[transposed.duplicated(keep="first")]
27: 
28:         self.columns_ = X.columns[
29:             ~X.columns.isin(constant.index[constant].append(duplicates))
30:         ]
31:         return self
32: 
33:     def transform(self, X):
34:         return X.loc[:, self.columns_]
```

Proposed correction: Expose sequential numeric constant-selection and duplicate-selection estimators, retaining source NaN semantics/order.

**Native DMatrix training representation changed.** AllRoundsXGBRegressor overrides predict only, leaving inherited hist training on QuantileDMatrix. Source builds native DMatrix inputs.

Original:

`199:223:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
199: # --- Train XGBoost ---
200: dtrain = xgb.DMatrix(X_train_xgb, label=y_train)
201: dval = xgb.DMatrix(X_val_xgb, label=y_val)
202: 
203: xgb_params = {
204:     "objective": "reg:squarederror",
205:     "eval_metric": "rmse",
206:     "learning_rate": 0.008,
207:     "max_depth": 3,
208:     "subsample": 0.75,
209:     "colsample_bytree": 0.7,
210:     "alpha": 2.0,
211:     "lambda": 5.0,
212:     "random_state": 42,
213:     "tree_method": "hist",
214: }
215: xgb_model = xgb.train(
216:     xgb_params,
217:     dtrain,
218:     num_boost_round=1500,
219:     evals=[(dtrain, "train"), (dval, "val")],
220:     early_stopping_rounds=50,
221:     verbose_eval=False,
222: )
223: 
```

Plan:

`156:160:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
156: class AllRoundsXGBRegressor(xgb.XGBRegressor):
157:     def predict(self, X):
158:         # The original Booster.predict used every retained round, including
159:         # rounds after best_iteration. XGBRegressor.predict defaults to fewer.
160:         return self.get_booster().predict(xgb.DMatrix(X))
```

Proposed correction: Restore native DMatrix construction as well as current all-retained-round prediction, without changing any source parameters.

**Added categorical missing-value fill.** Source count maps use astype(str).value_counts() and thus exclude missing under pandas3; source native CatBoost casts without filling (L138:147), and label encoding happens before numeric zero fill (L159:173). Plan L191 fills first. It includes missing values as literal category counts and changes raw native categorical missingness. The source test-union label call already coerces NaN to Unicode "nan", so a label-code change from this fill alone is not established for that branch. The no-reference direct-Series fallback retains a distinct missing class. The count/native-category defects remain independent of that source label coercion. Installed pandas3 preserves missing values through astype(str); the legacy-compatibility comment is not an allowed leak fix. This is a boundary-case semantic defect, not evidence that the actual null-free score moved.

Original:

`117:127:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
117: # 4. Category Frequency / Count Encodings
118: for col in cat_features:
119:     if X_test is not None:
120:         combined_cat = pd.concat([X[col].astype(str), X_test[col].astype(str)], axis=0)
121:         freq_map = combined_cat.value_counts()
122:     else:
123:         freq_map = X[col].astype(str).value_counts()
124: 
125:     engineered_train[f"freq_{col}"] = X[col].astype(str).map(freq_map).fillna(0).values
126:     if X_test is not None:
127:         engineered_test[f"freq_{col}"] = X_test[col].astype(str).map(freq_map).fillna(0).values
```

Plan:

`188:191:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
188:     categorical = filtered.skb.select(~numeric_selector)
189:     # Preserve the original stringification of CSV NaNs on pandas versions
190:     # where astype(str) keeps missing values instead of producing "nan".
191:     strings = categorical.astype(str).fillna("nan")
```

Proposed correction: Remove the added categorical fill while preserving the original astype(str) and pandas3 missing semantics. Keep null handling already present at its original stage (post-map fallbacks, OHE/LabelEncoder handling, and final numeric zero fill). If an encoder adapter needs special missing-code handling to match LabelEncoder, implement that exact mapping rather than inventing a string token. Preserve existing source error behavior where native CatBoost receives an unsupported missing category; do not silently make this a new imputation policy.

### Leak fixes, side by side

**Pre-split numeric pruning/projection/count fits.** Learned numeric selection, decompositions and encodings now fit outer-training rows; source formulas/hyperparameters are retained apart from the defects above.

Original:

`38:76:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
38: 
39: # 1. Eliminate zero-variance and duplicated binary/numerical columns
40: constant_cols = [c for c in num_cols if X[c].nunique() <= 1]
41: valid_num_cols = [c for c in num_cols if c not in constant_cols]
42: 
43: # Find duplicated columns on train
44: dup_cols = []
45: seen_series = {}
46: for col in valid_num_cols:
47:     vals_tuple = tuple(X[col].values)
48:     if vals_tuple in seen_series:
49:         dup_cols.append(col)
50:     else:
51:         seen_series[vals_tuple] = col
52: 
53: cleaned_num_cols = [c for c in valid_num_cols if c not in dup_cols]
54: 
55: # 2. Row-wise active sum and aggregate statistics on cleaned numeric/binary columns
56: engineered_train = {}
57: engineered_test = {}
58: 
59: if len(cleaned_num_cols) > 0:
60:     X_num_clean = X[cleaned_num_cols].fillna(0)
61:     engineered_train["row_active_sum"] = X_num_clean.sum(axis=1).values
62:     engineered_train["row_active_mean"] = X_num_clean.mean(axis=1).values
63:     engineered_train["row_active_std"] = X_num_clean.std(axis=1).values
64: 
65:     if X_test is not None:
66:         X_test_num_clean = X_test[cleaned_num_cols].fillna(0)
67:         engineered_test["row_active_sum"] = X_test_num_clean.sum(axis=1).values
68:         engineered_test["row_active_mean"] = X_test_num_clean.mean(axis=1).values
69:         engineered_test["row_active_std"] = X_test_num_clean.std(axis=1).values
70: 
71:     # 3. Linear decomposition embeddings on cleaned binary/numeric space
72:     n_decomp_comp = min(8, max(2, len(cleaned_num_cols) - 1)) if len(cleaned_num_cols) > 1 else 1
73: 
74:     # TruncatedSVD
75:     svd = TruncatedSVD(n_components=n_decomp_comp, random_state=42)
76:     svd_train = svd.fit_transform(X_num_clean)
```

Plan:

`190:224:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
190:     # where astype(str) keeps missing values instead of producing "nan".
191:     strings = categorical.astype(str).fillna("nan")
192: 
193:     numeric_filled = numeric.fillna(0)
194:     empty = numeric_filled.iloc[:, :0]
195:     row_stats = empty.assign(
196:         row_active_sum=numeric_filled.sum(axis=1),
197:         row_active_mean=numeric_filled.mean(axis=1),
198:         row_active_std=numeric_filled.std(axis=1),
199:     )
200:     row_stats = (numeric_filled.shape[1] > 0).skb.if_else(row_stats, empty)
201: 
202:     svd = numeric_filled.skb.apply(
203:         DecompositionBlock(TruncatedSVD(random_state=42), "svd"), no_wrap=True
204:     )
205:     pca = numeric_filled.skb.apply(
206:         DecompositionBlock(PCA(random_state=42), "pca"), no_wrap=True
207:     )
208:     ica = numeric_filled.skb.apply(
209:         DecompositionBlock(
210:             FastICA(random_state=42, max_iter=500, tol=1e-3), "ica", optional=True
211:         ),
212:         no_wrap=True,
213:     )
214:     grp = numeric_filled.skb.apply(
215:         DecompositionBlock(
216:             GaussianRandomProjection(eps=0.1, random_state=42), "grp"
217:         ),
218:         no_wrap=True,
219:     )
220:     frequencies = strings.skb.apply(CategoryCounts(), no_wrap=True)
221:     engineered = row_stats.skb.concat([svd, pca, ica, grp, frequencies], axis=1)
222: 
223:     cb_base = numeric.skb.concat([strings], axis=1).reindex(columns=filtered.columns)
224:     X_cb = cb_base.skb.concat([engineered], axis=1)
```

**Early stopping on scored rows.** Both booster branches draw aligned inner20% eval sets; original round caps and patience50 remain.

Original:

`183:197:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py`

```python
183: # 3. Model Training
184: # --- Train CatBoost ---
185: cb_model = CatBoostRegressor(
186:     iterations=1200,
187:     learning_rate=0.02,
188:     depth=4,
189:     l2_leaf_reg=5.0,
190:     subsample=0.8,
191:     random_seed=42,
192:     cat_features=cat_features,
193:     eval_metric="RMSE",
194:     early_stopping_rounds=50,
195:     verbose=False,
196: )
197: cb_model.fit(X_train_cb, y_train, eval_set=(X_val_cb, y_val), verbose=False)
```

Plan:

`238:270:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py`

```python
238:     # holdout for scoring only, and use the same inner 80/20 split for both models.
239:     cb_split = X_cb.skb.apply(
240:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
241:     )
242:     xgb_split = X_xgb.skb.apply(
243:         GetXY(test_size=0.2, random_state=42), y=y, no_wrap=True
244:     )
245: 
246:     cb_pred = cb_split["X"].skb.apply(
247:         CloneableCatBoostRegressor(
248:             iterations=1200,
249:             learning_rate=0.02,
250:             depth=4,
251:             l2_leaf_reg=5.0,
252:             subsample=0.8,
253:             random_seed=42,
254:             eval_metric="RMSE",
255:             verbose=False,
256:         ),
257:         y=cb_split.get("y", y),
258:         fit_kwargs={
259:             "cat_features": cat_features,
260:             "eval_set": (cb_split["X_val"], cb_split["y_val"]),
261:             "early_stopping_rounds": 50,
262:             "verbose": False,
263:         },
264:     )
265: 
266:     xgb_fit_X = xgb_split["X"]
267:     xgb_fit_y = xgb_split.get("y", y)
268:     xgb_pred = xgb_fit_X.skb.apply(
269:         AllRoundsXGBRegressor(
270:             n_estimators=1500,
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6589732681480299] [pass]
original score(s): [0.6615357047839574] [pass]
stratum score (best): [0.6589732681480299] [pass]
comparison: 0.6589732681480299 vs 0.6615357047839574  delta -0.00256244  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0025624366359274786`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).
## ensemble/ensemble0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/ensemble/ensemble0.py`

Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py`

### Replica and shared computation

The outer 80/20 hold-out, float32 matrix, numeric-only constant/tuple-duplicate filters, row sum/mean/sample std, SVD/PCA/optionalICA/Gaussian/SparseProjection cap10 (ICA1000/tol=.001, Gaussian eps=.1, Sparse dense_output=True), counts then sorted labels using outer-training+external-test reference, and all source column order are retained. The six native stack members retain every stated parameter, stack cv5/n_jobs=-1/passthrough=False, final RidgeCV(alphas=logspace(-1,4,30),cv5), standalone CatBoost800 and XGBoost400, and final blend .6*stack+.2*CatBoost+.2*XGBoost. There is no early stopping in this source.

The scored translation is rejected for the following specific differences/visibility defects; a matching score would not clear them.

### Rejected differences

**Linear preprocessing remains hidden inside stack members.** The original and plan keep RobustScaler inside the three linear member Pipelines (KernelRidge, Huber, BayesianRidge), all under one StackingRegressor node (plan310:320). This preserves native ensemble semantics, but does not expose the per-inner-fold learned scaling for node-level timing as requested.

Original:

`191:196:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/ensemble/ensemble0.py`

```python
191:         lgb.LGBMRegressor(
192:             n_estimators=300,
193:             learning_rate=0.02,
194:             max_depth=3,
195:             num_leaves=7,
196:             colsample_bytree=0.6,
```

Plan:

`240:243:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py`

```python
240:             lgb.LGBMRegressor(
241:                 n_estimators=300,
242:                 learning_rate=0.02,
243:                 max_depth=3,
```

Proposed correction: Expose the native stack's inner folds and per-member RobustScaler/model operations, OOF matrix, meta learner and full-outer-training inference members. Retain the source's cv5 default unshuffled split, raw feature order, every member/meta hyperparameter and the existing standalone blend. Do not fit one shared scaler ahead of the inner folds.

### Leak fixes, side by side

**Full-table numeric filters and projection fits.** The two numeric filters and independent decomposition nodes now fit outer-training rows. Tuple NaN semantics, source retained order, component-count formula and projection parameters are preserved.

Original:

`46:81:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/ensemble/ensemble0.py`

```python
46: # Eliminate zero-variance / constant columns
47: constant_cols = [c for c in num_cols if X[c].nunique() <= 1]
48: valid_num_cols = [c for c in num_cols if c not in constant_cols]
49: 
50: # Eliminate duplicated columns
51: dup_cols = []
52: seen_series = {}
53: for col in valid_num_cols:
54:     vals_tuple = tuple(X[col].values)
55:     if vals_tuple in seen_series:
56:         dup_cols.append(col)
57:     else:
58:         seen_series[vals_tuple] = col
59: 
60: cleaned_num_cols = [c for c in valid_num_cols if c not in dup_cols]
61: 
62: engineered_train = {}
63: engineered_test = {}
64: 
65: if len(cleaned_num_cols) > 0:
66:     X_num_clean = X[cleaned_num_cols].fillna(0)
67:     engineered_train["row_active_sum"] = X_num_clean.sum(axis=1).values
68:     engineered_train["row_active_mean"] = X_num_clean.mean(axis=1).values
69:     engineered_train["row_active_std"] = X_num_clean.std(axis=1).values
70: 
71:     if X_test is not None:
72:         X_test_num_clean = X_test[cleaned_num_cols].fillna(0)
73:         engineered_test["row_active_sum"] = X_test_num_clean.sum(axis=1).values
74:         engineered_test["row_active_mean"] = X_test_num_clean.mean(axis=1).values
75:         engineered_test["row_active_std"] = X_test_num_clean.std(axis=1).values
76: 
77:     n_decomp_comp = min(10, max(2, len(cleaned_num_cols) - 1)) if len(cleaned_num_cols) > 1 else 1
78: 
79:     # TruncatedSVD
80:     svd = TruncatedSVD(n_components=n_decomp_comp, random_state=42)
81:     svd_train = svd.fit_transform(X_num_clean)
```

Plan:

`166:199:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py`

```python
166:     numeric = X.select_dtypes(include=["number", "bool"])
167:     retained_num = numeric.skb.apply(DropConstantColumns(), no_wrap=True)
168:     retained_num = retained_num.skb.apply(DropDuplicateColumns(), no_wrap=True)
169:     clean_num = retained_num.fillna(0)
170: 
171:     row_stats = skrub.deferred(pd.DataFrame)(
172:         {
173:             "row_active_sum": clean_num.sum(axis=1),
174:             "row_active_mean": clean_num.mean(axis=1),
175:             "row_active_std": clean_num.std(axis=1),
176:         },
177:         index=clean_num.index,
178:     )
179:     row_stats = (clean_num.shape[1] > 0).skb.if_else(row_stats, clean_num)
180: 
181:     svd = clean_num.skb.apply(
182:         AdaptiveProjection(TruncatedSVD(random_state=42), "svd_"),
183:         no_wrap=True,
184:     )
185:     pca = clean_num.skb.apply(
186:         AdaptiveProjection(PCA(random_state=42), "pca_"),
187:         no_wrap=True,
188:     )
189:     ica = clean_num.skb.apply(
190:         AdaptiveProjection(
191:             FastICA(random_state=42, max_iter=1000, tol=1e-3),
192:             "ica_",
193:             skip_on_error=True,
194:         ),
195:         no_wrap=True,
196:     )
197:     grp = clean_num.skb.apply(
198:         AdaptiveProjection(GaussianRandomProjection(eps=0.1, random_state=42), "grp_"),
199:         no_wrap=True,
```

**Full-table count and label maps.** The source count/vocabulary reference includes all training+test; plan reference is built from marked cats plus the same external test columns. During fitting, marked cats are outer-training rows, so scored rows are removed without deleting test contributions.

Original:

`132:140:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/ensemble/ensemble0.py`

```python
132: # Category Frequency Encodings
133: for col in cat_features:
134:     if X_test is not None:
135:         combined_cat = pd.concat([X[col].astype(str), X_test[col].astype(str)], axis=0)
136:         freq_map = combined_cat.value_counts()
137:     else:
138:         freq_map = X[col].astype(str).value_counts()
139: 
140:     engineered_train[f"freq_{col}"] = X[col].astype(str).map(freq_map).fillna(0).values
```

Plan:

`207:222:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py`

```python
207: 
208:     cats = X.select_dtypes(exclude=["number", "bool"]).astype(str)
209:     reference = skrub.deferred(pd.concat)(
210:         [cats, test_reference[cats.columns].astype(str)], axis=0
211:     )
212:     frequencies = cats.skb.apply(
213:         CategoryCounts(),
214:         no_wrap=True,
215:         fit_transform_kwargs={"reference": reference},
216:     ).add_prefix("freq_")
217:     labels = cats.skb.apply(
218:         CategoryLabels(),
219:         no_wrap=True,
220:         fit_transform_kwargs={"reference": reference},
221:     )
222: 
```

Submission and test predictions are dropped, but test.csv is correctly retained as an encoding reference. Native internal ensemble logic itself is legitimate; the specific finding is hidden learned preprocessing inside member pipelines, not a changed model or a claim that every ensemble must become a new architecture.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651721830755908] [pass]
original score(s): [0.6611882901609301] [pass]
stratum score (best): [0.6651721830755908] [pass]
comparison: 0.6651721830755908 vs 0.6611882901609301  delta +0.00398389  (DIFFERENT)
```

Raw R² delta (skrub minus original): `+0.0039838929146607249`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

## Added categorical fills: pandas3 audit

The installed environment is pandas **3.0.2**. The following label-code counterexample uses the source's **direct-Series** fit path; it does not represent every test-list-union call. A tiny feature-only check used `pd.Series(["a", np.nan, "z", "nan"], dtype="str")` with no model fitting:

```text
source astype(str):                  ["a", NaN, "z", "nan"]
source direct-Series LabelEncoder:  [0, 3, 2, 1]
added fillna("nan") -> ordinal:      [0, 1, 2, 1]
source pair s + "_" + s:             ["a_a", NaN, "z_z", "nan_nan"]
filled pair:                        ["a_a", "nan_nan", "z_z", "nan_nan"]
```

For a direct-Series LabelEncoder fit, even without a literal `"nan"` category, input `["a", NaN, "z"]` gives source label codes `[0, 2, 1]`, versus filled codes `[0, 1, 2]`. Independently, source OHE categories are `["a", "z", NaN]` versus `["a", "nan", "z"]` after the fill. These direct-Series code numbers do not describe the source test-list-union branch, which already coerces missing to Unicode. The source's later numeric coercion/fill does not undo changed integer codes or latent OHE inputs. For native CatBoost, preserving an actual missing category can mean preserving the source's error behavior; filling it silently invents a preprocessing step. This audit makes no claim that null-free Mercedes scores move.

Ten additional per-file findings were added. Two former static passes, `2/ablation_0_sol2.py` and `2/train2_improve0_sol2.py`, become **REJECT**. The four remaining static-pass candidates are `2/init_code_1_sol2.py`, `2/init_code_2_sol2.py`, `2/init_code_3_sol2.py`, and `2/train0_0_sol2.py`, all still subject to the parent runtime verdict.

The ordinal prefix/sentinel in `init_code_1_sol2.py` is different: its strings are prefixed to reserve a collision-free sentinel, reproducing LabelEncoder's last code for missing values instead of adding a raw category imputation. `init_code_2_sol2.py` handles missing codes explicitly, but its source test-list-union coercion must be distinguished from direct-Series missing-last behavior as clarified above. Neither native CatBoost initial plan adds a categorical fill.

The initial transformer-helper audit described `init_code_2_sol2.py` mapping an observed missing code to a last category through its fitted `missing_codes_`, and `train3_improve1_sol2.py` mapping NaN ordinal output to the fitted nonmissing category count. Those mappings describe direct-Series LabelEncoder behavior; they do not establish parity for the source test-list-union branch, whose fitted Unicode dtype must also be checked. This qualification records the later source-call distinction without changing this historical review's verdicts. Prefix/sentinel code in `init_code_1_sol2.py` and `ablation_2_sol2.py` reserves a collision-free last category for numeric encoding and does not fill native raw categorical inputs. `ensemble0.py` retains missing values in category maps and uses the source value-count exclusion. Its label helper must likewise be assessed against the exact source test-list-union call and classes dtype; a fitted missing-last map alone does not establish that equivalence. Source numeric median/zero fills and post-map zero/global-prior fallbacks are retained at their original stages.

Two adapters also need care when correcting the added fills: `train2_improve0_sol2.py`'s `UnionLabelEncoder` has `encoded_missing_value=-2`, but the correct replacement is the exact source list-union fit and learned dtype/coercion when test values contribute, not a blanket observed-last-category code; `train2_improve4_sol2.py`'s frequency and target helper aggregations currently specify `dropna=False`, while source missing groups are dropped and receive a later zero/global-prior fallback. The upstream token fills currently mask these helper differences; simply deleting the fill call is insufficient for exact missing semantics.

## Proposed edits and review boundary

Create corrected mirrored files only under `skrubify_improve` for each rejected pipeline, after approval of the concrete corrections. Preserve all originals and raw converter outputs. Static-pass files need no new improved counterpart if their runtime checks pass. No pipeline has been edited in this pass.
