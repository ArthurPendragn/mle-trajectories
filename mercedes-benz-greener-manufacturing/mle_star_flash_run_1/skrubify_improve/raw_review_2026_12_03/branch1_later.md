# Mercedes-Benz branch 1 later families — static review

Assigned scope: 13 raw conversions with no improved counterparts, `1/train2*.py`, `1/train3*.py`, and `1/train4.py`. Every original and every conversion was read completely. No pipeline was edited. Serial plain-skrub/original/Stratum execution evidence is attached per pipeline.

## Shared verdict and boundary

All 13 are **REJECT for graph visibility**, irrespective of runtime or score parity: each applies `build_stacking_ensemble()` once and hides its constituent `ColumnTransformer`, `FeatureUnion` projections, scalers, and model fits within that one DataOps estimator node. An internal ensemble may be legitimate; its ordinary preprocessing does not gain an exemption merely because the same sklearn stack refits it during internal CV. The fix must expose the existing five inner OOF splits, branch-specific preprocessing and base models, row-aligned OOF assembly, meta model, and separately fitted full-outer-training inference branches. Moving a single shared preprocessing fit outside the stack would change the original training scopes and is not an acceptable shortcut. Preserve `StackingRegressor(cv=5)` regression split semantics: unshuffled five-fold KFold over the outer-training rows in their original order.

An AST comparison of constructor calls inside `build_stacking_ensemble()` confirmed every model and projection hyperparameter matches its original across all 13 files; CatBoost class-name differences were normalized only to recognize the clone-support subclass. No estimator thread limit was added. Every conversion uses `import skrub`, raw `y`, `ShuffleSplit(n_splits=1,test_size=0.2,random_state=42)` on `mark_as_X`, explicit `split_kwargs={}`, and `scoring="r2"`; this reproduces the source holdout row indices. No scripts in this assigned set read test.csv or produce submissions, so there is no dropped test-vocabulary contribution to explain. All source fits use fixed round counts: no early-stopping path was removed or added.

## Shared model configuration

The baseline has LGBMRegressor(n_estimators=300, learning_rate=.02, max_depth=3, num_leaves=7, colsample_bytree=.6, subsample=.8, reg_alpha=1., reg_lambda=1., random_state=42, verbose=-1), XGBRegressor with the corresponding 300/.02/depth3/.6/.8/alpha1/lambda1/seed42/verbosity0, CatBoostRegressor(iterations=500, learning_rate=.02, depth=3, l2_leaf_reg=5., random_seed=42, verbose=False), KernelRidge(alpha=.6,kernel="polynomial",degree=2,coef0=2.5), HuberRegressor(epsilon=1.35,alpha=10.,max_iter=1000), BayesianRidge(max_iter=1000, alpha_1=alpha_2=lambda_1=lambda_2=1e-6). RidgeCV uses alphas=np.logspace(-1,4,30), cv=5. The stack has cv=5,n_jobs=-1,passthrough=False. Deviations from this baseline below are source-authored and faithfully retained.

## 1/train2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py`

### Replica and same computation

Ordinal baseline; identity + PCA/TSVD/ICA/GRP/SRP (10 each), RobustScaler on linear members; six base models and RidgeCV meta learner. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`33:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2.py`
```python
33: # Identify categorical columns and apply Ordinal Encoding
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
```

`208:220:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py`
```python
208:     #    training rows instead of the full table, which leaked validation data.
209:     #    Restore the original column order before casting the features to float32.
210:     object_cols = X.select_dtypes(include=["object"])
211:     encoded = object_cols.astype(str).skb.apply(
212:         OrdinalObjectEncoder(), no_wrap=True, unsupervised=True
213:     )
214:     remaining = X.drop(columns=object_cols.columns)
215:     features = (
216:         remaining.skb.concat([encoded], axis=1)
217:         .reindex(columns=X.columns)
218:         .astype(np.float32)
219:     )
220:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`66:105:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2.py`
```python
66:     decomp_union = FeatureUnion(
67:         [
68:             ("identity", Pipeline([("passthrough", "passthrough")])),
69:             (
70:                 "pca",
71:                 PCA(n_components=10, random_state=42),
72:             ),
73:             (
74:                 "tsvd",
75:                 TruncatedSVD(n_components=10, random_state=42),
76:             ),
77:             (
78:                 "ica",
79:                 FastICA(n_components=10, random_state=42, max_iter=1000),
80:             ),
81:             (
82:                 "grp",
83:                 GaussianRandomProjection(n_components=10, random_state=42),
84:             ),
85:             (
86:                 "srp",
87:                 SparseRandomProjection(n_components=10, random_state=42),
88:             ),
89:         ]
90:     )
91: 
92:     linear_preprocessor = Pipeline(
93:         [
94:             ("encode", encoder_ct),
95:             ("decomp", decomp_union),
96:             ("scale", RobustScaler()),
97:         ]
98:     )
99: 
100:     tree_preprocessor = Pipeline(
101:         [
102:             ("decomp", decomp_union),
103:         ]
104:     )
105: 
```

`57:77:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py`
```python
57:     decomp_union = FeatureUnion(
58:         [
59:             ("identity", Pipeline([("passthrough", "passthrough")])),
60:             ("pca", PCA(n_components=10, random_state=42)),
61:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
62:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
63:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
64:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
65:         ]
66:     )
67: 
68:     # Keep these preprocessors inside the base estimators so the stack refits
69:     # them for each of its own out-of-fold prediction splits.
70:     linear_preprocessor = Pipeline(
71:         [
72:             ("encode", encoder_ct),
73:             ("decomp", decomp_union),
74:             ("scale", RobustScaler()),
75:         ]
76:     )
77:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`220:220:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py`
```python
220:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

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

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train2_improve0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py`

### Replica and same computation

Baseline plus binary-only row sum/mean/std, content-based binary selection, constant-column pruning and duplicate-column pruning before float32; same six-model stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted preprocessing leak fixes:** source learns ordinal vocabulary, binary eligibility, constant and duplicate column decisions before splitting; plan learns these only on outer-training rows and preserves their application order. Row statistics are still computed from raw noncategorical binary columns before pruning. These fixes can move the score.

`33:65:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve0.py`
```python
33: # Identify categorical columns and apply Ordinal Encoding
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
41: # Identify binary columns and calculate row-level statistical summaries
42: binary_cols = [col for col in X.columns if col not in cat_cols and set(X[col].dropna().unique()).issubset({0, 1})]
43: if binary_cols:
44:     X['bin_row_sum'] = X[binary_cols].sum(axis=1)
45:     X['bin_row_mean'] = X[binary_cols].mean(axis=1)
46:     X['bin_row_std'] = X[binary_cols].std(axis=1)
47: 
48: # Remove constant (zero-variance) columns
49: constant_cols = [col for col in X.columns if X[col].nunique() <= 1]
50: if constant_cols:
51:     X = X.drop(columns=constant_cols)
52: 
53: # Remove duplicate columns
54: dup_mask = X.T.duplicated()
55: if dup_mask.any():
56:     X = X.loc[:, ~dup_mask]
57: 
58: # Convert all features to float32
59: X = X.astype(np.float32)
60: 
61: # Train/validation split
62: X_train, X_val, y_train, y_val = train_test_split(
63:     X, y, test_size=0.2, random_state=42
64: )
65: 
```

`224:240:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py`
```python
224:     # outer training rows only; the original used the full table before splitting.
225:     cat = X.skb.select(s.filter(is_object_column))
226:     noncat = X.drop(columns=cat.columns)
227:     cat_encoded = cat.astype(str).skb.apply(OptionalOrdinalEncoder(), no_wrap=True)
228:     encoded = noncat.skb.concat([cat_encoded], axis=1).reindex(columns=X.columns)
229: 
230:     binary = noncat.skb.select(s.filter(is_binary_column))
231:     with_binary_stats = encoded.assign(
232:         bin_row_sum=binary.sum(axis=1),
233:         bin_row_mean=binary.mean(axis=1),
234:         bin_row_std=binary.std(axis=1),
235:     )
236:     features = (binary.shape[1] > 0).skb.if_else(with_binary_stats, encoded)
237:     features = features.skb.drop(s.filter(lambda column: column.nunique() <= 1))
238:     features = features.skb.apply(DropDuplicateColumns(), no_wrap=True)
239:     features = features.astype(np.float32)
240:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`83:122:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve0.py`
```python
83:     decomp_union = FeatureUnion(
84:         [
85:             ("identity", Pipeline([("passthrough", "passthrough")])),
86:             (
87:                 "pca",
88:                 PCA(n_components=10, random_state=42),
89:             ),
90:             (
91:                 "tsvd",
92:                 TruncatedSVD(n_components=10, random_state=42),
93:             ),
94:             (
95:                 "ica",
96:                 FastICA(n_components=10, random_state=42, max_iter=1000),
97:             ),
98:             (
99:                 "grp",
100:                 GaussianRandomProjection(n_components=10, random_state=42),
101:             ),
102:             (
103:                 "srp",
104:                 SparseRandomProjection(n_components=10, random_state=42),
105:             ),
106:         ]
107:     )
108: 
109:     linear_preprocessor = Pipeline(
110:         [
111:             ("encode", encoder_ct),
112:             ("decomp", decomp_union),
113:             ("scale", RobustScaler()),
114:         ]
115:     )
116: 
117:     tree_preprocessor = Pipeline(
118:         [
119:             ("decomp", decomp_union),
120:         ]
121:     )
122: 
```

`75:93:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py`
```python
75:     decomp_union = FeatureUnion(
76:         [
77:             ("identity", Pipeline([("passthrough", "passthrough")])),
78:             ("pca", PCA(n_components=10, random_state=42)),
79:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
80:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
81:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
82:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
83:         ]
84:     )
85:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
86:     linear_preprocessor = Pipeline(
87:         [
88:             ("encode", encoder_ct),
89:             ("decomp", decomp_union),
90:             ("scale", RobustScaler()),
91:         ]
92:     )
93: 
```

`240:240:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py`
```python
240:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6687127568518123] [pass]
original score(s): [0.6630399567690075] [pass]
stratum score (best): [0.6687127568518123] [pass]
comparison: 0.6687127568518123 vs 0.6630399567690075  delta +0.0056728  (DIFFERENT)
```

Raw R² delta (skrub minus original): `+0.0056728000828047964`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train2_improve1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py`

### Replica and same computation

Split-first ordinal plus frequency encoding; all noncategorical row nonzero/sparsity/sum/std; separately fitted 10-capped PCA/TSVD/ICA/GRP; baseline six-model stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

The source already performs the listed feature engineering after its outer split. The conversion retains that outer-training scope, feature names/order/dtypes, and output-only omission of procedural fit/print boilerplate. No outer-held-out target or statistic is consumed by fitting in the reviewed path.

Source feature block: `47:102:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve1.py`. Recorded feature block: `219:262:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py`.

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`121:160:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve1.py`
```python
121:     decomp_union = FeatureUnion(
122:         [
123:             ("identity", Pipeline([("passthrough", "passthrough")])),
124:             (
125:                 "pca",
126:                 PCA(n_components=10, random_state=42),
127:             ),
128:             (
129:                 "tsvd",
130:                 TruncatedSVD(n_components=10, random_state=42),
131:             ),
132:             (
133:                 "ica",
134:                 FastICA(n_components=10, random_state=42, max_iter=1000),
135:             ),
136:             (
137:                 "grp",
138:                 GaussianRandomProjection(n_components=10, random_state=42),
139:             ),
140:             (
141:                 "srp",
142:                 SparseRandomProjection(n_components=10, random_state=42),
143:             ),
144:         ]
145:     )
146: 
147:     linear_preprocessor = Pipeline(
148:         [
149:             ("encode", encoder_ct),
150:             ("decomp", decomp_union),
151:             ("scale", RobustScaler()),
152:         ]
153:     )
154: 
155:     tree_preprocessor = Pipeline(
156:         [
157:             ("decomp", decomp_union),
158:         ]
159:     )
160: 
```

`80:93:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py`
```python
80:     decomp_union = FeatureUnion(
81:         [
82:             ("identity", Pipeline([("passthrough", "passthrough")])),
83:             ("pca", PCA(n_components=10, random_state=42)),
84:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
85:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
86:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
87:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
88:         ]
89:     )
90:     linear_preprocessor = Pipeline(
91:         [("encode", encoder_ct), ("decomp", decomp_union), ("scale", RobustScaler())]
92:     )
93:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`262:262:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py`
```python
262:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651466717372004] [pass]
original score(s): [0.6651466717372004] [pass]
stratum score (best): [0.6651466717372004] [pass]
comparison: 0.6651466717372004 vs 0.6651466717372004  delta +0  (identical)
```

Raw R² delta (skrub minus original): `+0`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train2_improve2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py`

### Replica and same computation

Split-first positive-std then duplicate pruning; three row statistics; 5-capped PCA/SVD; discovered categorical pairs; original-category ordinals and five-fold smoothed OOF target encodings; ICA tol=0.01 in six-model stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

The source already performs the listed feature engineering after its outer split. The conversion retains that outer-training scope, feature names/order/dtypes, and output-only omission of procedural fit/print boilerplate. No outer-held-out target or statistic is consumed by fitting in the reviewed path.

Source feature block: `44:143:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve2.py`. Recorded feature block: `331:366:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py`.

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`162:201:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve2.py`
```python
162:     decomp_union = FeatureUnion(
163:         [
164:             ("identity", FunctionTransformer()),
165:             (
166:                 "pca",
167:                 PCA(n_components=10, random_state=42),
168:             ),
169:             (
170:                 "tsvd",
171:                 TruncatedSVD(n_components=10, random_state=42),
172:             ),
173:             (
174:                 "ica",
175:                 FastICA(n_components=10, random_state=42, max_iter=1000, tol=0.01),
176:             ),
177:             (
178:                 "grp",
179:                 GaussianRandomProjection(n_components=10, random_state=42),
180:             ),
181:             (
182:                 "srp",
183:                 SparseRandomProjection(n_components=10, random_state=42),
184:             ),
185:         ]
186:     )
187: 
188:     linear_preprocessor = Pipeline(
189:         [
190:             ("encode", encoder_ct),
191:             ("decomp", decomp_union),
192:             ("scale", RobustScaler()),
193:         ]
194:     )
195: 
196:     tree_preprocessor = Pipeline(
197:         [
198:             ("decomp", decomp_union),
199:         ]
200:     )
201: 
```

`185:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py`
```python
185:     decomp_union = FeatureUnion(
186:         [
187:             ("identity", FunctionTransformer()),
188:             ("pca", PCA(n_components=10, random_state=42)),
189:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
190:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000, tol=0.01)),
191:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
192:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
193:         ]
194:     )
195: 
196:     # Keep these preprocessors inside the base estimators so stacking's
197:     # internal CV refits them on each of its own training splits.
198:     linear_preprocessor = Pipeline(
199:         [
200:             ("encode", encoder_ct),
201:             ("decomp", decomp_union),
202:             ("scale", RobustScaler()),
203:         ]
204:     )
205:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`366:366:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py`
```python
366:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

**OOF target encoding caution:** its smoothing prior is the entire outer-training mean even for encoding-inner held rows, exactly as the source. It does not expose the scored outer holdout. The internal training-feature construction is retained rather than silently replacing it with sklearn TargetEncoder or changing its prior. Pairwise categorical construction loops over data-discovered columns and qualifies for the contract’s named-column exception.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6565057557438643] [pass]
original score(s): [0.6565057557438643] [pass]
stratum score (best): [0.6565057557438643] [pass]
comparison: 0.6565057557438643 vs 0.6565057557438643  delta +0  (identical)
```

Raw R² delta (skrub minus original): `+0`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train2_improve3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py`

### Replica and same computation

Split-first binary row sum/mean/std(fillna 0)/positive count before variance+duplicate pruning; ordinal and frequency encoding; baseline six-model stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

The source already performs the listed feature engineering after its outer split. The conversion retains that outer-training scope, feature names/order/dtypes, and output-only omission of procedural fit/print boilerplate. No outer-held-out target or statistic is consumed by fitting in the reviewed path.

Source feature block: `40:84:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve3.py`. Recorded feature block: `242:275:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py`.

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`103:142:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve3.py`
```python
103:     decomp_union = FeatureUnion(
104:         [
105:             ("identity", Pipeline([("passthrough", "passthrough")])),
106:             (
107:                 "pca",
108:                 PCA(n_components=10, random_state=42),
109:             ),
110:             (
111:                 "tsvd",
112:                 TruncatedSVD(n_components=10, random_state=42),
113:             ),
114:             (
115:                 "ica",
116:                 FastICA(n_components=10, random_state=42, max_iter=1000),
117:             ),
118:             (
119:                 "grp",
120:                 GaussianRandomProjection(n_components=10, random_state=42),
121:             ),
122:             (
123:                 "srp",
124:                 SparseRandomProjection(n_components=10, random_state=42),
125:             ),
126:         ]
127:     )
128: 
129:     linear_preprocessor = Pipeline(
130:         [
131:             ("encode", encoder_ct),
132:             ("decomp", decomp_union),
133:             ("scale", RobustScaler()),
134:         ]
135:     )
136: 
137:     tree_preprocessor = Pipeline(
138:         [
139:             ("decomp", decomp_union),
140:         ]
141:     )
142: 
```

`95:115:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py`
```python
95:     decomp_union = FeatureUnion(
96:         [
97:             ("identity", Pipeline([("passthrough", "passthrough")])),
98:             ("pca", PCA(n_components=10, random_state=42)),
99:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
100:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
101:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
102:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
103:         ]
104:     )
105: 
106:     # Keep these steps inside each base pipeline so stacking refits them
107:     # within its own five-fold out-of-fold prediction procedure.
108:     linear_preprocessor = Pipeline(
109:         [
110:             ("encode", encoder_ct),
111:             ("decomp", decomp_union),
112:             ("scale", RobustScaler()),
113:         ]
114:     )
115:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`275:275:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py`
```python
275:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

**Additional rejection — fused learned pruning:** `BinaryColumnPruner.fit` computes variance-based selection and duplicate-column detection in one estimator. These are two independently timed learned steps. Source keeps the same logical order, so this is a graph defect, not evidence of a score difference.

`54:64:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve3.py`
```python
54:     # 1. Zero-variance pruning
55:     train_var = X_train[binary_cols].var()
56:     non_zero_var_cols = train_var[train_var > 0].index.tolist()
57:     
58:     # 2. Redundant collinear / duplicate column pruning
59:     unique_bin_df = X_train[non_zero_var_cols].T.drop_duplicates().T
60:     kept_bin_cols = unique_bin_df.columns.tolist()
61:     
62:     # Drop pruned columns from both sets
63:     cols_to_drop = list(set(binary_cols) - set(kept_bin_cols))
64:     X_train.drop(columns=cols_to_drop, inplace=True)
```

`22:32:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py`
```python
22: class BinaryColumnPruner(TransformerMixin, BaseEstimator):
23:     """Keep the first copy of each nonconstant training column."""
24: 
25:     def fit(self, X, y=None):
26:         variances = X.var()
27:         nonconstant = variances[variances > 0].index
28:         self.kept_columns_ = X[nonconstant].T.drop_duplicates().T.columns
29:         return self
30: 
31:     def transform(self, X):
32:         return X[self.kept_columns_]
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.663482920982986] [pass]
original score(s): [0.663482920982986] [pass]
stratum score (best): [0.663482920982986] [pass]
comparison: 0.663482920982986 vs 0.663482920982986  delta +0  (identical)
```

Raw R² delta (skrub minus original): `+0`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Split variance selection and duplicate selection into separate fitted nodes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train2_improve4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py`

### Replica and same computation

Split-first first-six categorical pairs, five-fold smoothed OOF target encoding then ordinal replacement; row binary statistics and width-dependent PCA/SVD/ICA interleaved by component; baseline six-model stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

The source already performs the listed feature engineering after its outer split. The conversion retains that outer-training scope, feature names/order/dtypes, and output-only omission of procedural fit/print boilerplate. No outer-held-out target or statistic is consumed by fitting in the reviewed path.

Source feature block: `47:150:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve4.py`. Recorded feature block: `310:363:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py`.

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`169:208:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve4.py`
```python
169:     decomp_union = FeatureUnion(
170:         [
171:             ("identity", Pipeline([("passthrough", "passthrough")])),
172:             (
173:                 "pca",
174:                 PCA(n_components=10, random_state=42),
175:             ),
176:             (
177:                 "tsvd",
178:                 TruncatedSVD(n_components=10, random_state=42),
179:             ),
180:             (
181:                 "ica",
182:                 FastICA(n_components=10, random_state=42, max_iter=1000),
183:             ),
184:             (
185:                 "grp",
186:                 GaussianRandomProjection(n_components=10, random_state=42),
187:             ),
188:             (
189:                 "srp",
190:                 SparseRandomProjection(n_components=10, random_state=42),
191:             ),
192:         ]
193:     )
194: 
195:     linear_preprocessor = Pipeline(
196:         [
197:             ("encode", encoder_ct),
198:             ("decomp", decomp_union),
199:             ("scale", RobustScaler()),
200:         ]
201:     )
202: 
203:     tree_preprocessor = Pipeline(
204:         [
205:             ("decomp", decomp_union),
206:         ]
207:     )
208: 
```

`167:181:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py`
```python
167:     decomp_union = FeatureUnion(
168:         [
169:             ("identity", Pipeline([("passthrough", "passthrough")])),
170:             ("pca", PCA(n_components=10, random_state=42)),
171:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
172:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
173:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
174:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
175:         ]
176:     )
177: 
178:     linear_prep = Pipeline(
179:         [("encode", encoder), ("decomp", decomp_union), ("scale", RobustScaler())]
180:     )
181:     tree_prep = Pipeline([("decomp", decomp_union)])
```

`363:363:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py`
```python
363:     pred = features.skb.apply(model, y=y)
```

**OOF target encoding caution:** its smoothing prior is the entire outer-training mean even for encoding-inner held rows, exactly as the source. It does not expose the scored outer holdout. The internal training-feature construction is retained rather than silently replacing it with sklearn TargetEncoder or changing its prior. Pairwise categorical construction loops over data-discovered columns and qualifies for the contract’s named-column exception.

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.656803182135292] [pass]
original score(s): [0.656803182135292] [pass]
stratum score (best): [0.656803182135292] [pass]
comparison: 0.656803182135292 vs 0.656803182135292  delta +0  (identical)
```

Raw R² delta (skrub minus original): `+0`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py`

### Replica and same computation

Ordinal baseline, identical scored computation to source train2: five 10-component projections plus RobustScaler; six-model RidgeCV stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`33:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3.py`
```python
33: # Identify categorical columns and apply Ordinal Encoding
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
```

`207:219:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py`
```python
207:     # 3. Fit the ordinal vocabulary on training rows only, fixing the original
208:     #    pre-split leak. Restore the original column order before casting.
209:     categorical = X.select_dtypes(include=["object"])
210:     encoded = categorical.astype(str).skb.apply(
211:         OptionalOrdinalEncoder(), no_wrap=True
212:     )
213:     features = (
214:         X.drop(columns=categorical.columns)
215:         .join(encoded)
216:         .reindex(columns=X.columns)
217:         .astype(np.float32)
218:     )
219:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`66:105:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3.py`
```python
66:     decomp_union = FeatureUnion(
67:         [
68:             ("identity", Pipeline([("passthrough", "passthrough")])),
69:             (
70:                 "pca",
71:                 PCA(n_components=10, random_state=42),
72:             ),
73:             (
74:                 "tsvd",
75:                 TruncatedSVD(n_components=10, random_state=42),
76:             ),
77:             (
78:                 "ica",
79:                 FastICA(n_components=10, random_state=42, max_iter=1000),
80:             ),
81:             (
82:                 "grp",
83:                 GaussianRandomProjection(n_components=10, random_state=42),
84:             ),
85:             (
86:                 "srp",
87:                 SparseRandomProjection(n_components=10, random_state=42),
88:             ),
89:         ]
90:     )
91: 
92:     linear_preprocessor = Pipeline(
93:         [
94:             ("encode", encoder_ct),
95:             ("decomp", decomp_union),
96:             ("scale", RobustScaler()),
97:         ]
98:     )
99: 
100:     tree_preprocessor = Pipeline(
101:         [
102:             ("decomp", decomp_union),
103:         ]
104:     )
105: 
```

`57:77:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py`
```python
57:     decomp_union = FeatureUnion(
58:         [
59:             ("identity", Pipeline([("passthrough", "passthrough")])),
60:             ("pca", PCA(n_components=10, random_state=42)),
61:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
62:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
63:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
64:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
65:         ]
66:     )
67: 
68:     # Keep these preprocessors inside the base pipelines so the stack refits
69:     # them on each of its internal training folds when making OOF predictions.
70:     linear_preprocessor = Pipeline(
71:         [
72:             ("encode", encoder_ct),
73:             ("decomp", decomp_union),
74:             ("scale", RobustScaler()),
75:         ]
76:     )
77:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`219:219:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py`
```python
219:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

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

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3_improve0.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve0.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py`

### Replica and same computation

PCA/TSVD/ICA only, 12 components each, RobustScaler and the same six-model RidgeCV stack. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`33:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve0.py`
```python
33: # Identify categorical columns and apply Ordinal Encoding
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
```

`184:207:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py`
```python
184:     # 3. Cast only the original object columns to strings. Cast their containers
185:     # back to object so the encoder's selector also works when pandas infers a
186:     # dedicated string dtype. An empty selection leaves the frame unchanged.
187:     object_columns = X.select_dtypes(include=["object"]).columns
188:     string_dtypes = object_columns.skb.apply_func(dict.fromkeys, str)
189:     object_dtypes = object_columns.skb.apply_func(dict.fromkeys, object)
190:     X_strings = X.astype(string_dtypes).astype(object_dtypes)
191: 
192:     # Fit the ordinal vocabulary only on training rows, fixing the original
193:     # pre-split fit. Restore the original column order before converting to float32.
194:     ordinal = ColumnTransformer(
195:         [
196:             (
197:                 "ordinal",
198:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
199:                 make_column_selector(dtype_include=["object"]),
200:             )
201:         ],
202:         remainder="passthrough",
203:         verbose_feature_names_out=False,
204:     ).set_output(transform="pandas")
205:     encoded = X_strings.skb.apply(ordinal, no_wrap=True)
206:     features = encoded[X.columns].astype(np.float32)
207:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`66:97:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve0.py`
```python
66:     decomp_union = FeatureUnion(
67:         [
68:             ("identity", Pipeline([("passthrough", "passthrough")])),
69:             (
70:                 "pca",
71:                 PCA(n_components=12, random_state=42),
72:             ),
73:             (
74:                 "tsvd",
75:                 TruncatedSVD(n_components=12, random_state=42),
76:             ),
77:             (
78:                 "ica",
79:                 FastICA(n_components=12, random_state=42, max_iter=1000),
80:             ),
81:         ]
82:     )
83: 
84:     linear_preprocessor = Pipeline(
85:         [
86:             ("encode", encoder_ct),
87:             ("decomp", decomp_union),
88:             ("scale", RobustScaler()),
89:         ]
90:     )
91: 
92:     tree_preprocessor = Pipeline(
93:         [
94:             ("decomp", decomp_union),
95:         ]
96:     )
97: 
```

`36:54:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py`
```python
36:     decomp_union = FeatureUnion(
37:         [
38:             ("identity", Pipeline([("passthrough", "passthrough")])),
39:             ("pca", PCA(n_components=12, random_state=42)),
40:             ("tsvd", TruncatedSVD(n_components=12, random_state=42)),
41:             ("ica", FastICA(n_components=12, random_state=42, max_iter=1000)),
42:         ]
43:     )
44: 
45:     # Keep these preprocessors inside the base pipelines so stacking refits
46:     # them on its own training partitions when generating out-of-fold predictions.
47:     linear_preprocessor = Pipeline(
48:         [
49:             ("encode", encoder_ct),
50:             ("decomp", decomp_union),
51:             ("scale", RobustScaler()),
52:         ]
53:     )
54:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`207:207:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py`
```python
207:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.665781603705693] [pass]
original score(s): [0.6670426421889671] [pass]
stratum score (best): [0.665781603705693] [pass]
comparison: 0.665781603705693 vs 0.6670426421889671  delta -0.00126104  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0012610384832741905`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3_improve1.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve1.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py`

### Replica and same computation

10-component FactorAnalysis replaces TSVD; PCA/ICA/GRP/SRP kept; encoding also in tree preprocessing; seventh ElasticNet base member; positive ElasticNetCV(l1_ratio=[0.1,0.5,0.9],cv=5) meta learner. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`34:41:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve1.py`
```python
34: # Identify categorical columns and apply Ordinal Encoding
35: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
36: if cat_cols:
37:     encoder = OrdinalEncoder(
38:         handle_unknown='use_encoded_value', unknown_value=-1
39:     )
40:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
41: 
```

`194:216:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py`
```python
194:     # 3. Stringify only the original object columns. Keep their object dtype
195:     #    for selection even on pandas versions where astype(str) returns a
196:     #    string dtype. An empty selection skips the encoder.
197:     objects = X.select_dtypes(include=["object"]).astype(str).astype(object)
198:     other = X.select_dtypes(exclude=["object"])
199:     typed = objects.skb.concat([other], axis=1)
200: 
201:     # Learn ordinal codes on the outer training rows, not on the full table.
202:     # Restore input column order before the float32 cast and the original stack.
203:     ordinal_preprocessor = ColumnTransformer(
204:         [
205:             (
206:                 "ordinal",
207:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
208:                 make_column_selector(dtype_include=["object"]),
209:             )
210:         ],
211:         remainder="passthrough",
212:         verbose_feature_names_out=False,
213:     ).set_output(transform="pandas")
214:     encoded = typed.skb.apply(ordinal_preprocessor, no_wrap=True)
215:     features = encoded.reindex(columns=X.columns).astype(np.float32)
216:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`67:106:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve1.py`
```python
67:     decomp_union = FeatureUnion(
68:         [
69:             ("identity", Pipeline([("passthrough", "passthrough")])),
70:             (
71:                 "pca",
72:                 PCA(n_components=10, random_state=42),
73:             ),
74:             (
75:                 "fa",
76:                 FactorAnalysis(n_components=10, random_state=42),
77:             ),
78:             (
79:                 "ica",
80:                 FastICA(n_components=10, random_state=42, max_iter=1000),
81:             ),
82:             (
83:                 "grp",
84:                 GaussianRandomProjection(n_components=10, random_state=42),
85:             ),
86:             (
87:                 "srp",
88:                 SparseRandomProjection(n_components=10, random_state=42),
89:             ),
90:         ]
91:     )
92: 
93:     linear_preprocessor = Pipeline(
94:         [
95:             ("encode", encoder_ct),
96:             ("decomp", decomp_union),
97:             ("scale", RobustScaler()),
98:         ]
99:     )
100: 
101:     tree_preprocessor = Pipeline(
102:         [
103:             ("encode", encoder_ct),
104:             ("decomp", decomp_union),
105:         ]
106:     )
```

`38:52:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py`
```python
38:     decomp_union = FeatureUnion(
39:         [
40:             ("identity", Pipeline([("passthrough", "passthrough")])),
41:             ("pca", PCA(n_components=10, random_state=42)),
42:             ("fa", FactorAnalysis(n_components=10, random_state=42)),
43:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
44:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
45:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
46:         ]
47:     )
48: 
49:     linear_preprocessor = Pipeline(
50:         [("encode", encoder_ct), ("decomp", decomp_union), ("scale", RobustScaler())]
51:     )
52:     tree_preprocessor = Pipeline([("encode", encoder_ct), ("decomp", decomp_union)])
```

`216:216:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py`
```python
216:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6645652239811966] [pass]
original score(s): [0.6641621452996997] [pass]
stratum score (best): [0.6645652239811966] [pass]
comparison: 0.6645652239811966 vs 0.6641621452996997  delta +0.000403079  (close)
```

Raw R² delta (skrub minus original): `+0.00040307868149680459`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3_improve2.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve2.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py`

### Replica and same computation

Encoding then VarianceThreshold(0) before identity+10-component PCA/TSVD/ICA/GRP; StandardScaler for linear members; 400-round LGB/XGB, 600-round CatBoost; KRR/Ridge/LassoCV; positive LassoCV meta learner. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`40:47:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve2.py`
```python
40: # Identify categorical columns and apply Ordinal Encoding
41: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
42: if cat_cols:
43:     encoder = OrdinalEncoder(
44:         handle_unknown='use_encoded_value', unknown_value=-1
45:     )
46:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
47: 
```

`198:220:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py`
```python
198:     # 3. Stringify only the original object columns. Cast them back to object
199:     #    storage so the dtype selector still identifies them on pandas versions
200:     #    where astype(str) produces a dedicated string dtype.
201:     categorical = X.select_dtypes(include=["object"]).astype(str).astype(object)
202:     other = X.select_dtypes(exclude=["object"])
203:     prepared = other.skb.concat([categorical], axis=1)
204: 
205:     # An empty object selection skips the encoder. Otherwise it learns its
206:     # vocabulary on the training rows only, fixing the original hold-out leak.
207:     ordinal = ColumnTransformer(
208:         [
209:             (
210:                 "ordinal",
211:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
212:                 make_column_selector(dtype_include=["object"]),
213:             )
214:         ],
215:         remainder="passthrough",
216:         verbose_feature_names_out=False,
217:     ).set_output(transform="pandas")
218:     encoded = prepared.skb.apply(ordinal, no_wrap=True)
219:     features = encoded[X.columns].astype(np.float32)
220:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`73:111:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve2.py`
```python
73:     decomp_union = FeatureUnion(
74:         [
75:             ("identity", Pipeline([("passthrough", "passthrough")])),
76:             (
77:                 "pca",
78:                 PCA(n_components=10, random_state=42),
79:             ),
80:             (
81:                 "tsvd",
82:                 TruncatedSVD(n_components=10, random_state=42),
83:             ),
84:             (
85:                 "ica",
86:                 FastICA(n_components=10, random_state=42, max_iter=1000),
87:             ),
88:             (
89:                 "grp",
90:                 GaussianRandomProjection(n_components=10, random_state=42),
91:             ),
92:         ]
93:     )
94: 
95:     tree_preprocessor = Pipeline(
96:         [
97:             ("encode", encoder_ct),
98:             ("var_thresh", VarianceThreshold(threshold=0.0)),
99:             ("decomp", decomp_union),
100:         ]
101:     )
102: 
103:     linear_preprocessor = Pipeline(
104:         [
105:             ("encode", encoder_ct),
106:             ("var_thresh", VarianceThreshold(threshold=0.0)),
107:             ("decomp", decomp_union),
108:             ("scale", StandardScaler()),
109:         ]
110:     )
111: 
```

`41:65:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py`
```python
41:     decomp_union = FeatureUnion(
42:         [
43:             ("identity", Pipeline([("passthrough", "passthrough")])),
44:             ("pca", PCA(n_components=10, random_state=42)),
45:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
46:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
47:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
48:         ]
49:     )
50: 
51:     tree_preprocessor = Pipeline(
52:         [
53:             ("encode", encoder_ct),
54:             ("var_thresh", VarianceThreshold(threshold=0.0)),
55:             ("decomp", decomp_union),
56:         ]
57:     )
58:     linear_preprocessor = Pipeline(
59:         [
60:             ("encode", encoder_ct),
61:             ("var_thresh", VarianceThreshold(threshold=0.0)),
62:             ("decomp", decomp_union),
63:             ("scale", StandardScaler()),
64:         ]
65:     )
```

`220:220:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py`
```python
220:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6654605664126829] [pass]
original score(s): [0.6661691633451077] [pass]
stratum score (best): [0.6654605664126829] [pass]
comparison: 0.6654605664126829 vs 0.6661691633451077  delta -0.000708597  (close)
```

Raw R² delta (skrub minus original): `-0.0007085969324247543`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3_improve3.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve3.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py`

### Replica and same computation

VarianceThreshold(0) is only the identity branch, not before decomposition; 10-component PCA/TSVD/ICA(tol=.01)/GRP/SRP; RobustScaler; ExtraTrees and ElasticNetCV members; RidgeCV meta learner. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`34:41:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve3.py`
```python
34: # Identify categorical columns and apply Ordinal Encoding
35: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
36: if cat_cols:
37:     encoder = OrdinalEncoder(
38:         handle_unknown='use_encoded_value', unknown_value=-1
39:     )
40:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
41: 
```

`211:235:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py`
```python
211:     # 3. Stringify only the original object columns. Restore their object dtype
212:     # so the encoder can select them even when astype(str) yields a string dtype.
213:     object_cols = X.select_dtypes(include=["object"]).columns
214:     string_dtypes = object_cols.skb.apply_func(dict.fromkeys, str)
215:     object_dtypes = object_cols.skb.apply_func(dict.fromkeys, object)
216:     X_strings = X.astype(string_dtypes).astype(object_dtypes)
217: 
218:     # Fit ordinal encoding only on the outer training rows, fixing the original
219:     # pre-split leakage. ColumnTransformer skips the encoder if no columns match.
220:     ordinal = ColumnTransformer(
221:         transformers=[
222:             (
223:                 "ordinal",
224:                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
225:                 make_column_selector(dtype_include=["object"]),
226:             ),
227:         ],
228:         remainder="passthrough",
229:         verbose_feature_names_out=False,
230:     ).set_output(transform="pandas")
231: 
232:     encoded = X_strings.skb.apply(ordinal, no_wrap=True)
233:     # The original replaced columns in place, rather than moving them to the front.
234:     features = encoded[X.columns].astype(np.float32)
235:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`67:108:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve3.py`
```python
67:     decomp_union = FeatureUnion(
68:         [
69:             ("identity", VarianceThreshold(threshold=0.0)),
70:             (
71:                 "pca",
72:                 PCA(n_components=10, random_state=42),
73:             ),
74:             (
75:                 "tsvd",
76:                 TruncatedSVD(n_components=10, random_state=42),
77:             ),
78:             (
79:                 "ica",
80:                 FastICA(n_components=10, random_state=42, max_iter=1000, tol=0.01),
81:             ),
82:             (
83:                 "grp",
84:                 GaussianRandomProjection(n_components=10, random_state=42),
85:             ),
86:             (
87:                 "srp",
88:                 SparseRandomProjection(n_components=10, random_state=42),
89:             ),
90:         ]
91:     )
92: 
93:     tree_preprocessor = Pipeline(
94:         [
95:             ("encode", encoder_ct),
96:             ("decomp", decomp_union),
97:         ]
98:     )
99: 
100:     linear_preprocessor = Pipeline(
101:         [
102:             ("encode", encoder_ct),
103:             ("decomp", decomp_union),
104:             ("scale", RobustScaler()),
105:         ]
106:     )
107: 
108:     estimators = [
```

`40:57:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py`
```python
40:     decomp_union = FeatureUnion(
41:         [
42:             ("identity", VarianceThreshold(threshold=0.0)),
43:             ("pca", PCA(n_components=10, random_state=42)),
44:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
45:             (
46:                 "ica",
47:                 FastICA(n_components=10, random_state=42, max_iter=1000, tol=0.01),
48:             ),
49:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
50:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
51:         ]
52:     )
53: 
54:     tree_preprocessor = Pipeline([("encode", encoder_ct), ("decomp", decomp_union)])
55:     linear_preprocessor = Pipeline(
56:         [("encode", encoder_ct), ("decomp", decomp_union), ("scale", RobustScaler())]
57:     )
```

`235:235:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py`
```python
235:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6651448289702296] [pass]
original score(s): [0.6670510177340125] [pass]
stratum score (best): [0.6651448289702296] [pass]
comparison: 0.6651448289702296 vs 0.6670510177340125  delta -0.00190619  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0019061887637829011`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train3_improve4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py`

### Replica and same computation

StandardScaler, six base members LGB/XGB/CatBoost/LassoCV/RidgeCV/BayesianRidge, and RidgeCV meta grid logspace(0,5,50); five 10-component projections. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`38:45:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve4.py`
```python
38: # Identify categorical columns and apply Ordinal Encoding
39: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
40: if cat_cols:
41:     encoder = OrdinalEncoder(
42:         handle_unknown='use_encoded_value', unknown_value=-1
43:     )
44:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
45: 
```

`209:223:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py`
```python
209:     # 3. Encode object columns only, restore the original feature order, and
210:     # cast to float32. Fit the ordinal mapping on training rows only; the
211:     # original leaked validation categories by fitting before the split.
212:     object_columns = X.select_dtypes(include=["object"]).columns
213:     object_text = X[object_columns].astype(str)
214:     encoded = object_text.skb.apply(
215:         OptionalOrdinalEncoder(), no_wrap=True, unsupervised=True
216:     )
217:     other_features = X.drop(columns=object_columns)
218:     features = (
219:         skrub.deferred(pd.concat)([other_features, encoded], axis=1)
220:         .reindex(columns=X.columns)
221:         .astype(np.float32)
222:     )
223:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`71:112:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve4.py`
```python
71:     decomp_union = FeatureUnion(
72:         [
73:             ("identity", Pipeline([("passthrough", "passthrough")])),
74:             (
75:                 "pca",
76:                 PCA(n_components=10, random_state=42),
77:             ),
78:             (
79:                 "tsvd",
80:                 TruncatedSVD(n_components=10, random_state=42),
81:             ),
82:             (
83:                 "ica",
84:                 FastICA(n_components=10, random_state=42, max_iter=1000),
85:             ),
86:             (
87:                 "grp",
88:                 GaussianRandomProjection(n_components=10, random_state=42),
89:             ),
90:             (
91:                 "srp",
92:                 SparseRandomProjection(n_components=10, random_state=42),
93:             ),
94:         ]
95:     )
96: 
97:     tree_preprocessor = Pipeline(
98:         [
99:             ("encode", encoder_ct),
100:             ("decomp", decomp_union),
101:         ]
102:     )
103: 
104:     linear_preprocessor = Pipeline(
105:         [
106:             ("encode", encoder_ct),
107:             ("decomp", decomp_union),
108:             ("scale", StandardScaler()),
109:         ]
110:     )
111: 
112:     estimators = [
```

`65:81:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py`
```python
65:     decomp_union = FeatureUnion(
66:         [
67:             ("identity", Pipeline([("passthrough", "passthrough")])),
68:             ("pca", PCA(n_components=10, random_state=42)),
69:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
70:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
71:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
72:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
73:         ]
74:     )
75: 
76:     tree_preprocessor = Pipeline(
77:         [("encode", encoder_ct), ("decomp", decomp_union)]
78:     )
79:     linear_preprocessor = Pipeline(
80:         [("encode", encoder_ct), ("decomp", decomp_union), ("scale", StandardScaler())]
81:     )
```

`223:223:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py`
```python
223:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Score and engine checks

Data: complete on-disk Mercedes-Benz input (3,367 training rows, 842 external test-reference rows; 2,693 outer-training and 674 scored rows). No subsample or estimator thread changes.

```text
skrubified score(s): [0.6657156555604316] [pass]
original score(s): [0.6670327598466056] [pass]
stratum score (best): [0.6657156555604316] [pass]
comparison: 0.6657156555604316 vs 0.6670327598466056  delta -0.0013171  (DIFFERENT)
```

Raw R² delta (skrub minus original): `-0.0013171042861740423`. 
This result does **not** clear the rejection above. Where source preprocessing leakage or stopping leakage was fixed, the observed source delta can include that change; additional cited defects prevent attributing the whole delta to leakage alone. 
The best Stratum R² equals the plain-skrub value exactly. 

Full stage status, commands, score-bearing output and hashes: [runtime evidence](runtime_evidence.md).

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

## 1/train4.py — REJECT

Original: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train4.py`  
Plan: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py`

### Replica and same computation

Ordinal baseline and six-model RidgeCV stack, same scored source as train2/train3; conversion adds missing-category fill not present in the source. The fixed 80/20 holdout, raw target, R² metric, feature ordering and constructor hyperparameters are retained, subject to the identified differences below.

**Accepted ordinal leak fix:** source fits the ordinal vocabulary before the outer holdout; the plan fits it after `mark_as_X` on outer-training rows. `unknown_value=-1`, input columns and cast order are retained. The source number therefore cannot be assumed reproducible; an observed delta can contain this fix.

`33:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train4.py`
```python
33: # Identify categorical columns and apply Ordinal Encoding
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
```

`187:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py`
```python
187:     # Encode both and preserve the original astype(str) spelling of missing
188:     # CSV values. Learn the ordinal mapping only from the training rows.
189:     text_cols = s.filter(
190:         lambda col: col.dtype == np.dtype("object")
191:         or isinstance(col.dtype, pd.StringDtype)
192:     )
193:     strings = X.skb.select(text_cols).astype(object).fillna("nan").astype(str)
194:     encoded = strings.skb.apply(
195:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
196:         .set_output(transform="pandas"),
197:         cols=s.all(),
198:     )
199:     other = X.skb.drop(text_cols)
200:     features = (
201:         other.skb.concat([encoded], axis=1)
202:         .reindex(columns=X.columns)
203:         .astype(np.float32)
204:     )
205:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

### Rejected graph difference

The original preprocessing is copied into nested sklearn pipelines, then the whole stack is applied as one estimator. The projection/scaling work remains invisible to per-node measurement. It must be expanded at the same per-inner-fold scopes.

`66:105:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train4.py`
```python
66:     decomp_union = FeatureUnion(
67:         [
68:             ("identity", Pipeline([("passthrough", "passthrough")])),
69:             (
70:                 "pca",
71:                 PCA(n_components=10, random_state=42),
72:             ),
73:             (
74:                 "tsvd",
75:                 TruncatedSVD(n_components=10, random_state=42),
76:             ),
77:             (
78:                 "ica",
79:                 FastICA(n_components=10, random_state=42, max_iter=1000),
80:             ),
81:             (
82:                 "grp",
83:                 GaussianRandomProjection(n_components=10, random_state=42),
84:             ),
85:             (
86:                 "srp",
87:                 SparseRandomProjection(n_components=10, random_state=42),
88:             ),
89:         ]
90:     )
91: 
92:     linear_preprocessor = Pipeline(
93:         [
94:             ("encode", encoder_ct),
95:             ("decomp", decomp_union),
96:             ("scale", RobustScaler()),
97:         ]
98:     )
99: 
100:     tree_preprocessor = Pipeline(
101:         [
102:             ("decomp", decomp_union),
103:         ]
104:     )
105: 
```

`38:58:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py`
```python
38:     decomp_union = FeatureUnion(
39:         [
40:             ("identity", Pipeline([("passthrough", "passthrough")])),
41:             ("pca", PCA(n_components=10, random_state=42)),
42:             ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
43:             ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
44:             ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
45:             ("srp", SparseRandomProjection(n_components=10, random_state=42)),
46:         ]
47:     )
48: 
49:     # Keep these preprocessors inside the base estimators so stacking refits
50:     # them on each of its internal training splits.
51:     linear_preprocessor = Pipeline(
52:         [
53:             ("encode", encoder_ct),
54:             ("decomp", decomp_union),
55:             ("scale", RobustScaler()),
56:         ]
57:     )
58:     tree_preprocessor = Pipeline([("decomp", decomp_union)])
```

`205:205:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py`
```python
205:     pred = features.skb.apply(build_stacking_ensemble(), y=y)
```

**Additional rejection — changed missing-value semantics:** plan adds `.fillna("nan")`; source only calls `.astype(str)`. Under installed pandas 3.0.2, `pd.Series(["a",None],dtype="str").astype(str)` retains missing `NaN`, while `astype(object).fillna("nan").astype(str)` creates the literal category `"nan"`. This changes OrdinalEncoder behavior and later float32 features if missing strings occur. It is not a learned-statistic leak fix. On this dataset it may be dormant, but the contract explicitly requires content-dependent behavior to stay faithful.

`34:40:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train4.py`
```python
34: cat_cols = X.select_dtypes(include=['object']).columns.tolist()
35: if cat_cols:
36:     encoder = OrdinalEncoder(
37:         handle_unknown='use_encoded_value', unknown_value=-1
38:     )
39:     X[cat_cols] = encoder.fit_transform(X[cat_cols].astype(str))
40: 
```

`188:198:mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py`
```python
188:     # CSV values. Learn the ordinal mapping only from the training rows.
189:     text_cols = s.filter(
190:         lambda col: col.dtype == np.dtype("object")
191:         or isinstance(col.dtype, pd.StringDtype)
192:     )
193:     strings = X.skb.select(text_cols).astype(object).fillna("nan").astype(str)
194:     encoded = strings.skb.apply(
195:         OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
196:         .set_output(transform="pandas"),
197:         cols=s.all(),
198:     )
```

A small non-training counterexample was executed with `.venv/bin/python`: source dictionary `{0:"a",1:nan}` versus plan `{0:"a",1:"nan"}`. `select_dtypes(include=["object"])` currently includes the dedicated `str` dtype (with a deprecation warning), so the explicit `StringDtype` selector itself is not being reported as a current dtype-scope mismatch.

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

### Proposed edits

Create the matching path under `skrubify_improve/1/` after approval; preserve the raw converter output. Expand the existing stack’s OOF and outer-fit branches with separate preprocessing/model nodes, keep model parameters and exact row/feature order, and keep the original outer-training preprocessing scopes. Remove the added missing-value fill and preserve source string-casting behavior. Then compare model inputs and score against the source, accounting only for the documented ordinal/selection leak fixes where present.

13/13 static rejects for nested preprocessing visibility; `train2_improve3` also fuses pruning, and `train4` also changes missing-value treatment. No pipeline edits performed.
