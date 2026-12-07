> **Historical source review:** the findings below have now been repaired. See [the approved repairs and current validation](APPROVED_REPAIRS.md). Code line references and verdicts here apply to the pre-repair hashes in results.json.

> **Historical review:** statements accepting a pooled-OOF/mean-fold R² adaptation are superseded by the [2026-12-07 scoring repair](../scoring_review_2026_12_07/README.md). A metric aggregation change is a defect even when numerically close. Preserve the source/feature findings and recorded hashes as historical evidence.

> Semantic sub-review. Final runtime results and verdicts are in [the combined review](README.md). References below are relative to the run root.

# Read-only verification of the nine train0 plans

Run root: `/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1`.
Every citation below is `startLine:endLine:path`, relative to that root unless explicitly absolute. Both exact files of every assigned pair were read in full. No pipeline, original, or skill was edited. No model or projection was fit by this reviewer. The only probes were plain pandas dtype/null checks; runtime below was executed centrally by the parent.

The task-specific overrides apply: plain skrub is required, Stratum was not run and does not determine the verdict; internal CV, ensembles, and existing split helper classes are permitted. These are single-configuration plans: none invents extra variants. All mark raw y, preserve original feature row order, and use the exact source holdout or shuffled five-fold split. All use R². Dropped test predictions/submission writing are outside the scored computation; retained test.csv reads supply the original external vocabulary and must remain.

Final disposition: **4 ACCEPT**, **5 REJECT**. All nine exact plans and originals ran successfully. Native-matrix changes are fitting-path changes even when their isolated numerical effect has not been measured.

<a id="file-1-train0_2-py"></a>

## 1/train0_2.py — ACCEPT

**Verified runtime:** plain skrub `0.6624121126643224`, original `0.661319751512115`, delta `+0.001092361152207455`; both exit 0. [Plan log](logs/1__train0_2.py.skrub.txt), [original log](logs/1__train0_2.py.original.txt).


Original: `pipelines/1/train0_2.py`; plan: `skrubify_improve/1/train0_2.py`.

**Replica:** One-to-one apart from the encoding/category-vocabulary and scored-holdout early-stopping leak fixes. No scored-fold leakage found in the plan.

**Same:** Source drops ID/y at L18-19, uses two matching `train_test_split(test_size=0.2, random_state=42)` calls at L39-44, and blends 0.6 stacking + 0.4 native-category LightGBM at L143-147. Plan marks the same columns and `ShuffleSplit(n_splits=1,test_size=0.2,random_state=42)` at L129-133 and repeats the exact blend at L118-121/L188. Every stacking member and parameter in source L48-111 is retained in plan L54-115: LightGBM/XGBoost 300 rounds, CatBoost 500, RobustScaler+polynomial KernelRidge, RobustScaler+ElasticNetCV, and RidgeCV meta-estimator with 5-fold stacking, `n_jobs=-1`, no passthrough. The reference LightGBM source L121-133 matches plan L167-179. Numeric float32 stack conversion and original column order survive at plan L136-150.

**Leak fixes, side by side:**

- Source `encoder.fit_transform(X_stack[cat_cols].astype(str))` before any split (`27:40:pipelines/1/train0_2.py`). Plan keeps `astype(str)` and the object dtype selection, applies the same OrdinalEncoder after mark_as_X, then restores `X.columns` and float32 (`139:150:skrubify_improve/1/train0_2.py`). Vocabulary learned from scored rows is removed; unknown level remains -1.
- Source casts categories on the entire X_ref before splitting (`33:43:pipelines/1/train0_2.py`). Plan learns category dtypes from outer training rows in `ObjectToCategory.fit` (`17:27:skrubify_improve/1/train0_2.py`), applied downstream at L156-160. Unseen scored categories become missing under the training dtype.
- Source LightGBM `eval_set=[(X_val_ref,y_val)]` and patience 50 use the very rows scored (`135:147:pipelines/1/train0_2.py`). Plan `GetXY(test_size=.2,random_state=42)` takes its eval set only from the outer training rows and retains 1500 estimators/patience 50 (`161:186:skrubify_improve/1/train0_2.py`). The stacking branch still uses every outer training row.

**Score, central full-data run:** plain skrub `0.6624121126643224`; original `0.661319751512115`; delta `+0.0010923611522074`; both exit 0. Logs: `/tmp/mercedes-review-22/1__train0_2.py.{skrub,original}.log`. This is not equality or explained away as noise: the categorical vocabularies and reference booster stopping/training rows intentionally differ to fix the three leaks above, so source score reproduction is not required. The positive direction does not invalidate a leak fix. Runtime supports executability; the source audit establishes the explanation.

**Proposed edits:** none. Internal stacking remains readable existing model code, permitted by the override.

<a id="file-2-train0_1_sol2-py"></a>

## 2/train0_1_sol2.py — ACCEPT

**Verified runtime:** plain skrub `0.6567492885181495`, original `0.6594881306059024`, delta `-0.0027388420877528796`; both exit 0. [Plan log](logs/2__train0_1_sol2.py.skrub.txt), [original log](logs/2__train0_1_sol2.py.original.txt).


Original: `pipelines/2/train0_1_sol2.py`; plan: `skrubify_improve/2/train0_1_sol2.py`.

**Replica:** Faithful apart from vocabulary and scored-holdout early-stopping fixes; no scored-fold leakage found.

**Same:** Raw target/drop ID/y and 80/20 seed-42 split source L16-17/L67-72 map to plan L102-106. The original nonnumeric predicate at L26-28 maps to plan L110-114; categorical values undergo precisely `astype(str)`, including pandas 3 missing values. Both original column order and numeric coercion/fillna(0) are retained at plan L119-133. All CatBoost parameters source L76-87 are kept at plan L144-159, with categorical names and patience passed in fit kwargs for cloneability. XGBoost source L91-113 maps to plan L162-184: 1500 rounds, lr .008, depth 3, subsample .75, colsample .7, alpha 2/lambda 5, seed 42, hist, rmse. Crucially, plan `_create_dmatrix` explicitly returns ordinary DMatrix and its prediction uses every retained tree (`76:85:skrubify_improve/2/train0_1_sol2.py`), matching native source `xgb.train`/`Booster.predict`, rather than the sklearn wrapper's best-iteration truncation. Source 0.5/0.5 blend/R² L115-120 matches plan L88-91/L187-194.

**Leak fixes, side by side:**

- Source fits LabelEncoder on all train strings union test strings before splitting (`50:68:pipelines/2/train0_1_sol2.py`). Plan FoldLabelEncoder learns sorted ranks from outer training strings plus the same external test vocabulary (`12:48`, `116:126:skrubify_improve/2/train0_1_sol2.py`). Scored-only strings map to -1. OrdinalEncoder's missing code is converted to the final LabelEncoder-compatible missing rank only when a genuine missing level was seen; alignment-only missing test columns do not become labels. Test reference is legitimate and was not discarded.
- Source CatBoost uses `(X_val_cb,y_val)` and native XGBoost uses `(dval,'val')`, both patience 50 (`76:88`, `106:112:pipelines/2/train0_1_sol2.py`). Plan uses matching inner 20% seed-42 splits of only the outer training rows and retains both round limits and patience (`135:184:skrubify_improve/2/train0_1_sol2.py`).

**Score, central full-data run:** plain skrub `0.6567492885181495`; original `0.6594881306059024`; delta `-0.0027388420877529`; both exit 0. Logs: `/tmp/mercedes-review-22/2__train0_1_sol2.py.{skrub,original}.log`. The changed vocabulary and inner stopping/training scope explain why identical scores should not be expected. No non-leak model or prediction change was identified.

**Proposed edits:** none. DMatrix/full-booster subclass is substantive and keeps native behavior; blindly replacing it with ordinary XGBRegressor would change the prediction path.

<a id="file-2-train0_2_sol2-py"></a>

## 2/train0_2_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6578511238997671`, original `0.6604889494529637`, delta `-0.0026378255531965822`; both exit 0. [Plan log](logs/2__train0_2_sol2.py.skrub.txt), [original log](logs/2__train0_2_sol2.py.original.txt).


Original: `pipelines/2/train0_2_sol2.py`; plan: `skrubify_improve/2/train0_2_sol2.py`.

**Blocking non-leak mismatch — added categorical null fill.** Original CatBoost preprocessing uses only `X_cb[col].astype(str)` (`35:38:pipelines/2/train0_2_sol2.py`) and LabelEncoder vocabulary uses original strings without a null fill (`54:64:pipelines/2/train0_2_sol2.py`). Plan changes both training and test strings to `.astype(str).fillna("nan")` (`109:120:skrubify_improve/2/train0_2_sol2.py`). pandas 3.0.2 preserves NaN through astype(str); this fill replaces missing values with an ordinary label. It changes CatBoost input and categorical vocabulary/order, and merges actual missing values with any literal "nan" string. It is not a leak fix. A null-free dataset and matching score cannot validate it.

**Otherwise preserved:** source 80/20 seed-42 splits L71-76 become plan L103-107. Numeric/binary columns remain in source order. PCA/FastICA/TruncatedSVD each have 10 components, seed 42, ICA max_iter 1000 (`78:95:pipelines/2/train0_2_sol2.py` versus `132:147:skrubify_improve/2/train0_2_sol2.py`); the three append in the same PCA, ICA, TSVD order after original encoded features. These source decompositions already fit on outer training rows, and plan retains that scope; it does not claim a new decomposition leak fix. CatBoost1200, native-DMatrix XGBoost1500, and LightGBM1000 parameters source L109-167 match plan L156-219. Full-booster prediction is kept at plan L78-86. The equal thirds multiply/add order source L174-176 is preserved at plan L89-92.

**Valid leak fixes:** source global LabelEncoder fit L54-75 becomes fold+test vocabulary after marks at plan L116-125, and source all three boosters stopping on scored validation rows L121/L139-166 becomes matching inner training-only splits at plan L149-154/L168-218. Patience stays 50 and caps stay 1200/1500/1000. No scored-fold leak found after those corrections.

**Runtime, central full data:** plain skrub `0.6578511238997671`; original `0.6604889494529637`; delta `-0.0026378255531966`; both exit 0. Current data is null-free, so this run exercises the accepted vocabulary/stopping changes but cannot remove the static null mismatch. Proposed edit: remove the two categorical `.fillna("nan")` additions while retaining numeric `.fillna(0)` and the existing FoldLabelEncoder missing-level handling. Do not edit the original.

<a id="file-2-train0_3_sol2-py"></a>

## 2/train0_3_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6510138865479758`, original `0.6519401294380511`, delta `-0.00092624289007536831`; both exit 0. [Plan log](logs/2__train0_3_sol2.py.skrub.txt), [original log](logs/2__train0_3_sol2.py.original.txt).


Original: `pipelines/2/train0_3_sol2.py`; plan: `skrubify_improve/2/train0_3_sol2.py`.

**Blocking non-leak mismatch — added categorical null fill.** Source only casts categorical training strings (`36:39:pipelines/2/train0_3_sol2.py`) and builds LabelEncoder vocabulary directly from `.astype(str)` (`55:65:pipelines/2/train0_3_sol2.py`). Plan inserts `.fillna("nan")` on both training and test categorical frames (`139:149:skrubify_improve/2/train0_3_sol2.py`). Same confirmed pandas 3 null-semantic defect as preceding file; it affects CatBoost plus label codes independently of the intended vocabulary-scope correction.

**Otherwise preserved:** source three matching 80/20 seed-42 splits L81-90 become plan L131-135. Native categorical CatBoost1200 and native-DMatrix XGBoost1500 parameters/retained-tree predictions source L94-131/L171-175 match plan L183-225/L102-117. Stacking source L134-168 is preserved at plan L228-258: RobustScaler+PCA25+ElasticNetCV l1 ratios .1/.5/.9 cv5; RobustScaler+PCA20+RBF KernelRidge alpha1 gamma.01; ElasticNetCV final cv5 seed42, stacking cv5/n_jobs=-1. Plan keeps original numeric-first then dummy-block order and float64 array (`163:174:skrubify_improve/2/train0_3_sol2.py`). No extra models/variants, clipping, or target transform.

**Valid leak fixes, side by side:** source LabelEncoder fits full training union test at L55-65; plan fits outer training plus test at L144-154. Source `pd.get_dummies(pd.concat([X,X_test]),drop_first=True)` learns from full table (`71:89:pipelines/2/train0_3_sol2.py`); plan `DummyVocabulary.fit` learns drop-first columns from outer training plus test (`77:94`, `163:173:skrubify_improve/2/train0_3_sol2.py`). Its transform uses drop_first=False then reindexes learned columns, correctly avoiding dropping a new baseline per scored split and maintaining all-zero missing/unseen codes. Source scored-holdout CatBoost/XGB stopping L106/L124-130 moves into matching inner 20% splits at plan L176-225. Stack still fits all outer training rows. No scored-fold leak found.

**Runtime, central full data:** plain skrub `0.6510138865479758`; original `0.6519401294380511`; delta `-0.0009262428900753`; both exit 0. The CLI would call this close, but current data is null-free, so that does not exercise or cure the categorical-null mismatch. Vocabulary and stopping corrections explain why exact equality is not required. Proposed edit: remove only the two added categorical null fills.

<a id="file-2-train0_improve0_sol2-py"></a>

## 2/train0_improve0_sol2.py — ACCEPT

**Verified runtime:** plain skrub `0.5622203216731443`, original `0.5575999313665548`, delta `+0.0046203903065894503`; both exit 0. [Plan log](logs/2__train0_improve0_sol2.py.skrub.txt), [original log](logs/2__train0_improve0_sol2.py.original.txt).


Original: `pipelines/2/train0_improve0_sol2.py`; plan: `skrubify_improve/2/train0_improve0_sol2.py`.

**Replica:** Static review finds only justified leak fixes and the documented fold-score aggregation difference. Successful plain-skrub execution is recorded above. No scored-fold leakage found.

**Same:** Source KFold(5,shuffle=True,random_state=42) L140-142 is plan L353-358; marks retain raw y/drop ID. Source CatBoost/XGB L184-224 and plan L230-274 retain 1200/1500 caps, .02/.008 learning rates, depth4/3, l2=5 and alpha2/lambda5, subsampling and hist/rmse, and patience50. Source per-fold seeds `42+fold` at L191/L213 are recovered by plan `held_out_seed` L133-147 from the omitted KFold block, including unequal fold sizes; inner learners reset their local row indices before reconstructing their local folds (plan L288-318). XGB explicitly preserves ordinary DMatrix training and all retained trees at plan L118-130. Decomposition capped width min(10,n_features), numeric-only input, seed42, ICA max_iter1000, and PCA/ICA/TSVD appended named order are kept at plan L61-86/L202-216. SLSQP initial [.5,.5], [0,1] bounds and sum-to-one constraint are kept at plan L329-340; prediction order remains CB then XGB.

**Leak fixes, side by side:**

- Source all-table LabelEncoder union test (`50:60:pipelines/2/train0_improve0_sol2.py`) becomes fold training+test mapping (`178:199:skrubify_improve/2/train0_improve0_sol2.py`), with original null semantics.
- Source fits PCA/ICA/TSVD before CV on all numeric train rows (`75:110:pipelines/2/train0_improve0_sol2.py`). Plan gives each its own fold-local estimator after mark_as_X (`202:216:skrubify_improve/2/train0_improve0_sol2.py`).
- Source boosters early-stop on each fold's scored rows (`197:202`, `215:221:pipelines/2/train0_improve0_sol2.py`). Plan inner split uses training only, preserving patience/caps (`218:273:skrubify_improve/2/train0_improve0_sol2.py`).
- Source optimizes its final blend directly on the same OOF labels it scores (`229:250:pipelines/2/train0_improve0_sol2.py`). Plan `SLSQPBlend.fit` generates an inner five-fold OOF matrix on only the outer training rows, optimizes the same objective/constraints, then applies weights only to outer predictions (`280:345`, `361:370:skrubify_improve/2/train0_improve0_sol2.py`). The inner member models are not averaged into scored predictions.

**Metric aggregation:** source pooled OOF R² L249-250 becomes mean outer-fold R² at plan L373-376. This is the documented DataOps fold-aggregation adaptation, but R² is not additive; the numerical difference can be appreciable even for equal fold sizes, because each fold has a different target variance/mean. Do not explain its delta as merely ~1e-9 unequal-row rounding. All leak corrections above also change predictions.

**Proposed edits:** none; source review and native execution pass. Internal SLSQP/OOF code is permitted by task override.

<a id="file-2-train0_improve2_sol2-py"></a>

## 2/train0_improve2_sol2.py — REJECT

**Verified runtime:** plain skrub `0.5619860657402811`, original `0.5582640346585899`, delta `+0.0037220310816912239`; both exit 0. [Plan log](logs/2__train0_improve2_sol2.py.skrub.txt), [original log](logs/2__train0_improve2_sol2.py.original.txt).


Original: `pipelines/2/train0_improve2_sol2.py`; plan: `skrubify_improve/2/train0_improve2_sol2.py`.

**Blocking non-leak mismatch — native XGBoost fitting path.** Source explicitly builds ordinary DMatrix for training/eval then invokes native `xgb.train` (`204:228:pipelines/2/train0_improve2_sol2.py`). Plan `AllTreesXGB` only overrides fit/seed and predict (`158:167:skrubify_improve/2/train0_improve2_sol2.py`) and constructs it with tree_method="hist" both inner and outer (`376:397`, `576:600:skrubify_improve/2/train0_improve2_sol2.py`). Installed XGBRegressor `_create_dmatrix` uses QuantileDMatrix for hist, with eval matrices referencing training quantiles (`1254:1264:/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/xgboost/sklearn.py`). This is a genuine changed training/evaluation representation, not a leak fix; the full-booster predict override fixes tree truncation but does not restore native matrix construction. No fitting probe was run to isolate the numerical effect.

**Otherwise preserved:** same KFold5 seed42 and `42+fold` model seeds (source L126-128/L193/L218/L236-252; plan L477-489/L499-503/L552-617). Exact CatBoost1500 lr.015 depth3 l2=6; XGB1500 lr.01 depth2 alpha3 lambda8; Lasso(.05,max_iter2000), Ridge(10), ElasticNet(.05,l1_ratio.5,max_iter2000). Original input excludes categorical label columns from XGB/linear features but includes category TE columns; plan numeric + PCA/ICA/TSVD/GRP/SRP + TE matches that order (source L173-184/L205-207; plan L522-548). Binary criterion <=2 distinct values, original component cap min(10,n_binary), zero-binary skip, exact projection settings, scaler training scope, and unrenormalized final SLSQP vector are preserved (source L73-124/L264-283; plan L81-108/L183-192/L421-459/L525-548/L622-623).

**Valid leak fixes, side by side:** source full-table LabelEncoder L57-67 becomes fold+test vocabulary L509-521; source all-table binary detection/decomposition L73-124 becomes fold-local selectors/components L522-543; source TE global target prior `global_mean=np.mean(y_arr)` L145-168 becomes SmoothedTargetEncoding.mean_ learned only from current fit y L111-146/L544-546, retaining smoothing10 and same category count/mean formula. Source in-fold training encodings still use its own category target means: plan intentionally preserves that training feature behavior. Source CB/XGB scored-fold stopping L199/L221-227 becomes training-only GetXY L550-600. Source same-OOF SLSQP fit-and-score L258-286 becomes inner OOF only, same optimization, at plan L346-459/L619-631. Those are valid corrections, not justifications for the DMatrix change.

**Metric:** pooled OOF R² source L283-284 becomes mean outer-fold R² plan L634-636; see the nonadditive-R² qualification above.

**Additional conditional edge:** inner_features reindexes test_X to every cat column before giving it to FoldLabelEncoder (`310:313:skrubify_improve/2/train0_improve2_sol2.py`). A test-absent column thereby acquires artificial NaNs which the encoder now counts as genuine `seen_missing`, unlike the outer branch's shared-column intersection L515-516. Preserve original missing-column fallback (source L59-67) by passing only shared columns in inner branches too. Current full-schema test.csv can conceal this.

**Proposed edits:** restore ordinary DMatrix creation in AllTreesXGB (as done in the accepted baseline plan), preserve exact native retained-tree prediction; use test/feature column intersection for inner vocabulary. Runtime alone does not excuse a changed path.

<a id="file-2-train0_improve3_sol2-py"></a>

## 2/train0_improve3_sol2.py — REJECT

**Verified runtime:** plain skrub `0.5630046919823426`, original `0.5575167015795169`, delta `+0.0054879904028256599`; both exit 0. [Plan log](logs/2__train0_improve3_sol2.py.skrub.txt), [original log](logs/2__train0_improve3_sol2.py.original.txt).


Original: `pipelines/2/train0_improve3_sol2.py`; plan: `skrubify_improve/2/train0_improve3_sol2.py`.

**Blocking non-leak mismatch — native XGBoost fitting path.** Native DMatrix/train source L210-231 becomes AllTreesXGB without `_create_dmatrix` override (`178:186:skrubify_improve/2/train0_improve3_sol2.py`), used with hist at inner L372-393 and outer L563-584. Therefore sklearn uses QuantileDMatrix as cited above. Full retained-tree prediction is preserved, but matrix construction is not. Restore native ordinary DMatrix.

**Second non-leak mismatch — incomplete categorical predicate.** Source first identifies every nonnumeric column as cat_features (`25:28:pipelines/2/train0_improve3_sol2.py`), then constructs its quirky precedence-sensitive categorical list (`95:107:pipelines/2/train0_improve3_sol2.py`) **and appends all cat_features missing from it** (`108:111:pipelines/2/train0_improve3_sol2.py`). Plan predicate reproduces only the first list (`23:34:skrubify_improve/2/train0_improve3_sol2.py`), then uses it directly for outer L530-532 and inner L321-323. Missing union matters for a pandas3 string-dtype column whose name neither starts X nor appears in NAMED_CATS: source label/frequency-encodes it, plan coerces it to zero numeric. Pure pandas probe confirmed such a column has initial predicate False but initial nonnumeric cat_features=True. Current Mercedes X-named columns conceal this; it is still dropped data-dependent logic.

**Otherwise preserved:** exact source KFold5 seed42, per-fold 42+fold seeds, interleaved per-category `_le`, `_freq` pairs followed by numerics, const std>1e-7 then transposed duplicate-drop, decomposition order and cap, FastICA max_iter500/tol1e-3. See source L117-173 versus plan L72-148/L319-362/L528-556. XGB1500 lr.008 depth3 alpha2 lambda5; LGB1500 lr.008 depth3/leaves7/bagging_freq1; CB1500 lr.01 depth4 l2=5; ET300 depth6 max_features.6 min_leaf3 all retained (source L212-286; plan L563-635). LightGBM source passes empty callbacks and has no stopping (L251-256); plan correctly trains it on all outer training rows and does not add early stopping (L558-560/L585-603). SLSQP max(0,w)/sum(w) loss, final normalization, member order XGB/LGB/CB/ET, and percentile clip .05/99.95 all remain (source L292-322; plan L446-500/L638-641).

**Valid leak fixes:** full-table label vocabulary, normalized frequencies, std/duplicate-column selection, and decomposition source L117-173 become training-only fits at plan L535-556 and analogous inner nodes L334-361. CB/XGB scored-fold stopping source L224-230/L273 becomes train-only GetXY at plan L560-583/L604-621. Source same-OOF optimized weights and full-y percentiles L292-320 become inner-OOF weights and outer-training-y bounds at plan L365-484/L638-641. No scored-fold leak found.

**Metric:** pooled R² source L322 versus fold-mean R² plan L645-646; not guaranteed numerically close. Inner test-column reindex at plan L335 has the same artificial-missing vocabulary conditional issue described for improve2; source second encoding assumes df_test[c] exists, so missing columns originally fail rather than invent a missing level.

**Proposed edits:** native DMatrix override; union the original nonnumeric cat_features into the predicate; preserve original test-column handling. Retain the intentionally odd precedence behavior for the remainder.

<a id="file-2-train0_improve4_sol2-py"></a>

## 2/train0_improve4_sol2.py — REJECT

**Verified runtime:** plain skrub `0.5635427374919538`, original `0.5596938648114431`, delta `+0.0038488726805107065`; both exit 0. [Plan log](logs/2__train0_improve4_sol2.py.skrub.txt), [original log](logs/2__train0_improve4_sol2.py.original.txt).


Original: `pipelines/2/train0_improve4_sol2.py`; plan: `skrubify_improve/2/train0_improve4_sol2.py`.

**Blocking non-leak mismatch — native XGBoost fitting path.** Source uses DMatrix and native train (`145:168:pipelines/2/train0_improve4_sol2.py`), while plan AllTreesXGB lacks `_create_dmatrix` override (`93:101:skrubify_improve/2/train0_improve4_sol2.py`) and uses hist for inner/outer models at L313-334/L506-527. It changes fitting/evaluation to sklearn QuantileDMatrix independently of the leak fixes. Restore ordinary DMatrix construction while retaining all-tree prediction.

**Otherwise preserved:** same raw y/drop ID, KFold5 seed42, per-fold model seeds; original categorical predicate/string/null semantics; category+test sorted label codes; encoded feature order; row_binary_sum only when some binary columns exist; binary test `set(unique).issubset({0,1})` includes encoded categories as in source; sparsity denominator includes row_binary_sum, with source order retained (source L55-92; plan L450-475 and inner L230-275). Zero-variance criterion nunique>1 remains. The log transform is `log(y+shift)` and inverse `exp(p)-shift`, with fold-trained shift and raw-domain marks (`477:479`, `401:405`, `554:558:skrubify_improve/2/train0_improve4_sol2.py`). The conditional nonpositive-y shift is implemented, not hardcoded to 0 despite the TargetMinimum docstring. Same CB1500 lr.03 depth4 l2=5; XGB1800 lr.01 depth3 alpha2 lambda5; LGB1800 lr.015 leaves15 depth4 alpha1 lambda3; StandardScaler+RidgeCV(logspace(-2,4,20)); all stopping patience50. Native LightGBM train becomes the equivalent sklearn regressor with original objective/metric/booster params and no added bagging frequency (source L173-195; plan L104-112/L528-548). Member inversion occurs before NNLS; NNLS is normalized or falls back to equal fourths, and final prediction clips only after raw-domain blend (source L212-230; plan L377-421/L554-563).

**Valid leak fixes:** source global vocabulary/binary/variance selection L55-92 become training-local encoders/selectors L450-475. Source log-shift minimum from full y L94-99 becomes training-y TargetMinimum at plan L55-63/L477-479 (and per-inner-fit L284-288). Source all three boosters stop on scored rows L140/L160-195; plan uses matching training-only GetXY with unchanged patience/caps at L481-548. Source fits NNLS to the same pooled OOF labels it reports and clips against full target min/max L218-230; plan learns NNLS weights from inner OOF only and clip bounds from outer training y L278-398/L560-563. No scored-fold leak found.

**Metric:** pooled OOF R² source L230 becomes mean fold R² plan L567-568; use same qualification as improve0. Inner test-column reindex at plan L240 has the same artificial missing-level conditional concern as improve2.

**Proposed edits:** restore native DMatrix and shared-column handling for inner vocabulary. No additional target/model redesign.

<a id="file-2-train0_sol2-py"></a>

## 2/train0_sol2.py — ACCEPT

**Verified runtime:** plain skrub `0.6567492885181495`, original `0.6594881306059024`, delta `-0.0027388420877528796`; both exit 0. [Plan log](logs/2__train0_sol2.py.skrub.txt), [original log](logs/2__train0_sol2.py.original.txt).


Original: `pipelines/2/train0_sol2.py`; plan: `skrubify_improve/2/train0_sol2.py`.

Both files were read in full and paired to this exact original. The original bytes equal `pipelines/2/train0_1_sol2.py`; the plan bytes equal `skrubify_improve/2/train0_1_sol2.py` (manifest SHA256 `523f3c6ae6985ca3c64fccb6dd84da333a83680fb3708935dc70066ac00e5a1b`). Consequently the complete feature/model/split/metric/prediction and leak-fix audit in that section applies at the same line numbers to this pair too.

Specifically, source full-table/test LabelEncoder L50-60 becomes plan fold+test sorted codes L12-48/L116-126; source CatBoost/XGB stopping on scored holdout L88/L106-112 becomes plan matching training-only split L135-184; exact original DMatrix training and full-booster prediction are retained by plan L76-85. Same 0.5 blend, same R², no residual scored-fold leak found. Submission/test prediction output is the only dropped nonscoring work.

**Runtime:** exact duplicate computation already ran centrally for train0_1_sol2: plan `0.6567492885181495`, source `0.6594881306059024`, delta `-0.0027388420877529`, both exit 0. The exact path also ran successfully with those same scores, as recorded above. This is not a substituted sibling source comparison: byte equality was independently checked for both originals and both plans after reading the exact originals.

**Proposed edits:** none.

## Cross-file evidence and next actions

Plain pandas probe using installed pandas3.0.2, with no estimator fitting:

```text
pd.Series(['a', np.nan, 'z']).astype(str)                -> ['a', nan, 'z']
pd.Series(['a', np.nan, 'z']).astype(str).fillna('nan')  -> ['a', 'nan', 'z']
```

This confirms the two categorical null fills are actual semantic changes, not harmless compatibility boilerplate. The exact native XGBoost baseline plans explicitly override DMatrix creation, so the three AllTreesXGB omissions are concrete, actionable source-path inconsistencies.

Only proposed repairs: remove the four added categorical null fills across train0_2/train0_3; restore ordinary DMatrix training in the three improve2/3/4 AllTreesXGB classes; restore improve3's initial nonnumeric categorical union; preserve inner test-column vocabulary semantics. No changes were applied. Serial plain-skrub runtime has been merged into the dispositions above; Stratum is intentionally out of scope. A runtime score cannot override any cited non-leak discrepancy.
