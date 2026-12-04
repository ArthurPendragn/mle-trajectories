> **Historical source review:** the findings below have now been repaired. See [the approved repairs and current validation](APPROVED_REPAIRS.md). Code line references and verdicts here apply to the pre-repair hashes in results.json.

> Semantic sub-review. Final runtime results and verdicts are in [the combined review](README.md). References below are relative to the run root.

# Source review: train3 and ensembles

Run root: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1` (all references below are relative to this root). Read all six exact source/plan pairs in full, the full DataOps guide, verify-skrubify skill, and converter SYSTEM. No pipeline, source, or skill was edited. No predictor, projection, or other learned model was fitted by this reviewer. Parent owns serial plain-skrub runtime checks. Stratum was not run and is not an acceptance requirement, per task override.

Final verdicts: **REJECT** the two train3 plans; **ACCEPT** all four ensembles. Every plan and original ran successfully. Runtime success does not clear either source rejection.

Data inspected without fitting: current dataset `input/train.csv` has 3367 rows, test has 842, and features have zero missing values. The test file has an `X0='ac'` and an `X2='j'` level absent from the entire labeled training table. These legitimate external reference levels affect sorted integer codes; they are not merely submission-only data.

<a id="file-2-train3_sol2-py"></a>

## 2/train3_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6560924967523893`, original `0.6602550432398859`, delta `-0.0041625464874965878`; both exit 0. [Plan log](logs/2__train3_sol2.py.skrub.txt), [original log](logs/2__train3_sol2.py.original.txt).


Original: `pipelines/2/train3_sol2.py`. Plan: `skrubify_improve/2/train3_sol2.py`.

Not a one-to-one replica after allowing the genuine preprocessing and stopping leak fixes.

### Defects

1. **External test vocabulary was removed.** Original `142:152:pipelines/2/train3_sol2.py` fits each LabelEncoder on `set(X[col].astype(str)).union(set(X_test[col].astype(str)))`. Plan `196:205:skrubify_improve/2/train3_sol2.py` explicitly says “Do not learn codes from the test file” and fits OrdinalEncoder on only outer training rows. Removing scored validation levels is the accepted leak fix; also removing external test levels changes the feature source and is not required for that fix. On the actual data, retaining the legitimate external test reference gives known `X0='ad'` code 4, whereas this plan gives code 3; known `X2='k'` gives 30 versus 29. Many later sorted levels shift too. Keep train-fold plus test vocabulary, exclude scored rows, and give genuinely unknown levels a consistent sentinel, as the ensemble plans already do.

2. **Native DMatrix training was changed to QuantileDMatrix training.** Source `183:205:pipelines/2/train3_sol2.py` explicitly constructs `xgb.DMatrix` and calls `xgb.train`. Plan `104:108:skrubify_improve/2/train3_sol2.py` only overrides prediction on XGBRegressor, and `237:259:skrubify_improve/2/train3_sol2.py` trains it with `tree_method='hist'`. Installed XGBoost 3.3.0 at `.venv/lib/python3.14/site-packages/xgboost/sklearn.py:1254` implements `_create_dmatrix` by choosing QuantileDMatrix when `_can_use_qdm(tree_method, device)` is true. This is native training semantics drift, independently of any leak fix. Override `_create_dmatrix` to preserve DMatrix (as improve2 does), or retain a native-training estimator. The all-retained-round prediction override itself correctly preserves source Booster.predict behavior.

3. **Categorical missing values were changed to literal strings.** Source `56:57`, `125:126`, and `142:152:pipelines/2/train3_sol2.py` use `astype(str)` without filling. Plan `163:164:skrubify_improve/2/train3_sol2.py` adds `.fillna('nan')` before all categorical consumers. With installed pandas 3.0.2, `pd.Series(['a', np.nan, 'z']).astype(str).tolist()` is `['a', nan, 'z']`; adding the fill yields `['a', 'nan', 'z']`. Missingness, category identity, and sorted one-hot/ordinal order differ. The present null-free data hides this semantic change. Preserve source stringification under the current environment; do not claim the extra fill is an identity.

### Genuine leak fixes, side by side

- Median/scaling/OHE: source `44:57:pipelines/2/train3_sol2.py` learns `median`, `scaler.fit_transform`, and `ohe.fit_transform` on the entire labeled table before the split at 159. Plan first marks X at `146:149:skrubify_improve/2/train3_sol2.py`, then applies median-with-zero-empty fallback, MinMaxScaler `(0,1)`, and dense unknown-ignoring OHE at `157:174`. That moves the learned steps to the outer training rows and keeps their intended settings.
- Geometry: source `75:112:pipelines/2/train3_sol2.py` fits SVD, NMF, and k=4/8/16 MiniBatchKMeans on all rows. Plan applies matching adaptive components and clusters after the mark at `181:191:skrubify_improve/2/train3_sol2.py`; class parameters are at `15:78`. This fixes full-table geometric fitting.
- Early stopping: source `168:205:pipelines/2/train3_sol2.py` uses scored validation rows as CatBoost eval_set and XGB dval, patience 50, caps 1200/1500. Plan `210:259:skrubify_improve/2/train3_sol2.py` uses matched GetXY 20%, seed 42 inner splits of the outer training rows and retains those caps, patience, model settings, and XGB train/eval ordering. This is an accepted stopping leak fix, so the original score is not expected to reproduce exactly.

### Preserved

Raw y; ID/y removal; original row order and 80/20 seed-42 holdout via ShuffleSplit (`158:164:pipelines/2/train3_sol2.py` versus plan `144:149`); raw numeric CatBoost input rather than scaled numeric input; base feature order restored before concatenating geometry (`193:208` plan); SVD then NMF then k4/k8/k16 distance/minimum block order; per-fit component formulas; NMF clipping; 50/50 prediction blend with eval-mode gating (`207:212` source versus `134:137`, `262:269` plan); R². No choice or new variant. Test predictions and submission output are legitimately omitted, but test vocabulary is not.

Capped clusters are handled: source `99:112` dictionary overwrite retains one column per repeated actual_k name; plan `189:191` drops duplicate names keeping last. Capped repeated blocks are adjacent, have identical k/seed/input, and therefore retain the same names/order/values. No capped-k issue found.

No outer-scored-row leak remains in the plan as read. The rejection is for independent feature-source, null, and native-training changes. Runtime succeeds as recorded above; do not explain its entire delta as a leak fix.

<a id="file-2-train3_improve2_sol2-py"></a>

## 2/train3_improve2_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6564341198197354`, original `0.6606732205306493`, delta `-0.0042391007109138235`; both exit 0. [Plan log](logs/2__train3_improve2_sol2.py.skrub.txt), [original log](logs/2__train3_improve2_sol2.py.original.txt).


Original: `pipelines/2/train3_improve2_sol2.py`. Plan: `skrubify_improve/2/train3_improve2_sol2.py`.

Not a one-to-one replica because it repeats two train3 defects.

### Defects

1. **External test vocabulary removed.** Source `237:247:pipelines/2/train3_improve2_sol2.py` fits LabelEncoder on labeled plus test categories. Plan `365:375:skrubify_improve/2/train3_improve2_sol2.py` explicitly excludes “the external test table.” Preserve legitimate test levels while fitting the labeled part on each outer training fold. Actual code shifts are the `X0='ad'` 4→3 and `X2='k'` 30→29 examples above.
2. **Extra missing-category fill.** Source `59`, `97:101`, `110:113`, `220:221`, `237:247:pipelines/2/train3_improve2_sol2.py` uses plain `astype(str)`. Plan `251:252:skrubify_improve/2/train3_improve2_sol2.py` forcibly fills missing values with literal `'nan'`. Besides category codes/OHE order, this changes groupby behavior (source null keys are excluded), pairwise interaction keys (source missing strings propagate), and pair-frequency denominators. This is a real semantic change even though current CSVs are null-free.

### Genuine leak fixes, side by side

- Source `46:60:pipelines/2/train3_improve2_sol2.py` fits median, min-max, and OHE on the full table; plan marks X at `239:244`, then refits them at `254:267:skrubify_improve/2/train3_improve2_sol2.py` with the original settings and empty-column fallback.
- Source `94:116:pipelines/2/train3_improve2_sol2.py` derives per-category row-sum mean/std and normalized pair counts from the full table. Plan `48:114` and `282:303:skrubify_improve/2/train3_improve2_sol2.py` learns each from outer training rows. Group std remains sample std, missing/singleton fallback is 0, group mean fallback remains mean of group means, pair order is combinations of first six discovered categorical columns.
- Source `121:207:pipelines/2/train3_improve2_sol2.py` fits SVD/NMF/PCA/ICA/FA/GRP and distance clusters before the outer split. Plan `305:355:skrubify_improve/2/train3_improve2_sol2.py` fits each downstream of marked X, preserving component caps, every estimator argument, optional ICA/FA fitting, block order, and minimum distances.
- Source `263:300:pipelines/2/train3_improve2_sol2.py` early-stops both models on scored validation. Plan `379:426:skrubify_improve/2/train3_improve2_sol2.py` keeps all model arguments, 1200/1500 caps, patience 50, and train/eval ordering but uses matched inner 20%, seed-42 splits.

### Preserved

The row-active sum/mean/population-std/nonzero/skew/kurtosis operations (`78:84` source versus `274:281` plan) use numpy semantics, including SciPy defaults. Interleaved group mean/std column order is restored at plan `293:300`. Geometry fillna(0), base feature order, raw numeric CatBoost inputs, numeric coercion/fill for XGB, equal blend, R², raw y, and the original seed-42 outer holdout match (`215:259`, `302:308` source versus `357:377`, `428:433`, `239:244` plan). No added variant.

Unlike train3_sol2, **native XGBoost semantics are preserved**: source `278:300` uses DMatrix/xgb.train; plan `218:226` overrides `_create_dmatrix` to DMatrix and Booster.predict with all retained rounds. Alias parameters `alpha/lambda`→`reg_alpha/reg_lambda` and boost-round count→n_estimators retain meaning.

Capped-cluster names coalesce at plan `352:355`. Source dictionary keeps the first insertion position and last identical seeded values; plan keeps the first of adjacent identical capped blocks. No capped-k/order problem found.

No outer-scored-row leak remains as read. Runtime succeeds as recorded above; score cannot excuse the defects above.

<a id="file-ensemble-ensemble1-py"></a>

## ensemble/ensemble1.py — ACCEPT

**Verified runtime:** plain skrub `0.6617014753878707`, original `0.6619799266508448`, delta `-0.00027845126297409983`; both exit 0. [Plan log](logs/ensemble__ensemble1.py.skrub.txt), [original log](logs/ensemble__ensemble1.py.original.txt).


Original: `pipelines/ensemble/ensemble1.py`. Plan: `skrubify_improve/ensemble/ensemble1.py`.

Source review and plain-skrub execution pass: one-to-one scored computation apart from the label-vocabulary leak fix.

**Leak fix, side by side:** source `201:213:pipelines/ensemble/ensemble1.py` adds `df_val[col].astype(str).unique()` to labeled training and test levels before LabelEncoder.fit. Plan `102:136` and `322:331:skrubify_improve/ensemble/ensemble1.py` learns sorted codes from outer training plus test and assigns -1 to levels absent from both. The external test reference is preserved. Scored validation levels are excluded. This is the only intentional scored-computation deviation found.

**Same:** source `33:41` 80/20 seed-42 split and reset-index behavior are plan `270:276`. Numeric dtype selection, nonconstant test `nunique()>1`, original tuple-key duplicate comparison, first surviving column and original order are source `48:67` versus plan `18:32`, `279:284`, `332:339`. A pure pandas test with identical `[1,2,nan]` numeric columns confirmed both tuple-dict source and plan signatures.duplicated retain the two columns; no NaN coalescing mismatch was found.

Source `75:164` and `166:178` versus plan `286:320` preserve numeric fillna(0); numpy sum/mean/population std; adaptive min(10,max(2,width-1)) component formula; PCA/SVD/optional ICA/GRP/SRP order and all arguments; categorical training-only count maps. Source `215:238` versus plan `335:346` preserves float32 tree conversion; outer-train OHE; RobustScaler applied to the entire tree representation; onehot-first then scaled-tree linear order and final float32 cast.

All six learners and arguments in source `280:358` match plan `157:201`. Source five inner KFold members (`260:278`) and per-fold seeds 42+fold match plan `220:235`. OOF matrix is float64 as source. Source `365:384` versus plan `238:261` preserves SLSQP mean-squared loss, initialization, bounds, sum-to-one constraint, use of result.x without a success fallback, and final `0.75*meta + 0.25*(0.5*xgb+0.5*cb)`. There is no clipping in either file. R² and raw target domain match. Source submission prediction/writing is omitted.

The internal ensemble node is legitimate under the task override. Preprocessing remains fitted once on outer training rows, as source; changing it to per-inner-member fitting would redesign the source. No outer holdout leakage remains. No prediction-only wrapper rewrite is needed. Runtime succeeds as recorded above.

<a id="file-ensemble-ensemble2-py"></a>

## ensemble/ensemble2.py — ACCEPT

**Verified runtime:** plain skrub `0.6655904935181813`, original `0.6623189688142032`, delta `+0.0032715247039781792`; both exit 0. [Plan log](logs/ensemble__ensemble2.py.skrub.txt), [original log](logs/ensemble__ensemble2.py.original.txt).


Original: `pipelines/ensemble/ensemble2.py`. Plan: `skrubify_improve/ensemble/ensemble2.py`.

Source review passes, with genuine full-table preprocessing leaks moved to the outer training rows. Plain-skrub execution also passes, as recorded above.

**Leak fixes, side by side:**

- Source `37:49:pipelines/ensemble/ensemble2.py` learns constants and tuple-key duplicate columns before split `183:194`; plan `304:306:skrubify_improve/ensemble/ensemble2.py` applies the matching numeric nonconstant selector and tuple-key duplicate pruner after X is marked (`294:299`).
- Source `55:121:pipelines/ensemble/ensemble2.py` computes learned decompositions from full-table float32, zero-filled numeric inputs. Plan `311:324:skrubify_improve/ensemble/ensemble2.py` reproduces row statistics and all adaptive decompositions on outer training rows, retaining sample std, conditional zero-width branch, component formula (width==1→1), estimator settings and optional ICA.
- Source `123:132:pipelines/ensemble/ensemble2.py` count maps include the full labeled table plus external test. Plan `91:113`, `325:331:skrubify_improve/ensemble/ensemble2.py` keeps the external test component and learns the labeled component only from outer training.
- Source `147:156:pipelines/ensemble/ensemble2.py` label vocabulary includes all labeled and test categories; plan `116:140`, `334:338:skrubify_improve/ensemble/ensemble2.py` uses outer training plus external test, preserving sorted codes for known categories, -1 for genuinely unseen categories.
- Source `163:166:pipelines/ensemble/ensemble2.py` OHE is full-table; plan `347:352:skrubify_improve/ensemble/ensemble2.py` fits it on the outer training rows. Source RobustScalers were already outer-training-only; their placement/scope remains so (source `196:199`, `303:305`; plan `348:360`).

**Same:** raw target, ID/y removal, exact seed-42 80/20 row membership/order; original feature order in tree; OHE + unfilled retained numeric + engineered order in linear representation; float32 tree/linear before scaling; `pca_0,pca_1,pca_2,row_active_sum` latent selection order. Plan prefix/unpack does not reorder the numeric blocks. Six learners and all arguments match (`224:295` source versus `161:206` plan); inner five folds and seeds 42+fold match (`208:239` source versus `229:248` plan). Float32 OOF and validation accumulation are preserved (`211:212` source versus `231`, `272:277` plan). Source `302:331` versus plan `251:285` preserves RidgeCV logspace(-1,4,30), cv=5; latent scaler; SLSQP squared loss and success fallback; 70/30 meta/convex blend; clipping to outer-training target min/max. Metric is R² and there are no added variants. Test scoring/prediction and submission writes are omitted.

Internal ensemble node is permitted and source-faithful; no outer scored-row leak remains. Runtime succeeds as recorded above.

<a id="file-ensemble-ensemble3-py"></a>

## ensemble/ensemble3.py — ACCEPT

**Verified runtime:** plain skrub `0.6638641291421219`, original `0.6638641291324167`, delta `+9.7052366143657309e-12`; both exit 0. [Plan log](logs/ensemble__ensemble3.py.skrub.txt), [original log](logs/ensemble__ensemble3.py.original.txt).


Original: `pipelines/ensemble/ensemble3.py`. Plan: `skrubify_improve/ensemble/ensemble3.py`.

Source review passes with **no intentional scored-computation change**. The source score is reproduced to about `1e-11`; no leak fix should be invoked to explain a substantial delta.

Source `39:42:pipelines/ensemble/ensemble3.py` splits before every learned operation. Plan `229:245:skrubify_improve/ensemble/ensemble3.py` uses the exact equivalent ShuffleSplit and places numeric pruning and categorical encoders after marked X. Test data affects only test prediction in this source, so plan `225:227` correctly removes its read.

Source `49:67` versus plan `19:30`, `239:244` preserves nonconstant numeric test, original first-copy tuple-key pruning, zero fill, and float32 numeric inputs. Source `69:107` versus plan `247:273` preserves sample-std row stats and PCA/SVD/ICA/GRP/SRP order/arguments/component formula. ICA is mandatory in both, not silently optional. DecompositionBlock densifies any sparse output before creating its named frame. Source `121:160` versus plan `275:301` preserves training-only count maps, unknown=-1 OrdinalEncoder, dense unknown-ignoring OHE, exact tree block order `[numeric,ordinal,frequency,stats,pca,svd,ica,grp,srp]`, dense-linear order `[numeric,stats,pca,svd,ica,grp,srp]`, scaling before OHE concatenation, and final float32 tree/linear conversion.

Seven learners and all arguments match source `180:234` to plan `93:143`. The inner five KFold folds and fixed seed 42 for every member match (`169:170`, `236:259` source versus `170:188` plan), retaining float64 OOF and prediction accumulation. Source `264:320` versus plan `146:219` preserves SLSQP success fallback, intra-tree/intra-linear convex fits, family convex fit, RidgeCV logspace(-2,4,30)/cv=5 over all seven streams, `0.60*hierarchical+0.40*ridge` and clipping to outer-training target bounds. R², raw y, and row order match; there are no new variants or dropped scored features.

No outer-scored-row leak found. Internal ensemble and fitted outer-training representations preserve the original internal design. Runtime succeeds as recorded above.

<a id="file-ensemble-ensemble4-py"></a>

## ensemble/ensemble4.py — ACCEPT

**Verified runtime:** plain skrub `0.6638912393457248`, original `0.6638928093964731`, delta `-1.5700507483007442e-06`; both exit 0. [Plan log](logs/ensemble__ensemble4.py.skrub.txt), [original log](logs/ensemble__ensemble4.py.original.txt).


Original: `pipelines/ensemble/ensemble4.py`. Plan: `skrubify_improve/ensemble/ensemble4.py`.

Source review passes except for the accepted label-vocabulary leak fix. Runtime succeeds as recorded above.

**Leak fix, side by side:** source `192:203:pipelines/ensemble/ensemble4.py` fits LabelEncoder on train+scored-validation+external-test categories. Plan `162:189` and `383:389:skrubify_improve/ensemble/ensemble4.py` fits sorted ordinal codes from outer training+test, and assigns -1 to genuinely unknown values. `missing_codes_` converts OrdinalEncoder's known-missing NaN output to the source LabelEncoder's terminal code, preserving pandas-3 missing handling for known levels. Scored validation vocabulary is excluded while external test reference remains.

**Same:** source `37:66` split, reset index, numeric/categorical dtype test, nonconstant and original tuple-first pruning are plan `331:346`. Source `72:85` versus plan `348`, `390:396` preserves row stats on the **unfilled** retained numeric data and zero fill only for decompositions; sample std and missing-value behavior remain. Source decomp order is PCA/SVD/GRP/SRP/optional ICA (`87:119`), preserved at plan `349:370`, `381`; all arguments and adaptive component formula match. Source `125:137` counts outer training+test, and plan `90:110`, `372:376` preserves that scope, including excluding pandas-3 null keys.

Source `143:184` and plan `113:159`, `377:381` preserve the five-fold OOF target encodings on existing X0/X1/X2/X5 in that order; smoothing=10; **the original global outer-training target mean** retained for each internal encoding fold; sample group std with 0 fallback; all mean columns then all std columns. These internal encodings are fitted once before base-model CV, as original. This is not leakage into the outer scored holdout and must not be changed merely to redesign inner stacking.

Source `186:222` versus plan `390:407` preserves original base-column order, inserted row stats, derived PCA/SVD/GRP/SRP/ICA/frequency/TE block order; linear representation intentionally excludes row stats as source does; OHE plus robust-scaled retained numeric and derived blocks; no new float32 conversion. Tree models consume np.asarray arrays as source `.values` did.

Eight learners and every argument match source `225:312` to plan `192:259`. Source model-major then fold-major loop (`324:344`) matches plan `281:289`; five inner KFold members, seed42, float64 OOF/averaging remain. Source `348:399` versus plan `262:322` preserves Huber delta1.5 SLSQP initialization/bounds/constraint/options maxiter1000/ftol1e-9 and unconditional result.x; Bayesian meta priors1e-4; 65/35 convex/Bayes blend; LinearRegression calibration of blended OOF; clipping to outer-training target bounds. Outer metric is R², raw y, and there are no added variants. Optional test fallback remains in plan `22:28`, `329`, unlike plans that unconditionally read the documented file. Test predictions/submission are omitted.

No outer holdout leak remains as read. No prediction-only library wrapper rewrite is required. Runtime succeeds as recorded above.

## Proposed edits (report only)

For both train3 files, preserve external test vocabulary with the fold-local labeled vocabulary and preserve plain source astype(str) missingness. For train3_sol2 additionally preserve native DMatrix training. No ensemble edits proposed from source inspection. Do not edit the existing files without the requested approval step; the completed native runs confirm the four ensemble ACCEPT verdicts.
