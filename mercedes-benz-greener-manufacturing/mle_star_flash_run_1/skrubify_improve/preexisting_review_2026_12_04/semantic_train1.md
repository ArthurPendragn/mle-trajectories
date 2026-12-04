> **Historical source review:** the findings below have now been repaired. See [the approved repairs and current validation](APPROVED_REPAIRS.md). Code line references and verdicts here apply to the pre-repair hashes in results.json.

> Semantic sub-review. Final runtime results and verdicts are in [the combined review](README.md). References below are relative to the run root.

# Read-only semantic review: seven improved Mercedes pipelines

All paths below are relative to `/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/`. Each original and improved file was read in full. No pipeline, original, or skill was edited. No predictor, encoder, projection, or clustering model was fitted. Plain-skrub and original execution results are now recorded per file; Stratum was neither run nor used as a gate, following the user's override. Existing split/ensemble wrappers and data-discovered feature loops are not rejected for their form.

**Semantic verdict: REJECT for all seven.** Six have one shared null-handling mismatch; `train2_improve1_sol2.py` additionally deletes the legitimate test reference from scored feature engineering. The six otherwise appear faithful after accepted leakage fixes. Matching scores on the available null-free inputs cannot excuse the null mismatch.

## Shared evidence: added categorical imputation changes source semantics

The installed pandas is **3.0.2**. A pure-pandas probe is saved as `/tmp/mercedes-review-22/train1_pandas_probe.py`, with output in `train1_pandas_probe.txt`. A CSV categorical column `['a', NaN, 'z']` becomes:

```text
source astype(str):                  ['a', NaN, 'z']
plan astype(str).fillna('nan'):       ['a', 'nan', 'z']
source value_counts(normalize=True): {'a': 0.5, 'z': 0.5}
plan value_counts(normalize=True):   {'a': 1/3, 'nan': 1/3, 'z': 1/3}
source pair interactions:            ['a_a', NaN, NaN]
plan pair interactions:              ['a_a', 'nan_b', 'z_nan']
```

This changes missing-category treatment, category vocabularies, frequency normalization, and interactions where those features exist. Even the base pipeline changes CatBoost's actual missing values into an accepted string category. It is an added imputation, not the exclusion of scored rows from a fit. The plan comments about preserving historical stringification do not match the executable original in the installed environment. The available `input/train.csv` (3367 rows) and `input/test.csv` (842 rows) have zero nulls in all eight categorical columns, explaining why a score can miss this defect.

**Actionable fix, after approval:** reproduce each original's actual `astype(str)` semantics without the added `.fillna('nan')`; make any replacement label encoder preserve the original's treatment of a genuine missing label. Do not remove the required per-fold learning or legitimate test reference while doing so. In particular, simply removing the fill and leaving an integer `OrdinalEncoder` with its default NaN missing code may require an encoder adjustment; preserve the source behavior rather than adding another blanket fill.

<a id="file-2-train1_sol2-py"></a>

## 2/train1_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6567492885181495`, original `0.6594881306059024`, delta `-0.0027388420877528796`; both exit 0. [Plan log](logs/2__train1_sol2.py.skrub.txt), [original log](logs/2__train1_sol2.py.original.txt).


Original: `pipelines/2/train1_sol2.py`; plan: `skrubify_improve/2/train1_sol2.py`.

**Defect — added categorical fill.** Original `32:34:pipelines/2/train1_sol2.py` uses `X_cb[col] = X_cb[col].astype(str)`, and its label source is `53:60:pipelines/2/train1_sol2.py`, `X[col].astype(str)` / test equivalent. Plan `110:115:skrubify_improve/2/train1_sol2.py` constructs `cat_missing = ...dict.fromkeys(..., 'nan')` then `X_cb = X.astype(cat_dtypes).fillna(cat_missing)`; test vocabulary at `121:122` also adds `.fillna('nan')`. See shared probe above.

**Accepted leakage fixes, side by side:**

- Label vocabulary: source `50:60:pipelines/2/train1_sol2.py` fits `LabelEncoder` on all training rows union test strings before splitting; plan `15:38` and `117:127:skrubify_improve/2/train1_sol2.py` learns sorted codes on the outer training rows union the same test strings, with `-1` for an outer holdout-only category.
- Stopping: source `76:88` and `106:112:pipelines/2/train1_sol2.py` uses the scored validation set with 50-round patience. Plan `51:68`, `139:159`, `163:184:skrubify_improve/2/train1_sol2.py` splits only outer training rows 80/20, seed 42, then sends their eval pieces to both boosters with the same patience and iteration budgets.

**Preserved:** source 80/20 `train_test_split`, seed 42 (`67:72`) becomes identical `ShuffleSplit(n_splits=1, test_size=.2, random_state=42)` (`101:105`); raw target and original `ID,y` exclusion; original feature order restored by `reindex(columns=X.columns)` (`129:133`). CatBoost's 1200/.02/depth4/L2=5/subsample=.8/RMSE/seed42 and XGBoost's 1500/.008/depth3/subsample=.75/colsample=.7/alpha2/lambda5/hist/RMSE/seed42 match (`144:184`). The XGB subclass preserves native `DMatrix` and all retained trees (`76:84`), avoiding sklearn's best-iteration prediction change. Equal-weight blend and R² match source `115:121` and plan `87:90,187:199`. Only test predictions/submission are dropped; test vocabulary remains. No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train1_improve0_sol2-py"></a>

## 2/train1_improve0_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6589816051876786`, original `0.6601930166744177`, delta `-0.001211411486739089`; both exit 0. [Plan log](logs/2__train1_improve0_sol2.py.skrub.txt), [original log](logs/2__train1_improve0_sol2.py.original.txt).


Original: `pipelines/2/train1_improve0_sol2.py`; plan: `skrubify_improve/2/train1_improve0_sol2.py`.

**Defect — added categorical fill.** Source `117:119` only does `astype(str)` and label encoding `140:150:pipelines/2/train1_improve0_sol2.py` uses the same cast. Plan `152:154:skrubify_improve/2/train1_improve0_sol2.py` does `strings = categoricals.astype(str).fillna('nan')`; test strings at `187:188` do likewise. This changes categorical null semantics independently of the legitimate fit-scope changes.

**Accepted leakage fixes, side by side:**

- Source `41:85:pipelines/2/train1_improve0_sol2.py` fits PCA, TruncatedSVD, FastICA and GaussianRandomProjection on the full training table before the scored split. Plan `147:179:skrubify_improve/2/train1_improve0_sol2.py` fits each on the outer fold's training numeric block. Cap `min(6, numeric_width)`, skip widths <2, PCA/SVD/GRP seed 42, and ICA seed42/max_iter500/tol1e-3 plus skip-on-error are retained by `AdaptiveDecomposition` (`14:45`).
- Source all-train-plus-test label fit `140:150` becomes outer-train-plus-test in plan `48:84,184:193`.
- Source stopping on scored rows `171:183,201:207` becomes inner training-only 80/20 stopping `198:246`, with both original round budgets/patience retained.

**Preserved:** original numeric cleanup is scoped to the decomposition input, raw CatBoost numeric values remain raw; base feature order then `pca_*`, `svd_*`, `ica_*`, `grp_*` remains source order (`95:112,128:129,156:157` versus plan `157:196`). Plan has separate stateful decomposition nodes, avoiding an opaque combined feature block. Common models and exact 50/50 raw prediction blend/R² match source `171:216` and plan `201:260`; native DMatrix/all-tree XGB prediction preserved (`112:120`). Split/target/row semantics match (`139:145`). Test supplies only the legitimate vocabulary for the scored path. No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train1_improve1_sol2-py"></a>

## 2/train1_improve1_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6574344972442718`, original `0.6587165010137918`, delta `-0.0012820037695199238`; both exit 0. [Plan log](logs/2__train1_improve1_sol2.py.skrub.txt), [original log](logs/2__train1_improve1_sol2.py.original.txt).


Original: `pipelines/2/train1_improve1_sol2.py`; plan: `skrubify_improve/2/train1_improve1_sol2.py`.

**Defect — added categorical fill affects learned statistics as well as native categoricals.** Original frequencies `59:63` use `astype(str).value_counts(normalize=True)`; group keys `95:107` use plain `astype(str)`; native categorical formatting `118:120:pipelines/2/train1_improve1_sol2.py` also only casts. Plan `204:206:skrubify_improve/2/train1_improve1_sol2.py` fills both train/test string inputs with `'nan'`, and selected group keys do the same at `228:232`. This adds a counted/mapped missing group that source pandas 3 excludes; it changes denominators and group aggregates, as demonstrated above.

**Accepted leakage fixes, side by side:**

- Source reference `39:42` includes all train plus test; source frequency `59:63`, key-category selection `92:93`, and group mean/std `95:107:pipelines/2/train1_improve1_sol2.py` therefore see the scored rows. Plan `23:103,209:251:skrubify_improve/2/train1_improve1_sol2.py` fits frequency, raw `<100` first-four category selection, separate group means and standard deviations on outer training rows plus test, preserving the test contribution while excluding the scored holdout. Std uses pandas sample std and fills singleton NA with zero as source does. Unseen mappings are zero-filled, matching source fill behavior.
- Source full-table label vocabulary `136:146` becomes fold-plus-test `106:142,267:274` in the plan.
- Source scored-row stopping `162:174,192:198` becomes matching inner training-only stopping in plan `282:330`.

**Preserved:** first four numeric columns; category-major/numeric-major, mean/std adjacent order explicitly restored in plan `252:261`; engineered order frequencies, seven row stats, groups agrees with source `65:76,113:115`; float32 derived stats retained; row stats emitted only when numeric width >1 (`215:224`). Raw feature order is preserved (`263:279`). Original common model arguments, DMatrix/all-tree prediction (`168:176`), 50/50 blend and R² are unchanged (`290:343`). Exact outer split and raw target at `191:196`. No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train1_improve2_sol2-py"></a>

## 2/train1_improve2_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6560924967523893`, original `0.6602550432398859`, delta `-0.0041625464874965878`; both exit 0. [Plan log](logs/2__train1_improve2_sol2.py.skrub.txt), [original log](logs/2__train1_improve2_sol2.py.original.txt).


Original: `pipelines/2/train1_improve2_sol2.py`; plan: `skrubify_improve/2/train1_improve2_sol2.py`.

**Defect — added categorical fill.** Source `54:57,123:126,142:152:pipelines/2/train1_improve2_sol2.py` uses plain `astype(str)` for one-hot, CatBoost and label coding. Plan `191:193:skrubify_improve/2/train1_improve2_sol2.py` creates `categorical_strings = categorical.astype(str).fillna('nan')`, used by all three; test coding also adds the fill at `244`. This changes OHE levels/order and native/null/label semantics beyond excluding validation from a fit.

**Accepted leakage fixes, side by side:**

- Source full-train medians/scaler/OHE at `43:57` become fold-fitted median imputer with empty-column-zero preservation, MinMaxScaler `(0,1)` and dense unknown-ignoring OHE at plan `195:206`.
- Source full-train SVD/NMF/KMeans fits `75:112:pipelines/2/train1_improve2_sol2.py` become distinct fold-fitted nodes in plan `212:233`, preserving SVD cap6, NMF cap4/init nndsvda/max_iter400/seed42, lower clipping only for NMF, and cluster granularities `[4,8,16]`, `actual_k=min(k,n_rows)`, batch1024/max_iter100/seed42+actual_k/n_init auto. Native fit_transform values and transform path are kept by `15:66`.
- Source full-train-plus-test LabelEncoder `142:152` becomes fold-plus-test `69:105,238:249`.
- Source scored-row stopping `168:180,198:204` becomes inner train-only stopping at plan `257:305` with retained budgets/patience.

**Preserved:** numeric block then categorical OHE ordering in the latent matrix, raw feature order, geometry order SVD/NMF/k4 distances+min/k8+min/k16+min (`208:255`); named discovered features and float64 model inputs retained; original XGB-only numeric coercion/fill0 kept. Original common model args, native DMatrix/all-tree prediction (`133:142`), 50/50 blend/R² and exact outer split match (`179:184,265:318`). No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train1_improve3_sol2-py"></a>

## 2/train1_improve3_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6545825214343949`, original `0.6564389018107304`, delta `-0.0018563803763355091`; both exit 0. [Plan log](logs/2__train1_improve3_sol2.py.skrub.txt), [original log](logs/2__train1_improve3_sol2.py.original.txt).


Original: `pipelines/2/train1_improve3_sol2.py`; plan: `skrubify_improve/2/train1_improve3_sol2.py`.

**Defect — added categorical fill changes pairwise interactions and frequencies.** Source `56:69:pipelines/2/train1_improve3_sol2.py` does `astype(str)` before counts and pair concatenation; CatBoost casting at `114:116` is likewise plain. Plan `202:209:skrubify_improve/2/train1_improve3_sol2.py` applies `.fillna('nan')` before both learned frequency and pair keys, and test key handling `249:255` adds the same fill. In pandas 3 a missing source pair stays missing, whereas this plan creates concrete values such as `'nan_b'`. The plan's raw group aggregates correctly use unstringified categorical keys (`218:234`); that does not undo the mismatch in the other features.

**Accepted leakage fixes, side by side:**

- Source frequency fit on full train `56:60` becomes only outer training rows in plan `13:23,207:208`; test must not contribute here and correctly does not.
- Source full-train groupby mean/std `74:99` becomes outer-train-only per-pair `GroupStatistics` at plan `41:55,135:161,218:234`. Pandas raw-key groupby semantics, singleton std fill0, raw mean/diff/ratio, `abs(mean)+1e-6`, and category-major order are preserved; lookups cannot fan out rows.
- Source label vocabulary for original and interaction categoricals on full-train-plus-test `132:142` becomes fold-plus-test `246:261`.
- Source scored-row stopping `160:172,190:196` becomes inner training-only stopping at plan `270:318`, retaining both budgets and patience.

**Preserved:** raw base, four row stats, categorical frequencies, first-five pair combinations, first-three category × first-six numeric group blocks in original order (`44:99` versus plan `192:237`); schema-discovered interaction loops are legitimate. Original raw numeric stats, no unsolicited float32 cast, XGB-only final fill0; original common model args, DMatrix/all-tree prediction (`120:129`), 50/50 blend/R², raw target and exact 80/20 rows (`176:182,278:331`). No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train1_improve4_sol2-py"></a>

## 2/train1_improve4_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6533403988291333`, original `0.6559633163838208`, delta `-0.002622917554687465`; both exit 0. [Plan log](logs/2__train1_improve4_sol2.py.skrub.txt), [original log](logs/2__train1_improve4_sol2.py.original.txt).


Original: `pipelines/2/train1_improve4_sol2.py`; plan: `skrubify_improve/2/train1_improve4_sol2.py`.

**Defect — added categorical fill on model/vocabulary branches.** Source `159:161` and `177:189:pipelines/2/train1_improve4_sol2.py` only uses `astype(str)`; plan `351,357:skrubify_improve/2/train1_improve4_sol2.py` adds `.fillna('nan')` for both model and test-label strings. The frequency/group branches correctly preserve raw categories; this defect concerns CatBoost input and label vocabularies, not those raw statistical branches.

**Accepted leakage fixes, side by side:**

- Source full-train-plus-test reference `40:45` feeds frequency/rank `49:55`, variance-ranked top8/top5 numeric selection `68:72,124:128`, group median/min/max/IQR `74:111`, and numeric percentile rank `114:121:pipelines/2/train1_improve4_sol2.py`. Plan `23:162,290:347:skrubify_improve/2/train1_improve4_sol2.py` learns all these from outer-train-plus-test and freezes selections/mappings per fold. Quantiles and `rank(pct=True,method='average')` formulas match; holdout-only numeric values become missing mappings instead of being ranked into training reference.
- Source all-train-plus-test label vocabulary `177:189` becomes fold-plus-test `182:218,355:362`.
- Source scored-row stopping `205:217,235:241` becomes inner training-only stopping `370:416`, with retained 1200/1500 budgets and 50-round patience.

**Preserved:** raw-category null exclusion for frequency and group aggregates; frequency and frequency-rank adjacency; category-major top-numeric group order median/min/max/IQR/diff/ratio; float32 group values before relational math; `1e-5` numerators/denominators; qrank order then first-five-variance pair interactions; original feature order (`109:179,296:368`). The pair/group loops use dynamically selected columns; they are not automatic structural rejection under the user override. Common model args match (`376:408`), XGB native `DMatrix` plus explicit all-retained-round prediction (`244:264`) keeps source behavior, final equal blend and raw R² match (`267:270,419:429`). Exact holdout/raw y at `280:285`. No remaining outer-score leak found.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

<a id="file-2-train2_improve1_sol2-py"></a>

## 2/train2_improve1_sol2.py — REJECT

**Verified runtime:** plain skrub `0.6581155141969232`, original `0.6602168062099822`, delta `-0.0021012920130590862`; both exit 0. [Plan log](logs/2__train2_improve1_sol2.py.skrub.txt), [original log](logs/2__train2_improve1_sol2.py.original.txt).


Original: `pipelines/2/train2_improve1_sol2.py`; plan: `skrubify_improve/2/train2_improve1_sol2.py`.

**Defect 1 — legitimate test reference removed from scored computation.** Source `40:50:pipelines/2/train2_improve1_sol2.py` uses `df_all = pd.concat([X, X_test], ...)` then frequency/count lookups on that reference; `53:58` uses the same reference for pair frequencies; `62` uses its cardinality to choose the first four nonconstant categorical keys; `158:164` fits LabelEncoder on train plus test categories. Plan `169:182:skrubify_improve/2/train2_improve1_sol2.py` drops the test read while claiming it is not part of validation, and `185:207,271:280` learns these steps from the outer training rows alone. This is not a one-to-one leakage fix: excluding the scored holdout is correct, excluding the separate test reference that the original uses is a second, unauthorized computational change. The other six reviewed plans correctly retain this distinction.

**Actionable fix:** read test.csv as a recorded input; use outer-training-plus-test for frequency/count/pair maps, the raw nonconstant-category selector, and label vocabulary. Keep group mean/std values, median imputation, scaler, OHE and SVD fit on outer training only, because the source uses only training rows for those statistics. Group key *selection* must see train-plus-test while group value estimation must not.

**Defect 2 — added categorical fill.** Source frequency/count/pairs `46:58`, group key cast `68,79`, OHE cast `109`, native CatBoost `140:142`, label cast `161:166:pipelines/2/train2_improve1_sol2.py` are all plain `astype(str)`. Plan `185:skrubify_improve/2/train2_improve1_sol2.py` fills categorical nulls with literal `'nan'` for frequency, count, pair, OHE and model coding; group keys at `66,77` independently add this fill. Thus null grouping/counting and pair propagation change too.

**Additional source-operation discrepancy (schema edge case):** source `122:124` always constructs and fits `TruncatedSVD`, including encoded width 1 (`n_components=1`); plan `89:109` bypasses SVD entirely at width 1 and emits raw input under a latent name. Source sklearn SVD requires at least two input features, so the plan invents success on that schema and removes the operation. Current data has many features; this does not explain its score, but should not be presented as a faithful translation of that branch. Keep the original operation/behavior unless a separately approved robustness change is intended.

**Accepted leakage fixes, side by side:**

- Source group means/std estimated on full training table `67:85` become per-fold training-only estimates `54:80,203:209` (aside from the incorrectly changed selector scope and null cast described above). Group output order mean/std/diff/ratio is correctly reconstructed, and original values and learned stats are cast float32 before diff/ratio (`211:250`).
- Full-training median/scaler/OHE/SVD `96:124` become fold-trained nodes `252:265`, retaining median then zero for empty columns, MinMax `(0,1)`, dense unknown-ignoring OHE, SVD cap5/seed42.
- Source scored-row stopping `182:194,212:218` becomes inner training-only stopping `288:337`, keeping budgets/patience.

**Preserved:** original base feature order; engineered frequency/count adjacency, pair frequency order, group order, final latent block (`187:267`); original raw target and exact 80/20 seed42 outer holdout (`173:178`); common model args/native DMatrix and all-retained-tree prediction (`135:143,294:337`); 50/50 blend and R² (`159:162,341:351`). Test prediction/submission may be dropped, but test reference cannot. No remaining outer-score leak found; the rejection is faithfulness, not a remaining leak.

Null-only score effect on current input: none; all categorical columns are null-free. Runtime success does not clear the null edge semantics.

Runtime succeeds as recorded above; the cited source mismatches still block acceptance.

## Proposed edits and score interpretation

After approval: fix the seven categorical null-handling changes, restore train2's required test-reference contributions while preserving the original per-step scopes, and retain the original one-column SVD behavior if that schema branch is being covered. Do not rewrite the existing inner splits or discovered feature loops solely for style.

All seven original scripts early-stop both models on their scored holdout; therefore their original score is optimistic and need not equal a correct leakage-free plan. Several additionally fit unsupervised preprocessing on the full training table. A score delta is permitted for the specific scope fixes documented above, but cannot validate the added imputation or deleted test reference. The sub-agent performed source inspection without fitting; the completed parent runtime evidence supplies the executable-baseline check.
