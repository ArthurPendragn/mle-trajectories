# Mercedes-Benz follow-up — readability revision, 2026-12-04

> **Scoring acceptance superseded (2026-12-07):** the restored readable computation below is preserved. `2/ablation_1_sol2.py` and `2/train0_improve1_sol2.py` subsequently required pooled OOF R² instead of mean-fold R². Their hashes/scores below identify the historical versions; see the [scoring repair](../scoring_review_2026_12_07/README.md) for current evidence.

The four recent decompositions have been simplified following the maintainer's
clarification: **prefer representative, readable user code; expose additional
nodes only when that does not require substantial scaffolding.** Some hidden
inner CV and ensemble fitting is acceptable. Plain-skrub correctness remains
the acceptance criterion; Stratum engine issues are tracked separately.

This revision supersedes the earlier requirement to expose every inner fit in
these four files. The preceding [49-file repair batch](APPROVED_REPAIRS.md)
and other pipelines were not changed by this revision.

## Current implementation

- [ablation_1_sol2.py](../2/ablation_1_sol2.py) and
  [train0_improve1_sol2.py](../2/train0_improve1_sol2.py) are restored exactly to
  their versions at `d512f16b9d096951c172f8d86b8182b3fc0541e9`. Those versions
  already contain the approved leakage fixes. Their inner OOF computation stays
  inside `NNLSBlend` / `InnerOOFStack`; ordinary outer preprocessing and model
  nodes remain visible.
- [ensemble5.py](../ensemble/ensemble5.py) and
  [final_solution.py](../ensemble/final_solution.py) again use coherent ensemble
  estimators containing ordinary inner fold loops and meta fitting. Their
  existing `GetXY` helpers and `fit_kwargs` wiring have been restored, supplying
  the same five inner OOF splits and early-stopping evaluation sets as before.
  This retains the familiar project pattern without the elaborate decomposition.
- The ensembles retain the short independent constant-column selectors. Their
  remaining preprocessing, projections, category encoding and outer RobustScaler
  remain recorded operations. Splitting these filters adds little complexity.
- The added `InnerFold`, `SplitTransformer`, `FitOOF`, `FoldPrediction`,
  `FitOnMeta`, and `ModelFeatures` machinery is absent from these four plans.
  The short, pre-existing `GetXY` helpers remain; they are not part of that
  elaborate adapter machinery.

The existing leakage fixes remain intact: outer scored rows do not train blend
weights or meta models, train learned preprocessing, or supply early-stopping
labels. Source inner fold seeds, model parameters, OOF ordering, native XGBoost
training/all-tree prediction, averaging, meta models and clipping are preserved.
In the ensembles, RobustScaler still fits on the outer training rows before
inner CV, matching the existing implementation.

| Plan | Lines before → after simplification | Graph nodes before → after |
| --- | ---: | ---: |
| ablation_1_sol2 | 596 → 570 | 2,220 → 165 |
| train0_improve1_sol2 | 536 → 358 | 558 → 61 |
| ensemble5 | 508 → 462 | 438 → 62 |
| final_solution | 480 → 430 | 441 → 64 |

This removes 300 lines across the four files. The graph counts describe a
readability tradeoff, not a requirement to minimize or maximize nodes.

## Verification

All four plans build with zero check errors. Remaining warnings about internal
fold loops and test-vocabulary reads are intentional. The internal folds use
only the current estimator's outer-training input; they are not duplicate outer
scoring loops.

The ablation and train0 files are byte-for-byte identical to their previously
scored snapshots, so their successful full-data results are reused. The two
ensembles were scored sequentially on plain skrub before restoring `GetXY`.
Their complete recorded preprocessing blocks match the preceding feature-verified
versions by AST comparison. All model/scaler/splitter/native-XGBoost call
configurations also match the pre-decomposition baselines by AST comparison.

After restoring `GetXY`, both plans build with zero check errors. Each restored
helper, ensemble class and `inner`/`pred` graph wiring matches the baseline by
AST comparison. A 20-row probe confirms all five fold indices, evaluation
features/targets and stable prediction-mode keys. Full native-model scoring was
not repeated for this restoration; the ensemble scores below are historical
results from immediately before it.

The preceding paired feature checks covered all five inner folds of one outer
training fold for the ablation and train0 plans, and the complete outer
train/held-out features for both ensembles. Those checks included feature
values, order, dtypes and indexes. This revision does not claim a fresh review
of every other pipeline in the corpus.

Full local input: 3,367 train rows and 842 external test-reference rows. The
same external resource settings were used before and after:
`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`,
`LOKY_MAX_CPU_COUNT=2`. Estimator thread parameters were not changed.

## Scores and tested file identities

Baseline scores refer to the pre-decomposition improved files at commit
`d512f16b9d096951c172f8d86b8182b3fc0541e9`, not the original leaky pipelines.

### 2/ablation_1_sol2.py

```text
Baseline: [0.5643976399077544, 0.564043999058467, 0.5635332612282076, 0.5614459327132579]
Current:  [0.5643976399077544, 0.564043999058467, 0.5635332612282076, 0.5614459327132579]
Maximum absolute delta: 0
Verification: reused successful run of byte-identical file
Current SHA-256: 2a4d515aaabb34dff6e632ee6dcf52a9a17d76f04249ddb63f0f5c65097a71e1
```

### 2/train0_improve1_sol2.py

```text
Baseline: [0.5607156656683905]
Current:  [0.5607156656683905]
Maximum absolute delta: 0
Verification: reused successful run of byte-identical file
Current SHA-256: 554c00393d67fe86c38eee80f907571940743f93bb5575ed091839d12ad9990e
```

### ensemble/ensemble5.py

```text
Baseline: [0.6628267652309372]
Last full run before GetXY restoration: [0.662826765440135]
Maximum absolute delta: 2.0919777021788377e-10
Verification: full-data run before GetXY restoration, exit 0; restoration build/split checked
Full-run SHA-256: 00a026fad43d803002b1431f969202f3e8713ba84a4f51168859233dd2dc0781
Current SHA-256: ddfe67bf0ed14a02727c8e3f907df872ca6a0585b35bf14dfbf0c1672761022b
```

### ensemble/final_solution.py

```text
Baseline: [0.6628267651151327]
Last full run before GetXY restoration: [0.6628267645802343]
Maximum absolute delta: 5.3489845885934528e-10
Verification: full-data run before GetXY restoration, exit 0; restoration build/split checked
Full-run SHA-256: cf4ea9366c3e8087b002d70d1ff487f3b041090a608728cbd7eed0efa98f15a1
Current SHA-256: 84df4e1bbac5f6240006df3fe799b2ab1210272b7f6166c4e79d7fc762b89e79
```

Both ensemble differences are below `6e-10`. Bit-for-bit equality is not
asserted, and the precise origin of these tiny native numerical differences
has not been isolated. These are plain-skrub before/after comparisons, separate
from the documented skrub-versus-Stratum discrepancy.

Input SHA-256:

```text
train.csv: 028e659118ded52113df311c76dc2ccc872d3ffa7733fc24137b2591b1b9e135
test.csv: 03e3c30cf03c9e19121b45a7d049e234bc2100898544b9cbad3dd6705cfe129a
```

To reproduce all scores sequentially, from the repository root:

```bash
cd mercedes-benz-greener-manufacturing
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
export MPLCONFIGDIR=/tmp/mpl-mercedes
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/2/ablation_1_sol2.py
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/2/train0_improve1_sol2.py
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/ensemble/ensemble5.py
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/ensemble/final_solution.py
```

Native verification logs from before the GetXY restoration are in `/tmp/mercedes-readable`;
previous baseline logs are in `/tmp/mercedes-final-four`. These are temporary
diagnostics, not dependencies. No originals under `pipelines/`, raw conversions
under `skrubify/`, or Stratum code were edited.
