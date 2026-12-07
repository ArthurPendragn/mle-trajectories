# Pooled OOF scoring repair — 2026-12-07

The six affected plans now return and rank **pooled OOF R²**, preserving the
original aggregation. All six build and score on plain skrub using the full
local input. All nine candidate prediction vectors (five single plans plus four
ablation variants) were captured once, verified against all 3,367 raw targets and
the exact original outer folds, and scored with sklearn's `r2_score`.

This supersedes earlier acceptance of mean-fold substitution. Earlier execution
records and file hashes remain historical evidence. Existing leakage corrections
are preserved; equality with leaky original scores is not the acceptance test.

## Scope and implementation

[Inventory](inventory.json) classifies every selected original: **6 pooled OOF,
75 single holdouts, 0 outer mean-fold originals**. Each record includes the exact
original metric/split calls, line numbers, source hash and selected plan. KFold
inside target encoders, stacking or blend-weight fitting is not outer scoring.
The selected set is 75 improvements plus six accepted raw fallbacks; converter
attempts are excluded.

The opt-in [`PooledR2Scoring`](../../../../tools/skrubify/scoring.py) scorer captures
predictions through the native serial skrub grid search's test-scoring callback.
Finalization validates the collector against the plan's own splitter and raw
marked target, restores original row positions and calls `r2_score` on the pooled
vector. It updates `cv_results_["mean_test_score"]`, `rank_test_score`,
`best_index_`, `best_score_`, `best_params_` and the sorted `results_` before any
consumer reads them. `fold_r2_`, `mean_fold_r2` and saved predictions provide
separate diagnostics from that same fit. Pooled scores have no fold standard
deviation; `std_test_score` is NaN and the old diagnostic is `std_fold_r2`.

No model is refitted or predicted again for finalization. The evaluator reads
raw targets only after fitting and never passes global target statistics to a
fit. The ordinary DataOps prediction graphs are unchanged. The six script edits
add the scorer import and wrap their existing scoring calls. All other 75
selected files are byte-identical to HEAD. An AST audit strips only the scorer
import and main-guard scoring block and proves that **all 81 computations match
HEAD**, including features/order/dtypes, models, scalers, inner folds, GetXY,
fold/seed helpers, native XGBoost prediction and all leakage corrections.
See [the audit](audit_scope.py.txt), [build results](builds.json) and
[current acceptance ledger](acceptance.json).

The actual plain-skrub score consumer, `skrubify.validate.run_pipeline`, executes
the script and parses its final/variant score lines. Those parsed scores were
checked against the finalized pooled results, including the ablation winner.
Ordinary `make_grid_search(scoring="r2")` remains unchanged for unrelated tasks.
External consumers bypassing these scripts' evaluation blocks must explicitly
honor their pooled aggregation.

## Full-data scores

Both diagnostics below use **identical corrected predictions**. The aggregation
delta is pooled minus mean-fold R². The final column compares pooled corrected
predictions with the original's pooled metric, separating prior leakage repairs
from the aggregation correction. Original preprocessing, scored-fold early
stopping, full-target clipping/shift statistics and weight/meta fits on scored
OOF labels remain corrected inside the training scope; none was restored here.

| Plan under `2/` | Mean-fold diagnostic | Returned pooled R² | Aggregation delta | Original pooled R² | Corrected vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train0_improve0_sol2.py` | 0.562220321673 | 0.554741071173 | -0.007479250501 | 0.557599931367 | -0.002858860194 |
| `train0_improve1_sol2.py` | 0.560715665668 | 0.552811372764 | -0.007904292904 | 0.560319053989 | -0.007507681224 |
| `train0_improve2_sol2.py` | 0.561986065740 | 0.554668752844 | -0.007317312896 | 0.558264034659 | -0.003595281814 |
| `train0_improve3_sol2.py` | 0.563004690786 | 0.555489214214 | -0.007515476572 | 0.557516701580 | -0.002027487365 |
| `train0_improve4_sol2.py` | 0.563542737492 | 0.555850135103 | -0.007692602389 | 0.559693864811 | -0.003843729708 |

The current mean-fold diagnostics equal the saved baselines exactly for
improve0/1/2/4. improve3 differs by about `9.21e-10` across runs; no pipeline
computation changed. Every aggregation delta above is instead computed within
one run using exactly the same predictions, independently of that historical
comparison. Full precision is retained in results.json.

The original scores for improve0/2/3/4 are reused from the saved review records:
source SHA-256, full input hashes, package versions and external thread settings
match. improve1 and the ablation originals were run serially in temporary working
directories; their immutable source files were not edited. Source ablation scores
are printed to five decimal places, so they are retained at that precision.
See [metadata](metadata.json), [follow-up runs](followup.json) and
[complete numerical results](results.json).

### All four ablation variants, ranked by pooled score

| Original variant name | Mean-fold diagnostic | Returned pooled R² | Aggregation delta | Original printed R² |
| --- | ---: | ---: | ---: | ---: |
| Ablation 1 (Without Log Target Transform) | 0.564397639908 | 0.556870867503 | -0.007526772404 | 0.55991 |
| Ablation 2 (Without Row Aggregations & Zero-Variance Filtering) | 0.564043999058 | 0.556308665491 | -0.007735333567 | 0.55974 |
| Baseline (Full Pipeline with Log Transform, Feature Eng, NNLS) | 0.563533261228 | 0.555841590489 | -0.007691670739 | 0.55969 |
| Ablation 3 (Without NNLS Optimization / Uniform Average Blend) | 0.561445932713 | 0.553724469807 | -0.007721462906 | 0.55555 |

The winner and the complete sorted results use pooled scores. The previous
mean-fold baseline list is retained separately in results.json, with the maximum
change in the current mean-fold diagnostics, so aggregation changes cannot be
confused with changes in predictions. The synthetic
ranking-reversal regression separately proves that the helper updates ranks and
best fields when mean-fold and pooled winners differ.

## Validation and reproduction

- Nine aggregation regression tests pass. They include the handoff's equal-fold
  counterexample (`0` mean-fold versus `0.9615384615384616` pooled), unequal folds,
  shuffled/nonconsecutive labels, original row order, constant targets with mixed
  perfect/imperfect folds, undefined singleton R², a single holdout, ranking
  reversal, rejection of overlapping scored folds and unchanged native scoring.
  Fit/predict counts, train/test row identities and training targets are checked;
  finalization performs neither operation. [Test log](regressions.log).
- Six structural builds pass, with existing advisory warnings only. The original
  outer splitter remains `KFold(5, shuffle=True, random_state=42)` in every case;
  scored fold sizes are 674, 674, 673, 673 and 673. No choice or model was added.
- Six full-data plan executions pass **serially**; nine cached prediction vectors
  match `r2_score` exactly after lossless CSV round-trip. Row positions, raw
  targets and every fold id match independently constructed source KFold indices.
  [Run statuses](execution.json), per-plan JSON/logs and `*.csv.gz` artifacts are
  retained beside this report.
- Representative unchanged single holdout `skrubify/2/init_code_3_sol2.py` runs
  successfully and retains its saved native score **0.6518412099257843** exactly.
  The synthetic tests also verify native fold-mean behavior remains unchanged.
- Every original/raw converter artifact matches the [protected hashes](immutable_hashes.json).
  All 75 unaffected selected plans retain their prior acceptance identities; they
  were not all refitted during this scoring repair.

From the repository root:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
export MPLCONFIGDIR=/tmp/mpl-mercedes
.venv/bin/python -m unittest skrubify.test_scoring -v
cd mercedes-benz-greener-manufacturing
# Run one plan at a time; the same command works for each affected filename.
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/2/train0_improve0_sol2.py
# To persist and independently validate the same predictions:
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/scoring_review_2026_12_07/run_check.py.txt \
  "$PWD/mle_star_flash_run_1/skrubify_improve/2/train0_improve0_sol2.py"
```

## Limits and separate engine work

This opt-in evaluator requires native plain-skrub ParamSearch, `n_jobs=1`,
`refit=False`, no training scores, disjoint test folds and uniquely indexed pandas
inputs. It preserves sklearn's default constant/undefined-target R² semantics.
It is not a new skrub API or a general pooled-metric implementation.

Stratum was not retested or changed. Its scorer/runtime interception needs
separate support for this callable collector and result finalization. Older
Stratum mean-fold scores are not current pooled-score evidence. The previously
documented false-branch bug and unexplained ensemble0 numerical discrepancy
remain separate engine findings. No Stratum speedup or all-engine faithfulness
claim is made by this repair.
