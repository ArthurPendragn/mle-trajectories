# Handoff: restore original CV score aggregation

> **Resolved:** the scoring repair and full-data validation are complete. See [current results and acceptance](scoring_review_2026_12_07/README.md). The original handoff below is retained as historical task context; its statements that the fix is unimplemented are superseded.

## Next-agent objective

Fix the remaining scoring-faithfulness discrepancy in the Mercedes-Benz
`mle_star_flash_run_1` task. Some originals report one R² over pooled
out-of-fold predictions, while their improved DataOps versions report the mean
of per-fold R² scores. Preserve each original's aggregation without changing
the corrected model computation, folds, or existing leakage fixes.

**This scoring fix has not been implemented.** The previous claim that every
pipeline was fully faithful was too broad because it treated this aggregation
change as an acceptable adaptation. The user has clarified that faithfulness
means the original computation and scoring, apart from identified leak fixes.

This document was prepared on 2026-12-07. The working tree was clean before
writing it; HEAD was `1505e295b40361c795c01c21a4ef362421b5ce4f`.

## Repository and instructions

Repository: `/home/tim/mle-trajectories`.

Run root: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/`.

- `pipelines/`: immutable agent originals. Never edit them.
- `skrubify/`: immutable raw converter output. Never edit it.
- `skrubify_improve/`: approved corrections; prefer these versions when present.
- The effective task set is **75 improved plans + 6 accepted raw fallbacks = 81**.
  Converter attempt artifacts are excluded.

Follow the repository AGENTS.md. At session start, list `tools/` and read
[the entire DataOps guide](../../../tools/skrub_dataops_summary.md), top to bottom.
Read the [verification skill](../../../.agents/skills/verify-skrubify/SKILL.md)
and [conversion contract](../../../tools/skrubify/prompt.py). Read a tool's README
before using it. Follow the repository's permission rule before investigating
additional, previously unrequested tools.

The user's explicit task requirements override conflicting generic guidance:

1. **Plain skrub must run.** Stratum-only failures do not block this task.
   The user maintains Stratum and wants engine defects handled there rather
   than worked around in pipeline code.
2. **Preserve source semantics except identified leakage corrections.** A
   different score aggregation is not a leakage correction.
3. **Prefer readable, representative user code.** Expose operations when
   straightforward, but internal CV/ensemble work may remain inside an
   estimator. Do not introduce hundreds of lines of `InnerFold`,
   `SplitTransformer`, fit/predict placeholders, or other adapter machinery just
   to expose more timing nodes.
4. **Keep the familiar `GetXY` pattern.** Its removal from ensemble5 and
   final_solution was reversed at the user's request. Do not remove it again as
   incidental cleanup.
5. **Serialize all fitting/scoring checks.** Parallel source review is fine;
   simultaneous model jobs are not. Sub-agents were explicitly requested for
   the preceding review and used for the repairs.

## The unresolved mathematical difference

Original pooled scoring:

```python
oof[validation_rows] = model.predict(X_validation)
# After every outer fold, using one held-out prediction per original row:
score = r2_score(y, oof)
```

Current standard grid-search scoring:

```python
fold_scores = [r2_score(y_valid, predictions) for each_outer_fold]
score = np.mean(fold_scores)
```

R² is nonadditive. Its denominator depends on the mean and variance of the
specific target rows being scored. These quantities differ between individual
folds and the pooled dataset. Weighting fold R² by fold size does not generally
recover pooled R² either.

Minimal regression fixture:

| Fold | y | Predictions | Fold R² |
| --- | --- | --- | ---: |
| 1 | `[0, 2]` | `[1, 1]` | 0 |
| 2 | `[10, 12]` | `[11, 11]` | 0 |

Mean fold R² is 0; pooled R² is `1 - 4/104 = 0.9615384615384616`, with exactly
the same predictions and equally sized folds. **This is not necessarily a tiny
rounding difference.** Statements in the guide, skill, or older reports that
generalize this discrepancy to approximately `1e-9` must not be used to waive
the requirement. Older acceptance records explicitly allowed this adaptation;
that exception has now been rejected by the user.

## Known affected plans

A current AST scan of the selected plans finds these six distinct improved
scripts with outer shuffled five-fold CV. Their exact originals use pooled
OOF scoring; verify the scored path and source again before editing:

| Relative path under `skrubify_improve/` | Particular care |
| --- | --- |
| [2/train0_improve0_sol2.py](2/train0_improve0_sol2.py) | Inner OOF learns SLSQP weights; score separately fitted outer-model predictions. |
| [2/train0_improve1_sol2.py](2/train0_improve1_sol2.py) | Inner OOF trains the positive linear meta learner; preserve its fold-block training order. |
| [2/train0_improve2_sol2.py](2/train0_improve2_sol2.py) | Native DMatrix, target encoding, and inner weight learning were repaired. |
| [2/train0_improve3_sol2.py](2/train0_improve3_sol2.py) | Preserve categorical predicate/order, member seeds, normalized weights and clipping. |
| [2/train0_improve4_sol2.py](2/train0_improve4_sol2.py) | Preserve log/inverse transform, inner NNLS and training-only bounds. |
| [2/ablation_1_sol2.py](2/ablation_1_sol2.py) | Preserve all four named variants and compute the correct aggregation for each. |

Their originals are at `../pipelines/2/<same basename>` relative to this
document. Do not compare a plan with a sibling source.

Some scripts also build **inner** marked DataOps graphs. Do not count those as
additional outer scoring schemes or change them to address the outer metric.
Preserve the other selected scripts' original single-holdout or mean-fold
behavior. Inspect all 81 for aggregation classification rather than assuming
every occurrence of `KFold` denotes outer CV.

## Implementation requirements

Investigate the real installed skrub/evaluation APIs and the repository's
actual score consumer before choosing an implementation. No particular pooled
scoring API has been established; do not invent a keyword or assume
`results_` already contains held-out predictions.

- Pool predictions from the **corrected** per-fold pipeline, preserving raw
  targets, row alignment and exactly the original outer split/seed.
- Preserve global row positions/fold identity used by `held_out_seed`, fold-ID
  columns and model seeds `42 + fold`. Do not accidentally reset those during
  collection or change prediction into transform mode.
- Correct the score actually consumed and used to rank variants, not just an
  extra printed diagnostic while `mean_test_score` still supplies the wrong
  optimization signal. Ablation winners can change under different aggregation.
- Collect genuine held-out predictions, or use proven equivalent global
  evaluation statistics. Do not approximate pooled R² with averaged fold R².
- Keep scoring information separate from fitting. Global target statistics
  used only to evaluate predictions must never reach preprocessing/model fits.
- Do not retrain models redundantly just to obtain two score reports. Prefer
  computing both diagnostics from the same collected held-out predictions.
- Keep ordinary pipeline definitions readable and preserve per-fold DataOps
  learning. Consider an appropriately scoped scoring/evaluation solution rather
  than moving the whole pipeline into a manual opaque runner in every file.
- Do not change shared scoring behavior for unrelated tasks indiscriminately.
  Explain and validate any necessary shared implementation change.

Do **not** restore original leaks to recover an original numerical score.
The originals sometimes learn blend weights or meta learners on the same OOF
labels they score, fit preprocessing on all rows, or stop on scored rows. The
improved plans intentionally fix those problems. Pool the corrected predictions;
their pooled R² may still differ from the original leaky score.

## Completed work to preserve

All 81 selected file hashes matched the saved verification identities when
checked on 2026-12-07. Existing plain-skrub execution records cover the effective
set. This does not resolve the aggregation problem above, and is not a claim
that the latest pipeline versions all passed Stratum.

The most recent fourteen repairs are documented in
[the approved repair record](preexisting_review_2026_12_04/APPROVED_REPAIRS.md),
with final hashes and scores in
[repair_results.json](preexisting_review_2026_12_04/repair_results.json).
All fourteen final files built and scored successfully. The other eight files
in that 22-file review were unchanged and already accepted.

Preserve these repairs:

- Genuine pandas-3 missingness in raw categorical/OHE/group/pair features.
- Exact source LabelEncoder conversion branches: fitting a Python label list
  can stringify missing values, while fitting a Series can retain a separate
  missing label. Helpers preserve known source behavior, assign `-1` to
  genuinely unseen labels, and avoid fixed-width Unicode prefix truncation.
- Legitimate external test vocabulary/count/selection contributions, with
  scored holdout rows excluded. Different statistics can have different
  allowed reference populations; do not blanket-add or blanket-remove test rows.
- Ordinary native XGBoost DMatrix construction and prediction using all
  retained rounds, not QuantileDMatrix or best-iteration truncation.
- Feature order/dtypes, conditional category selection and original edge cases.
- Existing inner OOF leakage fixes, exact early-stopping patience/round limits,
  native prediction paths, target inverses and training-only clipping bounds.

Additional evidence:

- [49-file repair batch](raw_review_2026_12_03/APPROVED_REPAIRS.md).
- [Four-file follow-up and readability reversal](raw_review_2026_12_03/FOLLOWUP_REPAIRS_2026_12_04.md).
- [22-file initial review](preexisting_review_2026_12_04/README.md) and its
  [initial runtime records](preexisting_review_2026_12_04/results.json).
- [Reusable review findings](REVIEW_FINDINGS.md).
- Saved feature probes in
  [preexisting_review_2026_12_04/probes/](preexisting_review_2026_12_04/probes/).
  Their `.py.txt` files are executable Python; the extension prevents pipeline
  discovery from treating them as additional conversions.

Temporary artifacts may still exist in `/tmp/mercedes-review-22`,
`/tmp/mercedes-fix-14`, `/tmp/mercedes-final-four` and `/tmp/mercedes-readable`.
Prefer the persisted evidence; do not depend on temporary directories surviving.

## Validation and completion criteria

1. Record each selected original's actual aggregation and identify all affected
   final plans. Use originals as authority, not old ACCEPT labels.
2. Write a meaningful aggregation regression check using **identical cached or
   synthetic predictions**. Include the two-fold example above, unequal fold
   sizes, shuffled/nontrivial row indices, constant targets and a single holdout.
   Match the source/sklearn behavior for undefined or constant-target R².
3. Run the corrected affected plans on the full local data, serially. Capture
   held-out predictions once and show that the returned pooled score equals
   `r2_score` on their correctly assembled raw targets/predictions.
4. For the ablation, validate all four named variants and pooled-score ranking.
   For unaffected scoring, include a representative single-holdout regression
   and any shared-evaluation behavior the implementation changes.
5. Verify folds, fit counts, model/scaler arguments, feature order, row identity,
   prediction paths and leakage corrections remain unchanged. Preserve source
   and raw converter files. Add no new variants.
6. Explain score deltas by separating aggregation changes from changes in
   predictions due to prior leakage corrections. The current recorded mean-fold
   scores are baselines, not the desired pooled-score answers.
7. Update the acceptance ledgers and misleading aggregation documentation.
   Mark earlier claims that silently accepted mean-fold substitution as
   superseded; retain historical execution evidence and its file identities.
8. State exactly what was tested and what remains open. Do not declare the task
   fully faithful while an unauthorized metric-aggregation substitution remains.

Environment: repository `.venv/bin/python`, Python 3.14; local input has 3,367
labeled rows and 842 external test-reference rows. Scripts read `./input` from
the dataset directory. Prior comparisons used these external resource settings,
without changing estimator thread arguments:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
export MPLCONFIGDIR=/tmp/mpl-mercedes
cd /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/2/train0_improve0_sol2.py
```

Installed versions/input hashes are retained in
[metadata.json](preexisting_review_2026_12_04/metadata.json); verify the current
environment and hashes before reusing numerical evidence. Source scores from
unchanged files/data can be reused instead of rerunning expensive originals.

## Separate Stratum status

The [false `if_else` branch-routing bug](raw_review_2026_12_03/stratum_false_branch.md)
has a diagnosis and standalone reproducer. The
[ensemble0 numerical discrepancy](raw_review_2026_12_03/stratum_numerical_discrepancy.md)
is documented but **its cause remains unexplained**. Latest repairs were not
all retested under Stratum. Do not claim every Stratum issue is diagnosed or
fixed. Stratum investigation is separate from this scoring repair unless the
user expands the task.
