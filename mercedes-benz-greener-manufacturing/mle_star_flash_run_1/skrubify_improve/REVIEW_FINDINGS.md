# Skrubify review findings: common defects and possible fixes

These notes collect findings from the Mercedes-Benz pipeline review and fixes.
They are intended for reviewing other skrubified pipelines as well. The linked
files are concrete examples; the snippets below illustrate individual patterns,
not complete runnable pipelines.

Read the [DataOps guide](../../../tools/skrub_dataops_summary.md), the
[conversion contract](../../../tools/skrubify/prompt.py), and the
[verification skill](../../../.agents/skills/verify-skrubify/SKILL.md) before a
review. This document supplements those instructions.

**Maintainer clarification, 2026-12-04:** prefer readable, representative user
code. Expose operations when this is straightforward; hidden inner ensemble/CV
work is acceptable when exposing it requires substantial adapter machinery.
Plain-skrub correctness is the acceptance requirement for this task; Stratum
failures and score differences are separate engine findings.

## 1. What a successful review must establish

Check four properties independently:

1. **Faithfulness:** the scored computation matches the original, apart from
   explicitly identified leakage fixes and omitted output-only work.
2. **Leakage:** every learned statistic and feature selection has the correct
   training scope; the scored rows do not influence fitting or early stopping.
3. **Graph visibility and readability:** expose independent operations where
   ordinary recorded code suffices. Keep complex inner CV inside an estimator
   when unrolling it would make the pipeline unnatural or substantially longer.
4. **Engine compatibility:** record Stratum behavior separately from plain-skrub
   acceptance, following the maintainer's clarification above.

A plan can have the correct score while hiding substantial work in one node.
A plan can build and still fail at scoring. Matching a previous rewrite proves
that a refactor preserved that rewrite; comparing with the original is a
separate check.

Keep originals under `pipelines/` and converter outputs under `skrubify/`
unchanged. Apply approved corrections under `skrubify_improve/`.

## 2. Issues found and fixes applied

| Example | Issue | Fix applied |
| --- | --- | --- |
| [ensemble5.py](ensemble/ensemble5.py) | Pandas expanded tuple-valued `DataFrame.apply` results, breaking duplicate-column detection. | Added `result_type="reduce"` to produce one tuple signature per column. |
| [ablation_1_sol2.py](2/ablation_1_sol2.py) | Added `thread_count=2` / `n_jobs=2` settings changed the original execution configuration. | Removed the added estimator thread limits. |
| [train0_improve2_sol2.py](2/train0_improve2_sol2.py), [train0_improve3_sol2.py](2/train0_improve3_sol2.py), [train0_improve4_sol2.py](2/train0_improve4_sol2.py) | An `InnerFoldBundle` and multi-fold model wrappers hid preprocessing and fitting inside coarse nodes. | Unrolled the fixed inner folds into separate split, preprocessing and model nodes. |
| [train1_improve1_sol2.py](2/train1_improve1_sol2.py) | `GroupMeanStd` fused independent mean and standard-deviation fits. | Introduced separate `GroupMean` and `GroupStd` nodes and recorded column interleaving. |
| [train1_improve1_sol2.py](2/train1_improve1_sol2.py) | Grouping-column eligibility omitted test rows and was recomputed on scored rows. | Added `GroupCategorySelector`, fitted on raw outer-training plus test categories, with columns frozen for prediction. |
| [train2_improve1_sol2.py](2/train2_improve1_sol2.py) | Deferred `assemble_group_features` hid casts, differences, ratios and layout. | Replaced the helper with recorded arithmetic, selection, naming, concatenation and ordering. |

The explanations below describe both the defects and the traps encountered while
implementing their fixes.

## 3. Opaque wrappers and deferred feature engineering

### What to look for

- `fit_transform` methods that loop over folds and build many feature matrices.
- A wrapper that fits encoders, decompositions, scalers and models together.
- A deferred function that performs several ordinary pandas or NumPy operations.
- Comments claiming that an engine limitation requires hiding the entire block.
- A class with a trivial `fit` and substantial stateless feature engineering in
  `transform`.

Inspect the graph with `pred.skb.describe_steps()`. A single
`Call 'assemble_group_features'` does not expose its subtraction, absolute value,
addition, division or column assembly for measurement.

### Possible solutions

Build the graph in ordinary Python, with each operation acting on DataOps. A
helper that **constructs** several recorded nodes is different from a helper
wrapped in `skrub.deferred`, whose entire body executes inside one node.

Keep genuinely learned operations in small estimators. Wrappers can adapt one
model's API or retain a coherent ensemble with its inner CV. A fold loop inside
such an estimator is not by itself a defect. Avoid splitting it into transformers
that pass train/validation bundles, empty placeholders, and mode-dependent
outputs solely to expose additional timing nodes. Learning one statistic does
not justify moving unrelated, easily recorded row-wise calculations into the
same estimator.

For example, after preparing equally named and indexed `float32` frames:

```python
diffs = original_values - means
ratios = original_values / (means.abs() + 1e-5)
```

These are separate recorded operations. Preserve the original placement of casts,
fills, constants and inverses: changing their order can change floating-point
results or missing-value behavior.

The contract has a limited exception for named features generated from
data-discovered columns. Check that exception literally; it is not permission
to hide an arbitrary feature-engineering function. Try recorded ordering and
selection first.

## 4. Fused independent aggregations

### What to look for

A transformer learns several independent statistics, such as a grouped mean and
grouped standard deviation, and exposes them as one node.

`GroupMeanStd` reproduced the feature values, but its combined timing could not
attribute the two aggregations separately. Preserving interleaved output columns
was not a reason to fuse their fits.

### Possible solution

Use separate fitted estimator instances. Shared implementation is fine when each
instance learns exactly one statistic; the current `GroupMean` and `GroupStd`
classes share a base implementation this way.

Assemble their outputs with recorded operations. Preserve the original order,
such as `mean, std` per pair or `mean, std, diff, ratio` per pair. Concatenating
all means before all standard deviations changes feature order unless followed
by an explicit reorder.

For equally ordered feature blocks, this records an interleaved column order:

```python
blocks = [mean_features, std_features, diff_features, ratio_features]
column_blocks = skrub.deferred(tuple)([block.columns for block in blocks])
order = column_blocks.skb.apply_func(np.column_stack).ravel()
features = skrub.deferred(pd.concat)(blocks, axis=1).reindex(columns=order)
```

The comprehension iterates over a fixed list of graph blocks, not over feature
values. Each data operation remains visible.

## 5. Feature selection is learned state too

### What to look for

- `nunique`, variance, frequency or missingness thresholds computed afresh on the
  rows presented at prediction.
- Different row scopes for selecting columns and fitting their statistics.
- Counting after string conversion when the source counts raw values.
- Dropping the source's test-table contribution without examining its role.

In `train1_improve1_sol2.py`, the original selected the first four categorical
columns with fewer than 100 levels in training plus test. The rewrite counted
only the current rows and could select a different set during prediction.

Two counterexamples make the problem visible:

- **99 training levels + one new test level:** the combined count is 100, so
  the column must be excluded. Counting training rows alone includes it.
- **100 training levels + five held-out levels:** recomputing on held-out rows
  can include a column excluded during fitting, displacing another column.

On the actual Mercedes-Benz split, both versions happened to select
`X0, X1, X2, X3`. That coincidence did not make the selection logic faithful.

### Possible solution

Fit a selector on the correct rows and save the selected column list. Its
`transform` only selects that saved list. The implemented selector uses:

```python
# Inside fit, on RAW categorical values:
combined = pd.concat([X, test_values.reindex(columns=X.columns)], ignore_index=True)
cardinalities = combined.nunique()
self.columns_ = cardinalities[cardinalities < 100].index[:4].tolist()

# Inside transform:
return X.loc[:, self.columns_]
```

Here `X` contains only outer-training rows. The scored hold-out never contributes
to the count. Counting raw values matters: `nunique()` normally excludes missing
values, whereas replacing them with the string `"nan"` can add a level and cross
the threshold.

Distinguish a test table used for scored features or vocabulary from test-only
prediction and submission work. Preserve legitimate source contributions when
fixing leakage; do not mechanically delete every `test.csv` read.

## 6. Inner folds, OOF predictions and early stopping

### What to look for

- Inner preprocessing fitted once on all outer-training rows instead of being
  refitted per inner fold.
- Blend weights learned from the scored outer predictions and targets.
- A refactor that averages inner models at scoring time when the original uses
  separately fitted outer models.
- Early stopping deleted, moved to a different split, or still using scored rows.

### Possible solution

Use a normal internal fold loop when that is the clearest faithful expression.
Keep an existing, readable `GetXY` + `fit_kwargs` pattern when it already
expresses the splits clearly; accepting hidden inner CV does not require
removing that familiar pattern.
Unroll fixed inner folds at graph construction only when it stays simple and
readable. `InnerFold`, `SplitTransformer` and `FitOOF` in earlier repairs are
one possible implementation, not a required pattern or a template to copy
automatically. Do not add hundreds of lines of adapter code just to expose a
few more operations. The four later repairs were simplified on this basis;
see the [current follow-up record](raw_review_2026_12_03/FOLLOWUP_REPAIRS_2026_12_04.md).

Their inner OOF predictions learn blend weights on outer-training rows. The
existing outer models still produce the predictions that are scored. Replacing
that path with an average of inner models would change the pipeline.

Preserve the exact splitter, row order, seeds, training subsets, feature order,
round limits and patience. Preserve a legitimate existing inner stopping set.
When the source early-stops on the scored outer hold-out, carve an evaluation
set from training rows with `GetXY` and pass it through model `fit_kwargs`.
Deleting early stopping changes the model and is not a leakage fix.

The [Titanic ensemble3 reference](../../../titanic/mle_star_flash_run_1/skrubify/ensemble/ensemble3.py)
illustrates explicit inner-fold nodes. Adapt its mechanics to the source's
prediction path; its inference behavior is not a universal template.

## 7. Fit-only branches must survive prediction on stratum

### What to look for

Skrub can skip dependencies needed only during fitting; stratum may evaluate
them during scoring. A branch returning `None` for a frame can therefore fail
later at `frame[columns]`, `.index`, a cast or arithmetic.

Bare prediction arrays also lose the row labels needed for OOF alignment.

### Possible solutions

- Return a compatible frame from a splitter's prediction branch when downstream
  operations require a frame.
- For an entirely fit-only inner branch, empty frames and empty targets can
  propagate safely. Preserve column metadata and avoid invoking sklearn
  transformers on zero-row inputs when they reject them.
- Keep dictionary keys consistent between `fit_transform` and `transform`.
- Reattach validation-row indexes to predictions before concatenating and
  reindexing OOF results.
- Check that prediction placeholders are ignored by fitted weight transformers
  and never enter the final scored prediction.

Returning `None` is only safe if no executed downstream operation consumes it.
Test the complete scoring path on both engines.

## 8. NumPy containers and duplicate column names across engines

### What to look for

- Recorded Python-list addition interpreted as numerical array addition.
- A multi-input NumPy call receiving incorrectly grouped dependencies.
- Broadcasting errors between column-name arrays of different lengths.
- Duplicate intermediate column names that a pandas operation permits but a
  polars-backed operation cannot represent.

During the fixes, direct list concatenation failed under stratum. A subsequent
direct NumPy concatenation attempt also failed because its grouped input was not
preserved through optimization. An explicit tuple node resolved the tested cases:

```python
parts = skrub.deferred(tuple)([left_columns, right_columns])
all_columns = parts.skb.apply_func(np.concatenate)
```

Use the same pattern for `np.column_stack`. This is a workaround for the observed
cases, not a guarantee about every NumPy call or engine version.

For `train2`, original numeric columns had to be repeated for multiple category/
number pairs. The fix selects the needed unique numeric columns, casts them,
records `to_numpy` and `np.take`, then constructs a frame with unique final pair
names. The intermediate frame never needs duplicate column names, and every
selection, cast and arithmetic operation remains recorded.

## 9. Small API changes that can alter correctness or timing

### Transformer fitting arguments

Use `fit_transform_kwargs` for a transformer's fitting inputs. Putting these in
`fit_kwargs` can silently lose them. Supply `transform_kwargs` separately when
prediction needs additional changing inputs. Dictionary-returning splitters use
`no_wrap=True`.

### Native XGBoost behavior

Preserve native `Booster.predict` semantics when the source uses every retained
round after early stopping. The sklearn predictor may default to the best
iteration. Also check `DMatrix` versus `QuantileDMatrix`; the reviewed adapters
preserve the source's `DMatrix` training path. A small adapter is justified when
the public prediction flags cannot reproduce the source behavior.

For wrappers that merely request probabilities or pass a prediction option,
first check whether skrub's `predict_kwargs` or related arguments express it
directly.

### Pandas tuple-valued apply

In `ensemble5`, duplicate detection needed one tuple per column:

```python
keys = candidates.apply(lambda col: tuple(col.values), result_type="reduce")
```

Check the result's shape and index. Do not replace the source's equality or
missing-value semantics casually: a different duplicate detector can retain a
different feature set.

### Thread limits and file output

Do not silently add estimator thread limits to make validation convenient.
Thread settings affect the work being benchmarked and sometimes numerical
results. Record resource controls used by the verification process separately;
external controls can affect runtimes too.

Dropping submission generation is allowed because it does not produce the
validation score. `allow_writing_files=False` suppresses CatBoost artifacts; it
is not a statistical leakage fix. Review such settings separately when disk I/O
is included in timing. Run output-writing scripts in an isolated working
directory instead of editing the original script.

## 10. Verification workflow

1. **Record the scope.** List every rejected path and defect before editing.
   Keep a status for each finding; a later-discovered defect is another entry.
2. **Read both complete scripts.** Walk row filtering, split, features, learned
   statistics, model parameters, prediction decoding and metric. Verify comments
   against the actual code.
3. **Save the pre-edit rewrite as a baseline.** This supports refactor-parity
   checks without changing the agent original or converter baseline.
4. **Inspect the graph and code together.** Expose independent operations where
   doing so remains readable. Document intentional internal CV/ensemble work;
   node count alone is not a quality measure.
5. **Compare intermediate data.** Check training and held-out model inputs for
   values, missingness, feature names/order/dtypes and row indexes. Include
   threshold boundaries, test-only levels, unseen categories, singleton groups,
   zero/near-zero denominators, empty blocks and shuffled indexes as relevant.
6. **Check the edit boundary.** Diff or AST comparison can establish that model
   parameters, scoring and unrelated preprocessing did not change.
7. **Build and score.** A successful build alone is insufficient. Score on plain
   skrub. When checking Stratum, run the same file separately and sequentially
   using the same data and resource settings; report engine defects separately.
8. **Compare with the original separately.** Explain each changed result using
   an identified leakage fix. Preserve the original metric aggregation: a
   fold-mean/pooled substitution is a defect to fix, not an accepted explanation.
9. **Update the finding ledger.** Distinguish implemented, build-checked,
   feature-checked and scored. Report unresolved items by path.

Example commands, from the repository root:

```bash
PLAN=mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_improve1_sol2.py

# Structural/build check; no training or original-score comparison.
uv run --no-sync skrubify --check "$PLAN"

# Full execution and comparison against the matching original.
# Use an isolated data working directory when the original writes outputs.
uv run --no-sync skrubify --check "$PLAN" --run-in /path/to/data-workdir --compare-source
```

Then, from the working directory containing `./input`, run the unchanged plan
under the external stratum runner:

```bash
/path/to/repo/.venv/bin/python \
  /path/to/repo/.agents/skills/verify-skrubify/run_stratum.py \
  /absolute/path/to/plan.py
```

Keep `import skrub` and the pandas `mean_test_score` interface in the plan.
The runner supplies the stratum alias, scheduler and result handling externally.
An import, `describe_steps()`, or `.skb.eval()` call under a stratum import is
not sufficient evidence that the actual stratum scheduler scored the plan; use
the runner or another verified scheduler entry point.

## 11. Interpret scores without overstating the result

- An unchanged score after a refactor supports preservation of the previous
  rewrite. It does not establish that the previous rewrite matched the original.
- A `close` comparison is a numerical classification, not a faithfulness verdict.
- Small floating-point changes can arise from parallel reductions and can
  propagate into optimized blend weights. Investigate against unchanged
  features, parameters and controlled runs rather than accepting a broad fixed
  tolerance automatically.
- An unweighted mean of fold R² values differs from pooled-OOF R² in general.
  That difference need not be around `1e-9`; compare the actual metric
  definitions. Substituting it for the original's pooled metric is a scoring
  defect, regardless of the observed delta. The same issue requires care for
  other nonlinear metrics. See the [2026-12-07 scoring repair](scoring_review_2026_12_07/README.md).
- Leakage fixes can move scores in either direction. A plausible delta alone
  does not explain the change: identify the fitted statistic or stopping set
  that changed.

The following **historical** full-data scores were reproduced during this review.
Their acceptance of mean-fold scoring for pooled originals is superseded by the
[2026-12-07 repair](scoring_review_2026_12_07/README.md). Both engine
columns are rounded to eight decimals; `train0_improve3` differed by roughly
`1e-9` between runs/engines. The `train0` plans report five-fold mean R²; the
`train1` and `train2` plans report the single original outer hold-out's R².

| Corrected rewrite | Skrub R² | Stratum R² |
| --- | ---: | ---: |
| `train0_improve2_sol2.py` | 0.56198607 | 0.56198607 |
| `train0_improve3_sol2.py` | 0.56300469 | 0.56300469 |
| `train0_improve4_sol2.py` | 0.56354274 | 0.56354274 |
| `train1_improve1_sol2.py` | 0.65743450 | 0.65743450 |
| `train2_improve1_sol2.py` | 0.65811551 | 0.65811551 |

The mean/std split and category-selector correction in `train1` retained its
previous corrected score exactly: `0.6574344972442718`. Its original script
scored `0.6587165010137918`; that comparison includes the preprocessing and
early-stopping leakage fixes, not just the structural refactors.

The `train2` arithmetic rewrite retained its previous corrected score exactly:
`0.6581155141969232`. Complete model-input equality was also checked for both
training and held-out rows.

## 12. Review coverage is part of correctness

This review initially missed the fused aggregation, then the category-selection
mismatch, and omitted `train2` from a status summary. Those mistakes show why a
list of passing scores is insufficient evidence of complete review coverage.

Keep a per-finding ledger with the path, defect, allowed change, implementation
status, graph check, feature comparison, engine checks and original comparison.
Resolve the original rejection list explicitly before claiming it is clear.
State whether a conclusion covers one refactor, one pipeline, or the complete
directory.
