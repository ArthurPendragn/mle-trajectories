# Verification of the 22 pre-existing improved Mercedes-Benz pipelines

Scope: the 75 improved pipelines minus the 49 previously repaired files and four recent follow-ups leaves these **22** exact paths. Three sub-agents independently covered disjoint groups of 9, 7 and 6 files, reading each original and improved plan in full. The parent coordinated runtime and checked the combined findings. No pipeline, original, converter output, or skill was edited.

Acceptance follows the maintainer's task-specific overrides: run on **plain skrub**, retain source computation except identified leakage fixes and documented DataOps scoring adaptation, and expose operations where readable. Internal CV/ensemble nodes and existing split helpers are permitted. Stratum was not run and does not determine acceptance here.

**Runtime checks in progress.** Current stage: `{'index': 6, 'file': '2/train0_improve2_sol2.py', 'stage': 'skrub'}`. Final acceptance awaits completed runtime and delta review; semantic rejections already established do not depend on execution.

## Findings

- **Added categorical null imputation:** 11 plans change source `astype(str)` into a literal `"nan"` category. On pandas 3.0.2 the source preserves actual missingness. This can change category identity, code ordering, frequency denominators, group keys and pair interactions. The current categorical input is null-free, so current scores do not exercise this defect.
- **Legitimate external test reference removed:** `2/train2_improve1_sol2.py`, `2/train3_sol2.py`, and `2/train3_improve2_sol2.py`. The correct leakage fix excludes the scored holdout while retaining the external test reference wherever the original uses it. train2 additionally uses that reference for frequencies/counts/pairs and category selection.
- **Native XGBoost training changed:** `2/train0_improve2_sol2.py`, `2/train0_improve3_sol2.py`, `2/train0_improve4_sol2.py`, and `2/train3_sol2.py` replace source `DMatrix` training with the sklearn histogram path's `QuantileDMatrix`. Preserving full-tree prediction alone does not preserve training representation. No isolated score effect is claimed for this substitution.
- **Additional conditional discrepancies:** improve3's categorical selector omits the original nonnumeric-column union; three inner vocabularies manufacture missing test labels through reindexing; train2's one-column SVD path bypasses an operation the source attempts. These source-specific schema cases are documented in the detailed reviews, separately from current-input effects.

These findings overlap across the fourteen rejected paths. None is rejected simply for hidden inner fits or node count. No remaining leakage into the outer scored rows was found by these source reviews; the identified rejections are other changes to the computation.

## Per-file results

R² values are printed by each exact script on the complete local input. Original-versus-plan deltas can include accepted leakage fixes; they are not standalone acceptance tests. The last column links the source/plan comparison with line citations, leak fixes, preserved behavior and proposed edits.

| Improved path | Verdict | Build | Plain skrub R² | Original R² | Review |
| --- | --- | --- | ---: | ---: | --- |
| [1/train0_2.py](../1/train0_2.py) | **ACCEPT** | pass | 0.6624121126643224 | 0.661319751512115 | [details](semantic_train0.md) |
| [2/train0_1_sol2.py](../2/train0_1_sol2.py) | **ACCEPT** | pass | 0.6567492885181495 | 0.6594881306059024 | [details](semantic_train0.md) |
| [2/train0_2_sol2.py](../2/train0_2_sol2.py) | **REJECT** | pass | 0.6578511238997671 | 0.6604889494529637 | [details](semantic_train0.md) |
| [2/train0_3_sol2.py](../2/train0_3_sol2.py) | **REJECT** | pass | 0.6510138865479758 | 0.6519401294380511 | [details](semantic_train0.md) |
| [2/train0_improve0_sol2.py](../2/train0_improve0_sol2.py) | **ACCEPT** | pass | 0.5622203216731443 | 0.5575999313665548 | [details](semantic_train0.md) |
| [2/train0_improve2_sol2.py](../2/train0_improve2_sol2.py) | **REJECT** | pass | — | — | [details](semantic_train0.md) |
| [2/train0_improve3_sol2.py](../2/train0_improve3_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train0.md) |
| [2/train0_improve4_sol2.py](../2/train0_improve4_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train0.md) |
| [2/train0_sol2.py](../2/train0_sol2.py) | **ACCEPT_PENDING_RUNTIME** | pending | — | — | [details](semantic_train0.md) |
| [2/train1_improve0_sol2.py](../2/train1_improve0_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train1_improve1_sol2.py](../2/train1_improve1_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train1_improve2_sol2.py](../2/train1_improve2_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train1_improve3_sol2.py](../2/train1_improve3_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train1_improve4_sol2.py](../2/train1_improve4_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train1_sol2.py](../2/train1_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train2_improve1_sol2.py](../2/train2_improve1_sol2.py) | **REJECT** | pending | — | — | [details](semantic_train1.md) |
| [2/train3_improve2_sol2.py](../2/train3_improve2_sol2.py) | **REJECT** | pending | — | — | [details](semantic_ensembles.md) |
| [2/train3_sol2.py](../2/train3_sol2.py) | **REJECT** | pending | — | — | [details](semantic_ensembles.md) |
| [ensemble/ensemble1.py](../ensemble/ensemble1.py) | **ACCEPT_PENDING_RUNTIME** | pending | — | — | [details](semantic_ensembles.md) |
| [ensemble/ensemble2.py](../ensemble/ensemble2.py) | **ACCEPT_PENDING_RUNTIME** | pending | — | — | [details](semantic_ensembles.md) |
| [ensemble/ensemble3.py](../ensemble/ensemble3.py) | **ACCEPT_PENDING_RUNTIME** | pending | — | — | [details](semantic_ensembles.md) |
| [ensemble/ensemble4.py](../ensemble/ensemble4.py) | **ACCEPT_PENDING_RUNTIME** | pending | — | — | [details](semantic_ensembles.md) |

## Score interpretation

Every source-to-plan change must be justified by the paired code review. Most original train0/train1/train3 scripts early-stop on their scored rows; several also learn preprocessing from the full labeled table or learn blend weights on their scored OOF labels. Moving those fits inside training changes predictions legitimately. A higher or lower score alone neither proves nor refutes a leakage correction.

For source scripts that report pooled OOF R², DataOps reports the mean of per-fold R². **R² is nonadditive:** even with identical predictions and equally sized folds, pooled R² and mean fold R² can differ materially because fold target means and variances differ. Do not describe that gap as universally `~1e-9` rounding. This scoring adaptation is recorded separately from changed prediction paths.

`ensemble/ensemble3.py` has no intentional scored-computation deviation or identified leakage fix. Its source comparison therefore requires numerical agreement or a separately established explanation; it cannot use an unspecified leak fix to excuse a difference.

## Boundary and feature evidence

A pure-pandas sorted-vocabulary probe on the exact outer 80/20 split compares training-only labels against outer-training-plus-external-test labels. Test-only `X0="ac"` changes 2,682 training codes and 668 scored codes in X0; test-only `X2="j"` changes 518 training codes and 146 scored codes in X2. This demonstrates that deleting the external reference changes real features. It does not isolate a model score effect or claim a full corrected-model-input comparison.

The null probe demonstrates source frequencies `{a: .5, z: .5}` versus rewritten frequencies `{a: 1/3, nan: 1/3, z: 1/3}` on `[a, missing, z]`. The current CSV categorical fields have zero nulls. See [the probe values](feature_probes.json) and each semantic report for the affected branches. Capped-cluster dictionary coalescing was checked in the train3 pair and is preserved; no rejection was added for it.

## Reproduction and identities

Baseline commit, installed versions, exact input hashes and file manifest are in [metadata.json](metadata.json) and [manifest.json](manifest.json). [results.json](results.json) contains each source/plan SHA-256, structural check, complete parsed score lists, timings, exit statuses and log paths. Full stdout/stderr logs for both script variants are under [logs](logs/).

Full local input contains 3,367 labeled rows and 842 external test-reference rows. Every native scoring stage ran **serially** in an isolated temporary working directory whose `input/` symlink pointed to the complete dataset. Original submission files and CatBoost outputs remained there. Both stages inherited the same external resource limits: `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `LOKY_MAX_CPU_COUNT=2`. No estimator thread or model parameter was changed. A per-stage 1,800-second timeout would be inconclusive rather than a semantic rejection.

From the repository root, for any row in the table:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
export MPLCONFIGDIR=/tmp/mpl-mercedes
# Run one plan at a time; RUN_IN must contain input/ pointing at the full data.
PYTHONPATH=tools .venv/bin/python -m skrubify --check \
  mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train0_1_sol2.py \
  --run-in /path/to/isolated-workdir --compare-source --run-timeout 1800
```

The orchestration artifacts remain in `/tmp/mercedes-review-22`. Findings are report-only. Proposed repairs require the user's approval and must preserve the existing leakage fixes; they should use the readable patterns already present rather than another forced inner-fold expansion.
