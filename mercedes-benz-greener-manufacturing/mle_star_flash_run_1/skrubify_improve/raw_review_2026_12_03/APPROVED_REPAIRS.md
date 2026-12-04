# Approved Mercedes-Benz corrections

> **2026-12-04 follow-up:** four of the 26 previously improved plans were further decomposed, then simplified following the maintainer’s readability requirement. Inner CV may remain inside an estimator when exposing it requires substantial scaffolding. See [the current four-file implementation and verification evidence](FOLLOWUP_REPAIRS_2026_12_04.md). Plain-skrub correctness is accepted independently of Stratum engine issues. Counts, hashes and preservation statements below describe the preceding 49-file batch at its recorded revision.

The user approved the listed corrections. **49 new mirrored improved scripts** have been created. Current final-file execution coverage: **49/49**; plain-skrub scoring: **49/49**; successful Stratum scoring: **28/49**. Superseded diagnostic runs are excluded by file hash.

Originals under `pipelines/`, raw conversions under `skrubify/`, the 26 pre-existing improved scripts, and the 6 accepted raw fallbacks are preserved. The effective corpus is the 75 improved files plus those 6 raw fallbacks. The initial raw review remains [here](README.md).

## Implemented corrections

- 35 stack plans expose each source inner fold, preprocessing estimator, base model, OOF assembly, full-training prediction branch and meta model. Static source builders supply unchanged estimator blueprints; composite stacks/pipelines are never fitted as graph nodes.
- The two scored-batch dummy vocabularies are now frozen from training rows. Independent filters are separate nodes. External test references, exact source missing-category handling, native DMatrix training, and capped-cluster output coalescing are restored in their approved files.
- Every script is self-contained and retains `import skrub`, raw-target marking, the original outer split, model parameters and exact ablation choices.

## Source worker execution context

Unrolling native StackingRegressor also has to preserve its execution context. Its full-member fits run in loky workers with nested threading; inner cross_val_predict tasks run with a further nested sequential backend. Joblib sets loaded-library worker thread counts from explicit environment values, otherwise cpu_count // worker_count. Full-member prediction and meta fitting remain in the parent.
The one-estimator adapters restore that policy only for the corresponding operations, deriving it from the original stack’s n_jobs and joblib’s own worker-environment policy. Estimator kwargs and thread_count/n_jobs values are unchanged. This is source-context preservation, not a convenience thread limit.

Diagnostic on `1/train1.py`: omitting the worker context gave `0.6648481649924294`; globally limiting all operations gave `0.6650991985406487`; restoring the exact per-operation source contexts reproduces the prior conversion **exactly: `0.6650991985381207`**. The parent context is restored after each operation.

Small numeric/categorical/empty-selection/passthrough stack probes matched native sklearn scores exactly. Independent review confirmed all 35 source/model constructor argument multisets unchanged, and representative graphs contain no applied StackingRegressor, Pipeline, FeatureUnion or ColumnTransformer.

## Validation

Data: complete local input (3,367 training rows and 842 external test-reference rows); the unchanged outer split scores 674 rows and trains on 2,693. All predictive-model checks are serialized. Initial original/raw scores are reused from the prior review on identical hashed data. Each corrected script is built, scored on plain skrub, then run unchanged under the external Stratum scheduler runner.

“Raw parity” applies where the correction only exposes existing work or affects boundaries absent from this dataset; it compares complete variant score lists. Source deltas for restored test references or corrected dummy leakage are expected and require the paired source/feature checks described in the correction ledgers. Stratum failures do not trigger production compatibility rewrites.

| Corrected relative path | Build | Plain skrub | Stratum | Max delta vs raw (where parity expected) |
| --- | --- | --- | --- | ---: |
| [1/ablation_0.py](../1/ablation_0.py) | pass | pass | pass | 0 |
| [1/ablation_1.py](../1/ablation_1.py) | pass | pass | FAIL | 0 |
| [1/ablation_2.py](../1/ablation_2.py) | pass | pass | FAIL | 4.44e-15 |
| [1/ablation_3.py](../1/ablation_3.py) | pass | pass | pass | 0 |
| [1/init_code_1.py](../1/init_code_1.py) | pass | pass | pass | — |
| [1/init_code_4.py](../1/init_code_4.py) | pass | pass | pass | 0 |
| [1/train0.py](../1/train0.py) | pass | pass | pass | 0 |
| [1/train0_0.py](../1/train0_0.py) | pass | pass | pass | 0 |
| [1/train0_1.py](../1/train0_1.py) | pass | pass | pass | 0 |
| [1/train0_3.py](../1/train0_3.py) | pass | pass | pass | — |
| [1/train0_improve0.py](../1/train0_improve0.py) | pass | pass | pass | 0 |
| [1/train0_improve1.py](../1/train0_improve1.py) | pass | pass | pass | 0 |
| [1/train0_improve2.py](../1/train0_improve2.py) | pass | pass | FAIL | 0 |
| [1/train0_improve3.py](../1/train0_improve3.py) | pass | pass | pass | 0 |
| [1/train0_improve4.py](../1/train0_improve4.py) | pass | pass | pass | 0 |
| [1/train1.py](../1/train1.py) | pass | pass | FAIL | 0 |
| [1/train1_improve0.py](../1/train1_improve0.py) | pass | pass | pass | 0 |
| [1/train1_improve1.py](../1/train1_improve1.py) | pass | pass | FAIL | 1.11e-16 |
| [1/train1_improve2.py](../1/train1_improve2.py) | pass | pass | FAIL | 0 |
| [1/train1_improve3.py](../1/train1_improve3.py) | pass | pass | FAIL | 0 |
| [1/train1_improve4.py](../1/train1_improve4.py) | pass | pass | FAIL | 0 |
| [1/train2.py](../1/train2.py) | pass | pass | FAIL | 0 |
| [1/train2_improve0.py](../1/train2_improve0.py) | pass | pass | FAIL | 0 |
| [1/train2_improve1.py](../1/train2_improve1.py) | pass | pass | FAIL | 0 |
| [1/train2_improve2.py](../1/train2_improve2.py) | pass | pass | FAIL | 0 |
| [1/train2_improve3.py](../1/train2_improve3.py) | pass | pass | FAIL | 0 |
| [1/train2_improve4.py](../1/train2_improve4.py) | pass | pass | FAIL | 0 |
| [1/train3.py](../1/train3.py) | pass | pass | FAIL | 0 |
| [1/train3_improve0.py](../1/train3_improve0.py) | pass | pass | FAIL | 0 |
| [1/train3_improve1.py](../1/train3_improve1.py) | pass | pass | FAIL | 0 |
| [1/train3_improve2.py](../1/train3_improve2.py) | pass | pass | FAIL | 0 |
| [1/train3_improve3.py](../1/train3_improve3.py) | pass | pass | FAIL | 1.11e-16 |
| [1/train3_improve4.py](../1/train3_improve4.py) | pass | pass | FAIL | 0 |
| [1/train4.py](../1/train4.py) | pass | pass | FAIL | 0 |
| [2/ablation_0_sol2.py](../2/ablation_0_sol2.py) | pass | pass | pass | 0 |
| [2/ablation_2_sol2.py](../2/ablation_2_sol2.py) | pass | pass | pass | 0 |
| [2/ablation_3_sol2.py](../2/ablation_3_sol2.py) | pass | pass | pass | 0 |
| [2/init_code_4_sol2.py](../2/init_code_4_sol2.py) | pass | pass | pass | — |
| [2/train2_improve0_sol2.py](../2/train2_improve0_sol2.py) | pass | pass | pass | 0 |
| [2/train2_improve2_sol2.py](../2/train2_improve2_sol2.py) | pass | pass | pass | — |
| [2/train2_improve3_sol2.py](../2/train2_improve3_sol2.py) | pass | pass | pass | — |
| [2/train2_improve4_sol2.py](../2/train2_improve4_sol2.py) | pass | pass | pass | — |
| [2/train2_sol2.py](../2/train2_sol2.py) | pass | pass | pass | — |
| [2/train3_improve0_sol2.py](../2/train3_improve0_sol2.py) | pass | pass | pass | — |
| [2/train3_improve1_sol2.py](../2/train3_improve1_sol2.py) | pass | pass | pass | — |
| [2/train3_improve3_sol2.py](../2/train3_improve3_sol2.py) | pass | pass | pass | — |
| [2/train3_improve4_sol2.py](../2/train3_improve4_sol2.py) | pass | pass | pass | — |
| [2/train4_sol2.py](../2/train4_sol2.py) | pass | pass | pass | — |
| [ensemble/ensemble0.py](../ensemble/ensemble0.py) | pass | pass | pass | 0 |

## Stratum-only failures

The false-if_else routing bug is reproduced with a 40-row standalone end-to-end pipeline: [error, cause, commands and complete Python](stratum_false_branch.md). Correct plain-skrub branches are retained. Small numerical differences in successful Stratum runs are shown explicitly below; engine score equality is not asserted.

One separately investigated successful-run difference is `ensemble0.py`: plain skrub `0.6651721830755908` versus Stratum `0.6652161514430013` (delta about `4.40e-5`). Its cause is not established; [scope, hashes, scores and reproduction commands](stratum_numerical_discrepancy.md) are recorded separately from the confirmed routing bug.

- `1/ablation_1.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by GaussianRandomProjection.`
- `1/ablation_2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train0_improve2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.`
- `1/train1.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.`
- `1/train1_improve1.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.`
- `1/train1_improve2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FactorAnalysis.`
- `1/train1_improve3.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train1_improve4.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.`
- `1/train2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train2_improve0.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train2_improve1.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train2_improve2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train2_improve3.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train2_improve4.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train3.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train3_improve0.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FastICA.`
- `1/train3_improve1.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train3_improve2.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.`
- `1/train3_improve3.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train3_improve4.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`
- `1/train4.py`: `RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.`

## Per-file scores and failure evidence

Final preservation and parity audit:

- All 192 protected original/raw/pre-existing-improved Python files match their original tracked contents.
- Both input CSV hashes remain unchanged. The six accepted raw fallback files remain unchanged.
- All 37 files expected to preserve their prior raw scores do so; the largest variant-score difference is `4.44e-15`.
- Stratum executes 28 corrected files and fails on 21; every failure has the reproduced false-branch/zero-feature signature.

### 1/ablation_0.py

```text
SHA-256:7a4d106d8df4596be325fd4c0a04060bb00e9d308431d75f733e4b4c72cb7626
raw conversion scores:[0.6651746005531776, 0.664484184275017, 0.6634430489881822, 0.6629498607392111, 0.6628473175355285, 0.6628298571798705]
check: exit0, 3.4s, scores=[]
skrub: exit0, 84.9s, scores=[0.6651746005531776, 0.664484184275017, 0.6634430489881822, 0.6629498607392111, 0.6628473175355285, 0.6628298571798705]
stratum: exit0, 32.4s, scores=[0.6651746462311429, 0.6644842304532086, 0.6634430924193322, 0.6629499029746123, 0.6628473175355285, 0.6628298692289109]
```

### 1/ablation_1.py

```text
SHA-256:baf582ab3abd8c8d490b9670fd464de86a12a371eba92c801ed1b15c4281d793
raw conversion scores:[0.6688667002089561, 0.6650991985381207, 0.6650991985381207, 0.6634231289924707]
check: exit0, 8.7s, scores=[]
skrub: exit0, 138.4s, scores=[0.6688667002089561, 0.6650991985381207, 0.6650991985381207, 0.6634231289924707]
stratum: exit1, 6.6s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/ablation_1.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-mw5dgs7w because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/ablation_1.py", line 334, in fit_transform
    return self.estimator_.fit_transform(X, y)
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by GaussianRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by GaussianRandomProjection.
stratum: FAILED (1.2s)

```

### 1/ablation_2.py

```text
SHA-256:82fce50b1c90eadff3fd4fc3bc9d03043250fd1b44cbb0a0c71819f028c0e985
raw conversion scores:[0.6677738527812946, 0.6667488946477593, 0.6666009870793805, 0.6458877269234393]
check: exit0, 12.0s, scores=[]
skrub: exit0, 148.5s, scores=[0.6677738527812946, 0.6667488946477593, 0.6666009870793805, 0.6458877269234438]
stratum: exit1, 8.6s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/ablation_2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-io0gu7n2 because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/ablation_2.py", line 336, in fit_transform
    return self.estimator_.fit_transform(X, y)
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2693, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (1.7s)

```

### 1/ablation_3.py

```text
SHA-256:212e6de06d020fbf4f11ba9ffcc020afedf673898e5adef362a76bc6e692b14d
raw conversion scores:[0.6687317915725784, 0.6680908300876814, 0.6674886003370878, 0.6660934997221429]
check: exit0, 6.4s, scores=[]
skrub: exit0, 89.9s, scores=[0.6687317915725784, 0.6680908300876814, 0.6674886003370878, 0.6660934997221429]
stratum: exit0, 82.4s, scores=[0.6684176733526916, 0.6681616059975403, 0.667818343939629, 0.6656625401221465]
```

### 1/init_code_1.py

```text
SHA-256:08fea6b1d4a1ab0faac61547732a4857a290d2a3ccea4b66f73c09d1e01327c7
raw conversion scores:[0.6525346756108968]
check: exit0, 1.7s, scores=[]
skrub: exit0, 6.5s, scores=[0.6519053201086598]
stratum: exit0, 5.2s, scores=[0.6519053201086598]
```

### 1/init_code_4.py

```text
SHA-256:702a27cf215549ba8b9dba480e24cebb8fce138a5f7cfeafd2685b173535dc7a
raw conversion scores:[0.6634430489881822]
check: exit0, 2.1s, scores=[]
skrub: exit0, 13.2s, scores=[0.6634430489881822]
stratum: exit0, 17.0s, scores=[0.6634430924193322]
```

### 1/train0.py

```text
SHA-256:eef3fc9f39a580fed844cd350c4044ba50c7714f1517449ea617f3efd5868715
raw conversion scores:[0.6651746005531776]
check: exit0, 2.4s, scores=[]
skrub: exit0, 18.1s, scores=[0.6651746005531776]
stratum: exit0, 23.1s, scores=[0.6651746462311429]
```

### 1/train0_0.py

```text
SHA-256:a09681600d5fa65ada04a8ce239bb487a7d34d84d0dca1531722c0b229ac2aaa
raw conversion scores:[0.6634430489881822]
check: exit0, 2.1s, scores=[]
skrub: exit0, 13.2s, scores=[0.6634430489881822]
stratum: exit0, 16.5s, scores=[0.6634430924193322]
```

### 1/train0_1.py

```text
SHA-256:0ef2cc96893e9e183627fa090519856c1478b7a70737b3fb39d12753585658f9
raw conversion scores:[0.6651746005531776]
check: exit0, 2.2s, scores=[]
skrub: exit0, 16.4s, scores=[0.6651746005531776]
stratum: exit0, 20.0s, scores=[0.6651746462311429]
```

### 1/train0_3.py

```text
SHA-256:c1c452a1db2697c3ea29575fed5056482549e323c1a155594649b5a2f17ca62f
raw conversion scores:[0.6631718966107919]
check: exit0, 2.3s, scores=[]
skrub: exit0, 22.7s, scores=[0.6630175947160242]
stratum: exit0, 24.5s, scores=[0.6630176214702799]
```

### 1/train0_improve0.py

```text
SHA-256:b5c85ab660231fe980c24e69ad78179ec346822bd101a8c48ddcf146a2d65c0c
raw conversion scores:[0.6648421460505141]
check: exit0, 2.5s, scores=[]
skrub: exit0, 33.7s, scores=[0.6648421460505141]
stratum: exit0, 117.2s, scores=[0.6648399342827359]
```

### 1/train0_improve1.py

```text
SHA-256:12fb2e2b79871ac38b0f02e7a5cd489a2242dba7c983073be81c2e077abedd66
raw conversion scores:[0.6623521505674386]
check: exit0, 2.4s, scores=[]
skrub: exit0, 17.8s, scores=[0.6623521505674386]
stratum: exit0, 20.6s, scores=[0.6623521505674386]
```

### 1/train0_improve2.py

```text
SHA-256:1f7b455a06b1958690d8a98ea538b306bdad17dabbae1f26d58117061f223244
raw conversion scores:[0.6650991985381207]
check: exit0, 4.1s, scores=[]
skrub: exit0, 33.2s, scores=[0.6650991985381207]
stratum: exit1, 5.1s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train0_improve2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-f4zztws2 because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train0_improve2.py", line 292, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.
stratum: FAILED (2.2s)

```

### 1/train0_improve3.py

```text
SHA-256:375aa8a96425d534672cf7a897249a9ee37013daaa7b3c239a39f49b52cd22a2
raw conversion scores:[0.6601438668213302]
check: exit0, 2.4s, scores=[]
skrub: exit0, 29.7s, scores=[0.6601438668213302]
stratum: exit0, 30.9s, scores=[0.6601438668213302]
```

### 1/train0_improve4.py

```text
SHA-256:35de3e7b4625a6eac869dc4917498f2d57b970f8067e67a0b9237ca910bc71e2
raw conversion scores:[0.6656224729872102]
check: exit0, 2.5s, scores=[]
skrub: exit0, 20.3s, scores=[0.6656224729872102]
stratum: exit0, 24.8s, scores=[0.6656224796713728]
```

### 1/train1.py

```text
SHA-256:a5a179e3f3f854c892b3d552dd98696ccc3511b8e364abef6b8d99aa89965ec2
raw conversion scores:[0.6650991985381207]
check: exit0, 4.5s, scores=[]
skrub: exit0, 35.4s, scores=[0.6650991985381207]
stratum: exit1, 5.2s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-p7k2vdjg because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1.py", line 311, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by GaussianRandomProjection.
stratum: FAILED (2.1s)

```

### 1/train1_improve0.py

```text
SHA-256:2b62398ffa5aa04246c6ecfc527f59bf977b9d0545720103ca0096bcd764adda
raw conversion scores:[0.6694375309947317]
check: exit0, 3.3s, scores=[]
skrub: exit0, 56.4s, scores=[0.6694375309947317]
stratum: exit0, 87.4s, scores=[0.6691091569185857]
```

### 1/train1_improve1.py

```text
SHA-256:0fcffee809519ec102d62a513b72dd2b7b90d30aa7c195094a998c9bbfb9732c
raw conversion scores:[0.6649266232310971]
check: exit0, 4.5s, scores=[]
skrub: exit0, 59.6s, scores=[0.664926623231097]
stratum: exit1, 9.6s, scores=[]
```

stratum output tail:

```text
anufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve1.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-ni69imcg because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_fastica.py:132: ConvergenceWarning: FastICA did not converge. Consider increasing tolerance or the maximum number of iterations.
  warnings.warn(
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve1.py", line 313, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/feature_selection/_variance_threshold.py", line 100, in fit
    X = validate_data(
        self,
    ...<3 lines>...
        ensure_all_finite="allow-nan",
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.
stratum: FAILED (6.5s)

```

### 1/train1_improve2.py

```text
SHA-256:e894df9a334ae9e1173b875661d8cba0ae17a32ff3a4ba16abe1c9fcc3332adf
raw conversion scores:[0.6640516204578766]
check: exit0, 4.8s, scores=[]
skrub: exit0, 85.5s, scores=[0.6640516204578766]
stratum: exit1, 11.8s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-q9sn7klt because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve2.py", line 294, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_factor_analysis.py", line 219, in fit
    X = validate_data(
        self, X, copy=self.copy, dtype=np.float64, force_writeable=True
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FactorAnalysis.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FactorAnalysis.
stratum: FAILED (8.4s)

```

### 1/train1_improve3.py

```text
SHA-256:1d52b628c3eda88aeebc533b39f01999ba9eefb476b9514ad9025162970e3c68
raw conversion scores:[0.6677738527812946]
check: exit0, 4.2s, scores=[]
skrub: exit0, 27.2s, scores=[0.6677738527812946]
stratum: exit1, 5.7s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve3.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-am0gynr9 because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve3.py", line 307, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (2.7s)

```

### 1/train1_improve4.py

```text
SHA-256:f3e5d921801dfe57eb5c76df4a63e9c2fe973c8a7f5fec69d399120065ae7fb0
raw conversion scores:[0.6624329882468949]
check: exit0, 5.6s, scores=[]
skrub: exit0, 61.0s, scores=[0.6624329882468949]
stratum: exit1, 4.6s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve4.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-oas8037b because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train1_improve4.py", line 294, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/feature_selection/_variance_threshold.py", line 100, in fit
    X = validate_data(
        self,
    ...<3 lines>...
        ensure_all_finite="allow-nan",
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.
stratum: FAILED (0.8s)

```

### 1/train2.py

```text
SHA-256:be21e36215533fd3976554fb7f3957c2a63f0b06a209d057594c75f5d3d0c12d
raw conversion scores:[0.6677738527812946]
check: exit0, 4.2s, scores=[]
skrub: exit0, 26.8s, scores=[0.6677738527812946]
stratum: exit1, 6.8s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-9jojy2tr because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2.py", line 307, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (3.8s)

```

### 1/train2_improve0.py

```text
SHA-256:72c918c82a4539a2efe6662bbd03c1642916f33630e8e0f19bc4181b4b90ea2d
raw conversion scores:[0.6687127568518123]
check: exit0, 4.8s, scores=[]
skrub: exit0, 26.9s, scores=[0.6687127568518123]
stratum: exit1, 6.2s, scores=[]
```

stratum output tail:

```text
` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return obj.__getattribute__(self.method_name)(*args, **kwargs)
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_generic_execs.py:29: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return obj.__getattribute__(self.method_name)(*args, **kwargs)
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve0.py", line 323, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (2.9s)

```

### 1/train2_improve1.py

```text
SHA-256:7b06591be2d464fecaa14878fa03f72a95b1d6898be8673d19def5db6c32af1f
raw conversion scores:[0.6651466717372004]
check: exit0, 4.4s, scores=[]
skrub: exit0, 33.5s, scores=[0.6651466717372004]
stratum: exit1, 7.7s, scores=[]
```

stratum output tail:

```text
` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return obj.__getattribute__(self.method_name)(*args, **kwargs)
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_generic_execs.py:29: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return obj.__getattribute__(self.method_name)(*args, **kwargs)
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve1.py", line 318, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (4.6s)

```

### 1/train2_improve2.py

```text
SHA-256:73556ad05b63edf22d92557fc52af55e76654f9b44c762c323c714f1e210c4ba
raw conversion scores:[0.6565057557438643]
check: exit0, 4.7s, scores=[]
skrub: exit0, 32.8s, scores=[0.6565057557438643]
stratum: exit1, 6.7s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-9c9gprb_ because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve2.py", line 430, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (3.5s)

```

### 1/train2_improve3.py

```text
SHA-256:66a26f7c3069b8bfa0dad406ebbb9cb56e23c6b0805321acac100d7cd52e991f
raw conversion scores:[0.663482920982986]
check: exit0, 4.6s, scores=[]
skrub: exit0, 32.4s, scores=[0.663482920982986]
stratum: exit1, 7.1s, scores=[]
```

stratum output tail:

```text
his is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return _obj.assign(*_args, **_kwargs)
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_combine_execs.py:29: PerformanceWarning: DataFrame is highly fragmented.  This is usually the result of calling `frame.insert` many times, which has poor performance.  Consider joining all columns at once using pd.concat(axis=1) instead. To get a de-fragmented frame, use `newframe = frame.copy()`
  return _obj.assign(*_args, **_kwargs)
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve3.py", line 350, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (3.6s)

```

### 1/train2_improve4.py

```text
SHA-256:5175bbc79bf543b016d8f290fdf35f63bce6910f71760ec88352ed9ad9dbe064
raw conversion scores:[0.656803182135292]
check: exit0, 5.2s, scores=[]
skrub: exit0, 49.4s, scores=[0.656803182135292]
stratum: exit1, 17.6s, scores=[]
```

stratum output tail:

```text
er-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve4.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-s2hf1mzm because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_fastica.py:132: ConvergenceWarning: FastICA did not converge. Consider increasing tolerance or the maximum number of iterations.
  warnings.warn(
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train2_improve4.py", line 409, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (13.8s)

```

### 1/train3.py

```text
SHA-256:8c37fb7853771a0225a79d4df458a0446663588576f8941d87370c8cc2812718
raw conversion scores:[0.6677738527812946]
check: exit0, 5.0s, scores=[]
skrub: exit0, 33.1s, scores=[0.6677738527812946]
stratum: exit1, 9.7s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-qn9k9pmn because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3.py", line 307, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (6.2s)

```

### 1/train3_improve0.py

```text
SHA-256:60e448099ddea2c3872f6ef88e256febc799b6cc1435f3eda939079312dcad0d
raw conversion scores:[0.665781603705693]
check: exit0, 4.6s, scores=[]
skrub: exit0, 45.6s, scores=[0.665781603705693]
stratum: exit1, 13.3s, scores=[]
```

stratum output tail:

```text
im/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-buc_rfol because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_fastica.py:132: ConvergenceWarning: FastICA did not converge. Consider increasing tolerance or the maximum number of iterations.
  warnings.warn(
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve0.py", line 284, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_fastica.py", line 721, in fit_transform
    return self._fit_transform(X, compute_sources=True)
           ~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/decomposition/_fastica.py", line 568, in _fit_transform
    XT = validate_data(
         ~~~~~~~~~~~~~^
        self,
        ^^^^^
    ...<3 lines>...
        ensure_min_samples=2,
        ^^^^^^^^^^^^^^^^^^^^^
    ).T
    ^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FastICA.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by FastICA.
stratum: FAILED (9.9s)

```

### 1/train3_improve1.py

```text
SHA-256:9e25c37a37deaece5e69a4259b3edcea408386aab14fb335a2e337bd9153e217
raw conversion scores:[0.6645652239811966]
check: exit0, 7.1s, scores=[]
skrub: exit0, 82.7s, scores=[0.6645652239811966]
stratum: exit1, 6.1s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve1.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-pi5k9d77 because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve1.py", line 294, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (1.2s)

```

### 1/train3_improve2.py

```text
SHA-256:1d892af272c5e2b82d06e1b0873823d9ad280561c40296df5745a9c3765a7b5a
raw conversion scores:[0.6654605664126829]
check: exit0, 6.5s, scores=[]
skrub: exit0, 49.9s, scores=[0.6654605664126829]
stratum: exit1, 5.4s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve2.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-5mhb63mh because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve2.py", line 298, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/feature_selection/_variance_threshold.py", line 100, in fit
    X = validate_data(
        self,
    ...<3 lines>...
        ensure_all_finite="allow-nan",
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by VarianceThreshold.
stratum: FAILED (1.0s)

```

### 1/train3_improve3.py

```text
SHA-256:d392b268a2081e27dfd0d8310c656ed3ae92a42ca2593aa685a1182206f8767f
raw conversion scores:[0.6651448289702296]
check: exit0, 6.9s, scores=[]
skrub: exit0, 143.5s, scores=[0.6651448289702295]
stratum: exit1, 6.4s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve3.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-e3dpjmst because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve3.py", line 311, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (1.3s)

```

### 1/train3_improve4.py

```text
SHA-256:cd6d1705c38ebc97e9c349da5f2a6f444f113c307d01195a20060bfc2afd0211
raw conversion scores:[0.6657156555604316]
check: exit0, 6.4s, scores=[]
skrub: exit0, 48.9s, scores=[0.6657156555604316]
stratum: exit1, 5.7s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve4.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-hfkl1p32 because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train3_improve4.py", line 309, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (1.0s)

```

### 1/train4.py

```text
SHA-256:947ed60a631e71f49b8af464ee55541b04708925cf366d86fe60cb57c091882c
raw conversion scores:[0.6677738527812946]
check: exit0, 5.4s, scores=[]
skrub: exit0, 38.5s, scores=[0.6677738527812946]
stratum: exit1, 13.8s, scores=[]
```

stratum output tail:

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/tmp/mercedes-repair/run_stratum_full.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train4.py']
/home/tim/.config/matplotlib is not a writable directory
Matplotlib created a temporary cache directory at /tmp/matplotlib-ijjd6agx because there was an issue with the default path ({configdir}); it is highly recommended to set the MPLCONFIGDIR environment variable to a writable directory, in particular to speed up the import of Matplotlib and to better support multiprocessing.
Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 208, in process_op
    result = op.process(inputs=inputs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/physical/_physical_ops.py", line 134, in process
    result, estimator = self.get_process_task()(task_data)
                        ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/optimizer/logical/_ops.py", line 490, in process_transformer_task
    result = estimator.fit_transform(x, *y_arg, **fit_transform_kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/train4.py", line 286, in fit_transform
    train = self.estimator_.fit_transform(X, y)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/_set_output.py", line 316, in wrapped
    data_to_wrap = f(self, X, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 910, in fit_transform
    return self.fit(X, y, **fit_params).transform(X)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/base.py", line 1336, in wrapper
    return fit_method(estimator, *args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/random_projection.py", line 385, in fit
    X = validate_data(
        self, X, accept_sparse=["csr", "csc"], dtype=[np.float64, np.float32]
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 2902, in validate_data
    out = check_array(X, input_name="X", **check_params)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/sklearn/utils/validation.py", line 1106, in check_array
    raise ValueError(
    ...<3 lines>...
    )
ValueError: Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py", line 43, in main
    search = plan.pred.skb.make_grid_search(
        n_jobs=1, fitted=True, refit=False, scoring=scoring
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/patching/_gridsearch.py", line 24, in _stratum_make_grid_search
    return stratum_grid_search(
        dag=self._data_op,
    ...<2 lines>...
        return_predictions=kwargs.get("return_predictions", False),
    )
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/_profiler/_run.py", line 27, in wrapped
    return function(*args, **kwargs)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in grid_search
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                   ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 90, in _execute
    out = execute(sched)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/frontend/_api.py", line 60, in <lambda>
    sched, preds = _execute(dag, env, t0, lambda sched: sched.grid_search(cv), search=search)
                                                        ~~~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 101, in grid_search
    result = self._grid_search(cv)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 121, in _grid_search
    results = self.cross_validate(split_op, predictions, results,
                                  sink.emit_predictions)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 138, in cross_validate
    fold = self.run_fold(i)
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 398, in run_fold
    return self.compute()
           ~~~~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 409, in compute
    while self.step() is not None:
          ~~~~~~~~~^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 337, in step
    self.process_op(op)
    ~~~~~~~~~~~~~~~^^^^
  File "/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/stratum/runtime/_scheduler.py", line 260, in process_op
    raise RuntimeError(f"[{op.mode}] Error processing '{op}': {e}")
RuntimeError: [fit_transform] Error processing 'PassthroughTransformer_fit_transform_train': Found array with 0 feature(s) (shape=(2155, 0)) while a minimum of 1 is required by SparseRandomProjection.
stratum: FAILED (10.2s)

```

### 2/ablation_0_sol2.py

```text
SHA-256:92cb7cf6c0ca0ca0414828d0a92c3711fdd9fab4bb31b8f5b2992b6661c4500d
raw conversion scores:[0.658494447556685, 0.6567492885181495, 0.6518412099257843]
check: exit0, 2.3s, scores=[]
skrub: exit0, 47.1s, scores=[0.658494447556685, 0.6567492885181495, 0.6518412099257843]
stratum: exit0, 23.1s, scores=[0.658494447556685, 0.6567492885181495, 0.6518412099257843]
```

### 2/ablation_2_sol2.py

```text
SHA-256:898b95893b26e0ab1f0cb4835c2148a6c710fcc5f0b73b6578d30e8bd406a1a5
raw conversion scores:[0.658788615912623, 0.6571718834243696, 0.6567492885181495, 0.6560924967523893]
check: exit0, 2.5s, scores=[]
skrub: exit0, 105.2s, scores=[0.658788615912623, 0.6571718834243696, 0.6567492885181495, 0.6560924967523893]
stratum: exit0, 96.7s, scores=[0.658788615912623, 0.6571718834243696, 0.6567492885181495, 0.6560924967523893]
```

### 2/ablation_3_sol2.py

```text
SHA-256:23e91bd0ce785dda08113327675afb142e6366a851f3caa3a867964aaed25c07
raw conversion scores:[0.6588012732829697, 0.6560539402143066, 0.655573198575027, 0.6551806051220781]
check: exit0, 2.7s, scores=[]
skrub: exit0, 82.4s, scores=[0.6588012732829697, 0.6560539402143066, 0.655573198575027, 0.6551806051220781]
stratum: exit0, 62.7s, scores=[0.6588012732829697, 0.6560539402143066, 0.655573198575027, 0.6551806051220781]
```

### 2/init_code_4_sol2.py

```text
SHA-256:349a57c4d096e4062fe5bba6143ffc4783b05934275838cf86b80cb44d063947
raw conversion scores:[0.6057012324629978]
check: exit0, 2.0s, scores=[]
skrub: exit0, 7.1s, scores=[0.6057480787033824]
stratum: exit0, 8.8s, scores=[0.6057480787033825]
```

### 2/train2_improve0_sol2.py

```text
SHA-256:3d459bdace703e95916806e3f98d90b22bba8d560283f2cebb56fc2cb9c08473
raw conversion scores:[0.6592372293739062]
check: exit0, 2.5s, scores=[]
skrub: exit0, 30.0s, scores=[0.6592372293739062]
stratum: exit0, 28.2s, scores=[0.6592372293739062]
```

### 2/train2_improve2_sol2.py

```text
SHA-256:105ee2bfec1a240f3ca832c47101537ae90806e162988ee1a3df1311743def50
raw conversion scores:[0.6554289139156843]
check: exit0, 2.4s, scores=[]
skrub: exit0, 38.1s, scores=[0.6554289139156843]
stratum: exit0, 38.5s, scores=[0.6554289139156843]
```

### 2/train2_improve3_sol2.py

```text
SHA-256:ddee1079d0579e91a73442269fd221f9e8d3653838bebaf1de68482a1bb6ee02
raw conversion scores:[0.6540678741605144]
check: exit0, 2.5s, scores=[]
skrub: exit0, 26.2s, scores=[0.6540968305967613]
stratum: exit0, 28.2s, scores=[0.6540968305967613]
```

### 2/train2_improve4_sol2.py

```text
SHA-256:6a8525fd4278c84d204766fc2ebd867921e5cb9c032af9ef5dcb27077b4b140d
raw conversion scores:[0.6535013506183105]
check: exit0, 2.4s, scores=[]
skrub: exit0, 30.6s, scores=[0.6535013506183105]
stratum: exit0, 24.3s, scores=[0.6535013506183105]
```

### 2/train2_sol2.py

```text
SHA-256:aff971e58f28576ba84dfc01305abd79d147baa1da5f6284e3a952d32ff8b68b
raw conversion scores:[0.6560924967523893]
check: exit0, 2.2s, scores=[]
skrub: exit0, 22.5s, scores=[0.6560924967523893]
stratum: exit0, 22.7s, scores=[0.6560924967523893]
```

### 2/train3_improve0_sol2.py

```text
SHA-256:30e5472a740f41c52c54eeb5a18844cfd90abfe716fe4f51fdb25b46282ed209
raw conversion scores:[0.6560405988610742]
check: exit0, 2.1s, scores=[]
skrub: exit0, 16.3s, scores=[0.6562088798051798]
stratum: exit0, 18.1s, scores=[0.6562088798051798]
```

### 2/train3_improve1_sol2.py

```text
SHA-256:f38d7a794ed2497fd3c54977c9357d600d882a8f3e3a2b24ddd5dcd6ec73b18c
raw conversion scores:[0.6589732681480299]
check: exit0, 2.3s, scores=[]
skrub: exit0, 22.7s, scores=[0.6600445178090228]
stratum: exit0, 21.4s, scores=[0.6600445178090228]
```

### 2/train3_improve3_sol2.py

```text
SHA-256:53cdc3cb4c5907ae2ef304cd80f4b5251f5d1e553338d51178cad7ad2ec6caab
raw conversion scores:[0.6575220169831547]
check: exit0, 2.3s, scores=[]
skrub: exit0, 27.4s, scores=[0.6575220169831547]
stratum: exit0, 24.2s, scores=[0.6575220169831547]
```

### 2/train3_improve4_sol2.py

```text
SHA-256:d134c2e9344ff4232bbabe7369a39c0991dea7870e2d604a49a13996dc6fb7b4
raw conversion scores:[0.6524722375954393]
check: exit0, 2.3s, scores=[]
skrub: exit0, 24.2s, scores=[0.6528586036567898]
stratum: exit0, 24.3s, scores=[0.6528586036567898]
```

### 2/train4_sol2.py

```text
SHA-256:42051d9ce9ac40233ec31b8c5d0dcb779544313f436937a04bffc67965afab60
raw conversion scores:[0.6589732681480299]
check: exit0, 2.2s, scores=[]
skrub: exit0, 23.0s, scores=[0.6600445178090228]
stratum: exit0, 20.2s, scores=[0.6600445178090228]
```

### ensemble/ensemble0.py

```text
SHA-256:bc120b9d90e5ee2ac0aa82ceb91e0bfa440065ff9a682be1d0010f73800da3ca
raw conversion scores:[0.6651721830755908]
check: exit0, 3.1s, scores=[]
skrub: exit0, 50.6s, scores=[0.6651721830755908]
stratum: exit0, 189.3s, scores=[0.6652161514430013]
```


## Correction ledgers

These implementation and boundary checks were recorded before centralized model scoring. Final-file model scores and engine statuses above supersede the handoff statuses.

### Branch1 dummy/filter/null corrections

# Approved branch-1 corrections handed off for stack expansion

Created exactly five new self-contained counterparts under `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/1/`. No original, raw converter output, or previously existing improved pipeline was edited.

| New counterpart | Approved correction completed |
| --- | --- |
| `init_code_1.py` | Replaced SplitwiseDummies with FrozenDummyEncoder: fit training dummy vocabulary/schema and retain training drop-first baseline at prediction. Source training values, dtypes, names and order retained. Missing/unseen inference categories map to the existing all-zero encoding. |
| `train0_3.py` | Replaced score-batch pd.get_dummies plus AlignDummyColumns with the same fitted FrozenDummyEncoder. Removed the added categorical fillna("nan") before astype(str); source pandas-3 missingness retained. |
| `train0_improve2.py` | Removed added categorical fillna(cat_fill) and obsolete cat_fill helper; kept string casting, object dtype for selector matching, fold-local OrdinalEncoder and source column order. |
| `train2_improve3.py` | Replaced fused BinaryColumnPruner with NonzeroVarianceColumns followed by UniqueBinaryColumns. Retained exact source X.var()>0 then X.T.drop_duplicates().T predicates, order and fitted selection. |
| `train4.py` | Removed added fillna("nan") before source string cast. Fold-local ordinal vocabulary, selection and schema retained. |

## Verification completed before root stack expansion

All five files import and build lazily without reading data or training predictive models. AST comparisons confirm the existing `GetXY`, `blend_predictions`, and `build_stacking_ensemble` definitions are unchanged wherever present. A raw-versus-new diff confirms edits are confined to the approved helper classes, their graph applications, the unauthorized null fills and explanatory comments.

Tiny feature checks passed:

- Both FrozenDummyEncoder implementations retain exact source training dummies across four mixed numeric/categorical, missing, numeric-only and all-missing-category cases, including feature dtypes/order/names and row indexes.
- Scored known/missing/unseen encodings use stored training categories. Encoding an existing scored row stays identical when another scored row is added. In the reviewed a/b/c versus scored b/c counterexample, b now keeps cat_b=True.
- Split variance/duplicate filters reproduce the source predicates on constant, duplicate, NaN-containing, all-missing, and empty feature frames; held-out row indexes/order remain intact.
- The three null-fill removals preserve source astype(str) missingness under pandas 3.0.2. A missing value stays distinct from a literal "nan" string.
- train2_improve3 graph inspection shows separate `Apply NonzeroVarianceColumns` and `Apply UniqueBinaryColumns` nodes, with no BinaryColumnPruner.

Checks and boundary evidence: `/tmp/mercedes-repair-branch1-extra-checks.json`; executable tiny checks: `/tmp/test_mercedes_branch1_extras.py`. The independent skrubify build/static check report is `/tmp/mercedes-repair-branch1-extra-build.json`.



### Branch2 initial/geometry/ablations

# Approved Mercedes-Benz branch-2 repairs: batch A

Created exactly eight new self-contained files under `skrubify_improve/2`. The agent originals, raw conversions, and previously existing improved files were not edited by this worker. The user approved the corresponding source-faithfulness and graph-visibility corrections before implementation.

## Shared verification

- All eight import/build under plain skrub and expose `pred`; build-only `skrubify --check` reports **zero errors**. Warnings are the intentional inner target-encoder folds and retained source external-test references, not extra model execution.
- Small feature-only checks reproduce the exact source label API path: direct pandas-Series fits preserve an observed NaN last, while the actual list-union fit coerces mixed strings/NaN to Unicode as sklearn does. `transform` uses the learned classes dtype before unknown fallback. Both literal `"nan"` and genuine missing values were included. Absent reference columns, empty reference, empty category frame, unknown labels, indexes and column order were checked.
- Both frequency encoders match source `value_counts(normalize=True)` on nonmissing values, including unequal per-column missingness and an external reference where source uses it.
- Both repaired OOF target encoders match an independently written source five-fold formula exactly on a shuffled/nonconsecutive-index fixture, including missing-group exclusion and unknown/missing prior fallback. Smoothing weight, fold count and seed remain unchanged.
- Missing-indicator selection includes test-only nulls, freezes the fitted columns, and excludes missingness found only in prediction rows.
- The recorded capped-cluster assembly was evaluated on independently supplied blocks with deliberately different duplicate values. It retains first-key order and last-key values. All three KMeans fits remain ancestors; no clustering was fitted in this worker's tests.
- AST comparisons show every final model-constructor argument unchanged from its raw counterpart. Outer split/scoring and variant labels remain unchanged. No predictive model fitting, CV scoring or Stratum execution was run by this worker; root owns serialized scoring.

Evidence: `/tmp/mercedes-repair-branch2a-checks.json`, `/tmp/check_mercedes_branch2a.py`, `/tmp/mercedes-repair-branch2a-build.log`.

## Per-file ledger

### ablation_0_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/ablation_0_sol2.py`

Removed the added raw-category missing-token fill. Replaced the ordinal approximation with the exact source Series LabelEncoder missing-last semantics. Source variant labels, branch parameters, .5/.5 blend, and existing explicit early-stopping leak fix remain.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### ablation_2_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/ablation_2_sol2.py`

Coalesced capped-cluster names with first insertion order and last values, retaining all three KMeans fit nodes. Used the source Series LabelEncoder path, including a distinct trailing NaN class and the existing unknown-code zero fallback. Preserved all four variants and model parameters.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); recorded_capped_cluster_assembly: passed (first insertion order, last values; independent input blocks retained); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### ablation_3_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/ablation_3_sol2.py`

Split constant selection and duplicate selection into separate fitted nodes. Removed added category imputation from frequency/target/OHE/native branches, and reproduced the source Series LabelEncoder path. Preserved per-category frequency/target column interleaving and all four variants.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### train2_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_sol2.py`

Restored external test categories in the exact source list(set(train).union(set(test))) label call. Removed raw/OHE category fills. Preserved the source list-to-Unicode coercion separately from native missingness. Coalesced geometry names with first order/last values, retaining three cluster fits.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); recorded_capped_cluster_assembly: passed (first insertion order, last values; independent input blocks retained); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### train2_improve0_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_improve0_sol2.py`

Removed both train and test categorical fills from native/OHE branches. Replaced UnionLabelEncoder encoded_missing=-2 with exact source list-union dtype/coercion, falling back to the source Series call only where the test lacks a column. Preserved test vocabulary, four projection nodes, and numeric/row-summary behavior.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### train2_improve2_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_improve2_sol2.py`

Restored external test label vocabulary through the source list-union call. Removed added raw categorical fill. Added source DMatrix construction to the XGBoost adapter while retaining all-rounds prediction. Numeric power/rank/bin/variance/pair feature recipes and model constructors unchanged.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); native_matrix: DMatrix override present; no predictive fit run; model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### train2_improve3_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_improve3_sol2.py`

Restored source normalized frequency maps on outer-training plus test, with per-column nonmissing denominators. Restored test category pairs in label vocabularies and exact list-union coercion. Removed category fill; preserved missing pair propagation. Fitted/froze missing-indicator eligibility on outer-training OR test nulls, with recorded indicator arithmetic. Restored native DMatrix and capped-cluster first-order/last-value coalescing while keeping all three fits.

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); frequency_source_parity: passed (missing, literal nan, per-column nonmissing denominator, optional reference); target_encoder_source_parity: passed (5-fold OOF values/order/index, missing and unknown prior fallback); indicator_scope: passed (outer-training OR test nulls, frozen for scored rows); recorded_capped_cluster_assembly: passed (first insertion order, last values; independent input blocks retained); native_matrix: DMatrix override present; no predictive fit run; model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

### train2_improve4_sol2.py

Path: `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/train2_improve4_sol2.py`

Restored external test list-union label vocabulary. Removed raw/OHE/frequency/target missing-token fill. Frequency normalization now excludes missing in each column; target groups drop missing and use the original global-prior fallback. Preserved separate hygiene fits, feature block ordering, and the final two-model scored path (the unused four-model source OOF blend remains omitted).

Checks: build: passed; label_encoder_source_parity: passed (Series, mixed list union, absent test column, empty reference, unknown and empty frame); frequency_source_parity: passed (missing, literal nan, per-column nonmissing denominator, optional reference); target_encoder_source_parity: passed (5-fold OOF values/order/index, missing and unknown prior fallback); model_constructor_boundary: unchanged AST arguments.

Model scores and engine statuses are recorded above.

## Source missing-value distinction

The earlier audit's generic Series example does not apply literally to every source label branch. Source list-union label fitting coerces NaN and a literal `"nan"` to the same Unicode label; native CatBoost, OHE, frequency and string-pair branches can still preserve their raw NaN. The new files reproduce these different source paths explicitly instead of adding a shared category fill. An actual missing raw category can therefore preserve the source CatBoost error behavior; no new imputation policy was added.

## Stratum boundary

No engine-specific workarounds were introduced. The new capped-cluster assembly intentionally builds the source's repeated-key result through a recorded concatenation followed by last-occurrence selection and first-order reindexing. A scheduler that requires unique intermediate column names could reject the intermediate duplicate-name frame for capped small-row inputs. That is a potential Stratum-only mechanism, not an observed failure from this worker, and should be documented/reproduced if root observes it rather than changing the faithful plain-skrub plan.


### Branch2 later features

# Mercedes-Benz approved repairs: branch 2 batch B

Five new self-contained files were created under `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/2/`. Originals, raw converter files, and pre-existing improved files were not edited. The original/raw SHA-256 values for these five pairs were checked against `/tmp/mercedes-review/results.json` and remain unchanged.

| File | Approved corrections implemented | Structural check | Boundary evidence | Predictive-model scoring |
| --- | --- | --- | --- | --- |
| `train3_improve0_sol2.py` | Restore external test vocabulary with the same first-five categorical pair columns; remove added category and pair null fills; restore native DMatrix construction while retaining all-round prediction | Builds, 61 nodes, zero errors | Exact source list-union LabelEncoder parity, test-only levels, null/literal `nan`, unknown fallback, row indexes; pair names/order/missing propagation; native DMatrix factory type | Root owns serialized scoring; none run by this reviewer |
| `train3_improve1_sol2.py` | Restore external test counts and code vocabulary; separate numeric constant and duplicate filters | Builds, 62 nodes, zero errors | Source label/count parity including null dropna and test-only levels; source tuple-key filter parity including int/float duplicates, NaN columns, constants and retained order | Root owns serialized scoring; none run by this reviewer |
| `train3_improve3_sol2.py` | Restore external test vocabulary after the fold-fitted hygiene; preserve the existing train-only frequency and OHE scopes | Builds, 66 nodes, zero errors | Source label parity, null/literal distinction, unknown fallback and shuffled indexes; unchanged normalized-frequency calculation matches source `value_counts(normalize=True)` missing-value denominator | Root owns serialized scoring; none run by this reviewer |
| `train3_improve4_sol2.py` | Restore external test vocabulary with the same first-ten categorical pair columns; remove added category null fill | Builds, 67 nodes, zero errors | Source list-union LabelEncoder parity and pair order/missing propagation; train-only frequency/target-map scopes retained | Root owns serialized scoring; none run by this reviewer |
| `train4_sol2.py` | Restore external test counts and code vocabulary; separate numeric constant and duplicate filters; remove category null fill; restore native DMatrix construction while retaining all-round prediction | Builds, 61 nodes, zero errors | Source label/count parity, missing excluded from counts, test-only levels, unknown-to-zero stage preserved; tuple-key filters and DMatrix factory type | Root owns serialized scoring; none run by this reviewer |

## Shared mechanics and preserved behavior

- Both reads remain recorded. The documented `test.csv` read replaces the environment-only exists guard; test prediction/submission code stays omitted. The reference table is never used as scored rows or targets.
- Fitted category transformers receive external frames through explicit `fit_transform_kwargs={"test_values": ...}` and matching `fit_transform` signatures. They fit on outer-training plus external test categories/counts. The marked X remains the only source of training-file rows, so scored holdout rows do not enter learned state.
- Test interaction columns use exactly the source name/order recipes and are selected using the corresponding fold-fitted categorical schema.
- `FoldReferenceLabelEncoder` matches the source's exact `LabelEncoder.fit(list(set(train_strings).union(set(test_strings))))` path. This matters for pandas 3 missing values: sklearn coerces the mixed list to its Unicode classes dtype; missing can then receive the same code as a literal `nan`. Fitting `LabelEncoder` to a concatenated pandas string Series instead would create a separate missing class and change source semantics. The adapter reproduces class-dtype conversion at transform while retaining the raw conversion's fold-local unknown sentinel. This code-path-specific mapping does **not** fill the native CatBoost category values or include nulls in count maps.
- The source count maps use `value_counts` with its default null exclusion; new combined count transformers preserve that behavior and return zero for missing/unseen lookups. Source normalized-frequency maps remain training-only in `train3_improve3` and `train3_improve4`.
- Numeric constant removal and tuple-equivalent duplicate detection are separate graph estimator nodes in `train3_improve1` and `train4`. The raw plan's NaN comparison boundary is retained.
- Original model, projection, scaler and cluster constructor ASTs match the raw conversions exactly across all five files. No estimator thread setting changed. Inner GetXY budgets, seed42/fraction.2, stopping patience50, prediction blends and R² scoring remain unchanged.
- `_create_dmatrix` is added only where native matrix construction had been lost; predictions still use every retained tree. The existing native XGBoost adapters in the other three files remain unchanged.
- No Stratum-specific workaround was added.

## Verification artifacts

`/tmp/mercedes-review/check_branch2b_features.py` imports the lazy plans and runs only tiny encoder/count/filter/pair assertions and native DMatrix construction. It does not fit a predictive model or decomposition. All assertions passed. Evidence is in `/tmp/mercedes-review/branch2b_feature_checks.log` and `branch2b_feature_checks.json`.

`/tmp/mercedes-review/branch2b_constructor_checks.txt` records the successful constructor-AST comparison.

The `skrubify --check` build/static validator accepted all five files with zero errors. Warnings are expected: legitimate external test-reference reads, and the existing OOF target-encoder internal loop in `train3_improve4`. No data were read or models fitted during those build checks.

Root must attach serialized plain-skrub score results and source-delta explanations before declaring the five corrected plans fully verified.


### Independent stack/graph review

# Independent review of the visible stacking graph

Reviewed `/tmp/mercedes-repair/visible_stack.py` in full, the four representative source builders, and installed sklearn's `_BaseStacking.fit`, `StackingRegressor.fit`, `_concatenate_predictions`, and `ColumnTransformer._hstack`. Imported four corrected plans and inspected their graphs without reading data or training/scoring models.

**No in-scope algorithmic defect found.** This is a static/build/graph conclusion; root's serial execution remains necessary to establish runtime and numerical agreement.

## Native stacking semantics retained

- Source stacks use integer `cv=5`. Native sklearn resolves this regression CV to non-shuffled KFold; `_StackFold` uses the same fold count, ordering and positional slicing. Reassembled OOF predictions are restored by original training position, including when dataframe index labels are unsorted.
- Full-training base-member fits are distinct from the five inner OOF fits. The full-member fit placeholders are discarded by `_StackOOF`; prediction uses the fitted full-training members. No full-member training prediction is substituted for OOF training input.
- Inner preprocessing receives its own training rows and target, calls each transformer's `fit_transform`, and applies that fitted transform to its own validation rows. Pipeline order and FeatureUnion branch order are preserved. Each library model is cloned for each required fit.
- ColumnTransformer selectors are learned on the fitting frame, frozen for validation, and ordered as original transformer branches followed by remainder. Explicit dropped columns are excluded from remainder. Empty selected branches skip fitting, matching native behavior. Dense concatenation preserves the tested numeric/mixed-block dtype behavior.
- The meta matrix receives base predictions in estimator order; passthrough X is appended after choosing OOF versus full-member output. The same final estimator is cloned and receives the same raw numerical target values. No source model hyperparameters were changed.
- `_StackPairTransform`, `_StackOptionalTransform`, and `_StackModel` each fit exactly one estimator. Pipeline, FeatureUnion and ColumnTransformer objects are dispatched recursively at graph construction; they are not fitted inside those adapters. Native ElasticNetCV/LassoCV/RidgeCV remain model estimators, including their intrinsic hyperparameter CV.

Native `StackingRegressor` normalizes y to a one-dimensional ndarray whereas graph adapters receive pandas Series on these plans; each source library estimator accepts both, positional indexing is preserved, and no numerical target transformation is introduced. This is an API-container difference, not a changed target or split.

## Representative graph evidence

| Corrected plan | Graph text lines | Full + OOF base-model nodes | Stack projection nodes | RobustScaler nodes | Remaining fitted composite nodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1/train0.py` | 315 | 30 = 5 × 6 fits | 0 | 12 | 0 |
| `1/train1.py` | 2,767 | 36 = 6 × 6 fits | 144 = 4 projections × 6 members × 6 fits | 18 | 0 |
| `2/init_code_4_sol2.py` | 230 | 12 = 2 × 6 fits | 12 = PCA per member × 6 fits | 12 | 0 |
| `ensemble/ensemble0.py` | 433 | 36 = 6 × 6 fits | 0 within stack | 18 | 0 |

“Composite” here means an applied StackingRegressor, Pipeline, FeatureUnion, or ColumnTransformer. None appears as an applied estimator in these graphs. Ensemble0's independent outer feature projections remain separate learned adapters; the table's projection column refers to the stack's inner preprocessing. Its two standalone boosters also remain independent graph nodes.

Graph counts and complete applied-estimator name counts: `/tmp/mercedes-repair/review-stack-graph-evidence.json`.

## Constructor boundary audit across all 35 expanded files

Compared raw conversion versus corrected counterpart AST constructor calls for boosters, sklearn models, decomposition families, scalers, feature selectors and StackingRegressor, normalizing clone-only CatBoost subclass names. **35/35 have identical constructor multisets and keyword/positional arguments.** The helper clones the existing configured instances; it does not invent estimator configurations.

Evidence: `/tmp/mercedes-repair/review-stack-param-evidence.json`.

## Scope limits, not current corpus defects

The helper is specialized to the source corpus: explicit integer inner CV, dense features, default sklearn output containers, and ColumnTransformer list/callable column selections. Scalar ColumnTransformer column specs would need native 1-D Series selection rather than the helper's list-based 2-D selection; sparse feature blocks, custom/default `cv=None`, or configured pandas output containers would need separate support before reusing this helper beyond these builders. No reviewed source stack requires these unsupported forms.

This worker performed no scoring or predictive-model fitting and edited none of the corrected pipeline files.


### Source worker-policy review

# Native stack worker-context audit

Installed joblib **1.5.3** reports **24 CPUs** and `effective_n_jobs(-1) == 24`. The parent has two OpenBLAS pools and two OpenMP pools, each configured for 24 threads. No predictive model was fitted or scored during this audit.

## Exact source policy

`joblib/_parallel_backends.py:221` (`ParallelBackendBase._prepare_worker_env`) computes:

```python
explicit_n_threads = self.inner_max_num_threads
default_n_threads = max(cpu_count() // n_jobs, 1)
for var in self.MAX_NUM_THREADS_VARS:
    if explicit_n_threads is None:
        var_value = os.environ.get(var, default_n_threads)
    else:
        var_value = explicit_n_threads
    env[var] = str(var_value)
```

The variables are OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, VECLIB_MAXIMUM_THREADS, NUMBA_NUM_THREADS and NUMEXPR_NUM_THREADS. An explicit per-variable parent value is preserved unless joblib `inner_max_num_threads` explicitly overrides it. LokyBackend.configure passes this mapping when creating the worker executor. With the current unset variables and `n_jobs=-1`, all seven become **1**, because `max(24 // 24, 1) == 1`. This uses the effective pool size, not the number of submitted base-estimator tasks. Joblib additionally sets ENABLE_IPC=1 when absent.

Source references are installed package code under `/home/tim/mle-trajectories/.venv/lib/python3.14/site-packages/`:

- `joblib/_parallel_backends.py:221`: worker environment.
- `joblib/_parallel_backends.py:610`: Loky executor construction with that environment.
- `joblib/_parallel_backends.py:208`: default nested backend policy.
- `joblib/parallel.py:1457`: dispatch creates BatchedCalls with `backend.get_nested_backend()`.
- `joblib/parallel.py:603`: BatchedCalls enters `parallel_config(backend=..., n_jobs=...)`.
- `joblib/_parallel_backends.py:284`: SequentialBackend always reports one effective job.
- `sklearn/ensemble/_stacking.py:155`: native full-member fits and cross_val_predict dispatch.
- `sklearn/ensemble/_stacking.py:292`: native full-member prediction is a plain list comprehension in the parent.

## Important correction: full-member prediction is in the parent

Native `_BaseStacking._transform` directly calls `est.predict(X)` for each saved full-training estimator. It does **not** dispatch prediction through Parallel. Consequently each full pipeline's inference-time preprocessing and final model prediction execute in the parent context. Native final-meta fitting and prediction also execute in the parent.

The source execution contexts are:

| Work | Library pool policy | Active nested joblib backend |
| --- | --- | --- |
| Outer preprocessing before the stack | parent, currently 24 | parent backend |
| Full member preprocessing fit_transform and base-model fit | loky worker policy, currently 1 | ThreadingBackend, nesting level 1 |
| Inner OOF preprocessing fit_transform/validation transform and model fit/predict | same worker library policy, currently 1 | SequentialBackend, nesting level 2 |
| Full member preprocessing transform and prediction on scored rows | parent, currently 24 | parent backend |
| Final meta-model fit and prediction | parent, currently 24 | parent backend |

The OOF chain is native outer Parallel → worker cross_val_predict → nested threading Parallel → fold `_fit_and_predict`. That extra level means a model's own joblib calls inside an OOF fit see SequentialBackend. This matters for original ExtraTrees(n_jobs=-1), not just BLAS reductions: leaving the expanded node in the parent's loky backend can spawn processes where the original used nested threads or sequential fitting.

LightGBM maps `n_jobs=None` to the physical CPU count itself (`lightgbm.sklearn.LGBMModel._process_n_jobs`); restoring the worker context is not permission to change estimator n_jobs/thread_count arguments. Native explicit library thread settings may override a runtime OpenMP default, just as in the original worker.

## Suggested faithful node-specific implementation

Derive the policy from the actual source stack's joblib backend and effective `blueprint.n_jobs`. For the current default loky source, use `_prepare_worker_env` to obtain the per-library policy; map each loaded threadpool **prefix** to its corresponding OpenBLAS/MKL/BLIS/OMP variable, rather than applying one arbitrary uniform limit. Enter threadpoolctl limits and the correct nested `parallel_config` only around the relevant library operations, restoring the parent context afterward. If the source backend is threading/sequential, do not invent loky worker environment limits.

- `_StackPairTransform.fit_transform`: inner OOF context around both fit_transform and validation transform.
- Every nonpaired full-training transform fit_transform: full-member worker context. Currently direct `.skb.apply(_clone(estimator))` calls need a one-estimator adapter to establish that fit-only context while leaving its prediction transform in the parent.
- `_StackOptionalTransform.fit_transform`: full-member worker context; its transform stays in the parent.
- `_StackModel.fit_transform(oof=False)`: full-member worker context around fit only.
- `_StackModel.fit_transform(oof=True)`: inner OOF worker context around fit and validation prediction.
- Full-member `.transform`/`.predict` and final meta-model application: parent context, untouched.

This restores the original configured execution environment while exposing graph nodes; it does not add a chosen tuning/thread limit. Public estimator constructor arguments remain unchanged. Preserve explicit environment values individually and any configured joblib inner_max_num_threads override. If noninteger OpenMP thread-list environment syntax is supported in future sessions, treat its semantics separately rather than parsing the entire string as one integer.

## Read-only context probe

A no-model probe constructed the source-derived prefix limits, entered the full-member nested backend, and checked loaded pools: both OpenBLAS and both OpenMP pools became 1, then all restored to their original 24 after exit. The OOF nested backend was SequentialBackend(nesting_level=2), with effective_n_jobs(-1)==1. An explicit OPENBLAS_NUM_THREADS=7 was preserved by joblib while other unset variables retained the calculated default.

Evidence: `/tmp/mercedes-repair/review-worker-context-evidence.json`.

The observed score differences are consistent with altered numerical execution context, but their resolution remains for root's controlled serial diagnostic; this audit does not claim that a particular context patch already reproduces a score.

