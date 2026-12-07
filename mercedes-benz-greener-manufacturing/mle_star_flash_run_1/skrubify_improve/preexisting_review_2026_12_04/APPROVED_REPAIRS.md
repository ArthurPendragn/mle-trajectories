# Approved repairs to the 14 rejected pre-existing plans

> **Scoring acceptance superseded (2026-12-07):** successful execution and the feature/model repairs below remain valid for their saved file identities. The pooled-versus-mean R² adaptation was not authorized; acceptance claims relying on it are superseded by the [scoring repair](../scoring_review_2026_12_07/README.md).

The user approved the fixes identified in the [22-file review](README.md). These
repairs change only the fourteen rejected improved scripts. The eight accepted
scripts and every original/raw conversion remain unchanged. The readable
pipeline structure and existing leakage corrections are preserved; no inner CV
was unrolled further. Stratum was not run, following the task-specific criteria.

**Completed: all 14 repaired plans build and score successfully on plain skrub.** Combined with the unchanged eight accepted plans, **all 22 plans in this review now pass the task criteria**. The table and detailed semantic findings in the initial review are historical.

## Repairs

- **Raw missing-category semantics:** removed the added literal-`"nan"` fills in
  the eleven affected plans, preserving genuine pandas missingness for native
  categorical inputs, one-hot encoding, counts, group keys and pair strings.
- **Source label encoding:** compact per-column LabelEncoder helpers reproduce
  each source branch while excluding scored rows from fitting. Source Python
  union/concatenation lists coerce missing values to the literal string inside
  that encoder; a source Series-only branch retains a separate missing label.
  The helpers preserve this distinction, assign `-1` to genuinely unseen labels,
  retain empty schemas, and prevent long unknown strings from truncating to a
  known prefix. This is specific encoder conversion, not global raw imputation.
- **External test references:** restored recorded test input where missing in
  train2/train3. For train3 it supplies the label vocabulary. For train2 it also
  supplies category frequencies/counts/pair frequencies and the raw nonconstant
  group-key selector. Group mean/std values, imputation, scaling, OHE and SVD
  remain fitted on outer training rows only. Missing test columns follow the
  source's concatenation/guarded-vocabulary behavior.
- **Native XGBoost:** restored ordinary DMatrix construction in the three
  train0 AllTreesXGB adapters and train3_sol2. Existing full-booster prediction,
  seeds, hyperparameters, evaluation ordering, patience and round limits remain.
- **Conditional source branches:** restored improve3's initial categorical
  predicate plus appended nonnumeric columns in source order, including its
  direct-test-column requirements. Fixed artificial missing labels from inner
  test reindexing in improve2/4. Removed train2's invented one-column SVD
  passthrough; it now attempts the same native operation as the source.

These are the approved semantic corrections. At this review's recorded revision,
five-fold scripts still substituted mean-fold R² for the original's pooled OOF
R². That substitution was subsequently rejected and corrected in the
[2026-12-07 scoring repair](../scoring_review_2026_12_07/README.md). Historical
scores below include that defect as well as the identified leakage fixes.

## Validation

All model/scaler/splitter/early-stopping/objective call configurations were
compared by AST against the pre-repair snapshots and are unchanged, normalizing
only the train3 XGBoost adapter's descriptive rename. Exactly fourteen Python
files changed; all other **227** Python files in the protected snapshot match
their hashes. Both input CSV hashes are unchanged.

Three feature probes ran serially before scoring, with no main predictive-model
fits in those probes:

- **train0:** direct original LabelEncoder comparisons for true missing/literal
  `nan`, both test-present and absent branches, unseen values, empty schemas and
  long-label prefix collisions. Actual inner/outer vocabulary wiring is tested
  with unrelated projections stubbed. Source categorical predicate and appended
  order, missing-test-column behavior, ordinary DMatrix dispatch and untruncated
  Booster prediction all pass.
- **train1/train2:** direct label comparisons for all seven plans, null-preserving
  frequency/group/pair operations, missing test columns, test-only levels and
  raw category selection. Test rows can select a key without contributing to
  its train-only group values. Source and plan both fail on the original
  unsupported one-column SVD case. Full-data train2 training matrices and heldout
  engineered features match the source calculations on permitted fit rows:
  2,693 training, 674 heldout, 842 reference rows, 540 feature columns.
- **train3:** direct source label/OHE/group/pair behavior and DMatrix dispatch.
  Exact original preprocessing prefixes, refitted on the same permitted outer
  training rows, match both plans' matrices in values, column order and dtypes
  (417 and 470 columns respectively, numeric tolerance `1e-10`).

The probes and their outputs are retained under [probes](probes/) and [logs](logs/).
Full-data predictive scoring then ran sequentially for each exact final file,
using the same external two-thread environment as the initial review. No
estimator thread arguments were changed. The originals were not rerun: their
previous full-data results remain valid for the unchanged source/input hashes.

## Full-data score results

R² values below compare each repaired plan with its pre-repair improved version.
The original score is retained for context; equality with a leaky original is
not an acceptance requirement.

| Improved path | Before repair | After repair | Original | Build/run |
| --- | ---: | ---: | ---: | --- |
| [2/train0_2_sol2.py](../2/train0_2_sol2.py) | 0.6578511238997671 | 0.6578511238997671 | 0.6604889494529637 | pass |
| [2/train0_3_sol2.py](../2/train0_3_sol2.py) | 0.6510138865479758 | 0.6510138865479758 | 0.6519401294380511 | pass |
| [2/train0_improve2_sol2.py](../2/train0_improve2_sol2.py) | 0.5619860657402811 | 0.5619860657402811 | 0.5582640346585899 | pass |
| [2/train0_improve3_sol2.py](../2/train0_improve3_sol2.py) | 0.5630046919823426 | 0.5630046898652219 | 0.5575167015795169 | pass |
| [2/train0_improve4_sol2.py](../2/train0_improve4_sol2.py) | 0.5635427374919538 | 0.5635427374919538 | 0.5596938648114431 | pass |
| [2/train1_improve0_sol2.py](../2/train1_improve0_sol2.py) | 0.6589816051876786 | 0.6589816051876786 | 0.6601930166744177 | pass |
| [2/train1_improve1_sol2.py](../2/train1_improve1_sol2.py) | 0.6574344972442718 | 0.6574344972442718 | 0.6587165010137918 | pass |
| [2/train1_improve2_sol2.py](../2/train1_improve2_sol2.py) | 0.6560924967523893 | 0.6560924967523893 | 0.6602550432398859 | pass |
| [2/train1_improve3_sol2.py](../2/train1_improve3_sol2.py) | 0.6545825214343949 | 0.6545825214343949 | 0.6564389018107304 | pass |
| [2/train1_improve4_sol2.py](../2/train1_improve4_sol2.py) | 0.6533403988291333 | 0.6533403988291333 | 0.6559633163838208 | pass |
| [2/train1_sol2.py](../2/train1_sol2.py) | 0.6567492885181495 | 0.6567492885181495 | 0.6594881306059024 | pass |
| [2/train2_improve1_sol2.py](../2/train2_improve1_sol2.py) | 0.6581155141969232 | 0.6585415265408965 | 0.6602168062099822 | pass |
| [2/train3_improve2_sol2.py](../2/train3_improve2_sol2.py) | 0.6564341198197354 | 0.6564341198197354 | 0.6606732205306493 | pass |
| [2/train3_sol2.py](../2/train3_sol2.py) | 0.6560924967523893 | 0.6560924967523893 | 0.6602550432398859 | pass |

The eight null-only repairs preserve their current null-free-input scores
exactly. Restoring train2's test-reference features changes its R² by about
`+0.000426`. Other repaired paths can retain the same score despite corrected
features or matrix construction; the source/feature probes, rather than score
agreement alone, establish those fixes. Tiny native score differences are
reported without claiming an isolated cause.

## Reproduction and identities

[repair_results.json](repair_results.json) records before/after/source hashes,
complete scoring output summaries, build findings, model-call audit, unchanged
accepted-file identities and feature-probe hashes. The earlier
[results.json](results.json) retains the pre-repair audit and original runs.

Run the probes from the repository root, one at a time:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 LOKY_MAX_CPU_COUNT=2
export MPLCONFIGDIR=/tmp/mpl-mercedes
.venv/bin/python mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/preexisting_review_2026_12_04/probes/feature_train0.py.txt
.venv/bin/python mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/preexisting_review_2026_12_04/probes/feature_train1.py.txt
.venv/bin/python mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/preexisting_review_2026_12_04/probes/feature_train3.py.txt
```

The text-extension probe files are ordinary Python; the extension prevents them
from being counted as converted pipeline scripts. Each repaired pipeline can
then be scored directly from the dataset directory with its existing main block,
or through the validation command in the initial review.
