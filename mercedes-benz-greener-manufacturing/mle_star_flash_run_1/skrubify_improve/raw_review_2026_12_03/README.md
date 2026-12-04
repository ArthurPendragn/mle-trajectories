# Mercedes-Benz raw-conversion review — 2026-12-03

> **Approved repairs completed.** All 49 new corrected counterparts pass plain-skrub scoring. The findings below describe the preserved raw converter outputs. See [final implementation and validation results](APPROVED_REPAIRS.md) and the [confirmed Stratum reproducer](stratum_false_branch.md).

Coverage: **55** raw conversions without an improved counterpart; **26** existing improvements and **4** converter attempt artifacts excluded. Complete execution checks: **55/55**. Current verdicts: **6 ACCEPT**, **49 REJECT**.

Scope follows the user’s override: plain skrub is required. A Stratum-only failure is documented with a self-contained end-to-end reproducer and does not trigger a compatibility rewrite. Originals, raw converter outputs, and existing improved Python files were not edited.

Runtime: **55** plain-skrub scripts and **55** Stratum scripts scored successfully so far. The data are the complete on-disk input: 3,367 train rows and 842 external test-reference rows. Every original uses the 80/20 seed-42 split (2,693 training, 674 scored); ablations retain their exact variant sets.

Detailed reviews: [branch 1 initial/train0/train1/ablations](branch1_base.md), [branch 1 train2/train3/train4](branch1_later.md), [branch 2 and ensemble0](branch2.md). Each pipeline section includes source/plan snippets, allowed leak fixes, differences and proposed corrections. [Runtime evidence](runtime_evidence.md) records commands, versions, input/file hashes, status and score output; [graph evidence](graph_evidence.md) records the first batch’s build-only inspection.

## Findings

- **35 pipelines hide preprocessing inside native stacks.** Expose the original inner-fold preprocessing/model branches and separate full-training inference branches. Preserve default unshuffled inner KFold, model settings and matrix order; moving preprocessing ahead of inner folds changes the computation.
- **2 retain scored-batch dummy-encoding leakage:** `1/init_code_1.py`, `1/train0_3.py`. Fit the vocabulary and dropped baseline on training rows and freeze them at scoring.
- **10 delete legitimate external test vocabularies or counts.** Remove scored-row contributions while retaining the external test reference. This changes actual feature values: test-only X0 level `ac` shifts 42 training-level codes; test-only X2 level `j` shifts 12. `2/train2_improve3_sol2.py` also loses test-null participation in missing-indicator eligibility.
- **4 change native XGBoost DMatrix training to QuantileDMatrix:** `2/train2_improve2_sol2.py`, `2/train2_improve3_sol2.py`, `2/train3_improve0_sol2.py`, `2/train4_sol2.py`. Restore native matrix construction and retain all-round prediction behavior.
- **4 fuse independent learned filters:** `1/train2_improve3.py`, `2/ablation_3_sol2.py`, `2/train3_improve1_sol2.py`, `2/train4_sol2.py`. Split them into separate nodes in the source order.
- **2 lose capped-cluster dictionary coalescing:** `2/ablation_2_sol2.py`, `2/train2_improve3_sol2.py`. Repeated actual-k column names must have source dictionary semantics. This is a small-row boundary defect, not an observed full-input score effect.
- **13 change missing-category semantics:** `1/train0_3.py`, `1/train0_improve2.py`, `1/train4.py`, and ten branch-2 files add a literal null fill absent from their sources. Under pandas 3 this can merge missing values with the literal category `nan`, alter pair strings/counts, and change ordinal codes. Preserve source conversions, missing-code mappings and aggregate null behavior. [Feature-only counterexamples](missing_category_evidence.md); no current null-free-data score effect is claimed.

These categories overlap. Numerical agreement does not clear a leak, feature mismatch, or hidden preprocessing. An independent second review confirmed the branch-2 filter findings.

The accepted full-table-to-fold-local ordinal correction has a concrete effect: **2,240 training entries** change code, and **501 of 674 scored rows** have at least one changed code. Only five scored rows contain an unseen level; removing those levels also shifts many known codes. [Read-only vocabulary evidence](ordinal_vocabulary_evidence.md) explains why small vocabulary changes can move a stack score. It does not claim complete model-input equality or predict the size of the score delta.

## Per-pipeline verdicts

| Raw path within skrubify | Verdict | Plain skrub | Stratum | Findings / detail |
| --- | --- | --- | --- | --- |
| `1/ablation_0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1ablation_0py--reject) |
| `1/ablation_1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1ablation_1py--reject) |
| `1/ablation_2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1ablation_2py--reject) |
| `1/ablation_3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1ablation_3py--reject) |
| `1/init_code_1.py` | **REJECT** | pass | pass | [Scored-batch dummy-encoding leak remains](branch1_base.md#1init_code_1py--reject) |
| `1/init_code_2.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch1_base.md#1init_code_2py--accept) |
| `1/init_code_3.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch1_base.md#1init_code_3py--accept) |
| `1/init_code_4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1init_code_4py--reject) |
| `1/train0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0py--reject) |
| `1/train0_0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_0py--reject) |
| `1/train0_1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_1py--reject) |
| `1/train0_3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack; Scored-batch dummy-encoding leak remains; Added missing-string fill changes semantics](branch1_base.md#1train0_3py--reject) |
| `1/train0_improve0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_improve0py--reject) |
| `1/train0_improve1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_improve1py--reject) |
| `1/train0_improve2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack; Added missing-string fill changes semantics](branch1_base.md#1train0_improve2py--reject) |
| `1/train0_improve3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_improve3py--reject) |
| `1/train0_improve4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train0_improve4py--reject) |
| `1/train1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1py--reject) |
| `1/train1_improve0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1_improve0py--reject) |
| `1/train1_improve1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1_improve1py--reject) |
| `1/train1_improve2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1_improve2py--reject) |
| `1/train1_improve3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1_improve3py--reject) |
| `1/train1_improve4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_base.md#1train1_improve4py--reject) |
| `1/train2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train2py--reject) |
| `1/train2_improve0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train2_improve0py--reject) |
| `1/train2_improve1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train2_improve1py--reject) |
| `1/train2_improve2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train2_improve2py--reject) |
| `1/train2_improve3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack; Variance and duplicate filters fused](branch1_later.md#1train2_improve3py--reject) |
| `1/train2_improve4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train2_improve4py--reject) |
| `1/train3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3py--reject) |
| `1/train3_improve0.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3_improve0py--reject) |
| `1/train3_improve1.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3_improve1py--reject) |
| `1/train3_improve2.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3_improve2py--reject) |
| `1/train3_improve3.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3_improve3py--reject) |
| `1/train3_improve4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack](branch1_later.md#1train3_improve4py--reject) |
| `1/train4.py` | **REJECT** | pass | pass | [Preprocessing hidden inside stack; Added missing-string fill changes semantics](branch1_later.md#1train4py--reject) |
| `2/ablation_0_sol2.py` | **REJECT** | pass | pass | [Added categorical missing-value fill](branch2.md#2ablation_0_sol2py--reject) |
| `2/ablation_2_sol2.py` | **REJECT** | pass | pass | [Capped KMeans dictionary semantics lost](branch2.md#2ablation_2_sol2py--reject) |
| `2/ablation_3_sol2.py` | **REJECT** | pass | pass | [Two learned feature filters fused in one node; Added categorical missing-value fill](branch2.md#2ablation_3_sol2py--reject) |
| `2/init_code_1_sol2.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch2.md#2init_code_1_sol2py--accept) |
| `2/init_code_2_sol2.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch2.md#2init_code_2_sol2py--accept) |
| `2/init_code_3_sol2.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch2.md#2init_code_3_sol2py--accept) |
| `2/init_code_4_sol2.py` | **REJECT** | pass | pass | [Legitimate test vocabulary removed; Preprocessing hidden inside the native stack](branch2.md#2init_code_4_sol2py--reject) |
| `2/train0_0_sol2.py` | **ACCEPT** | pass | pass | [Only accepted leak fixes; see score explanation](branch2.md#2train0_0_sol2py--accept) |
| `2/train2_improve0_sol2.py` | **REJECT** | pass | pass | [Added categorical missing-value fill](branch2.md#2train2_improve0_sol2py--reject) |
| `2/train2_improve2_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed; Native DMatrix training representation changed; Added categorical missing-value fill](branch2.md#2train2_improve2_sol2py--reject) |
| `2/train2_improve3_sol2.py` | **REJECT** | pass | pass | [Legitimate test frequencies and label vocabulary removed; Missing-indicator eligibility drops test nulls; Native DMatrix training representation changed; Capped-cluster dictionary coalescing lost; Added categorical missing-value fill](branch2.md#2train2_improve3_sol2py--reject) |
| `2/train2_improve4_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed; Added categorical missing-value fill](branch2.md#2train2_improve4_sol2py--reject) |
| `2/train2_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed; Added categorical missing-value fill](branch2.md#2train2_sol2py--reject) |
| `2/train3_improve0_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed; Native DMatrix training representation changed; Added categorical missing-value fill](branch2.md#2train3_improve0_sol2py--reject) |
| `2/train3_improve1_sol2.py` | **REJECT** | pass | pass | [Legitimate test counts and vocabulary removed; Independent numeric filters fused](branch2.md#2train3_improve1_sol2py--reject) |
| `2/train3_improve3_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed](branch2.md#2train3_improve3_sol2py--reject) |
| `2/train3_improve4_sol2.py` | **REJECT** | pass | pass | [Legitimate test label vocabulary removed; Added categorical missing-value fill](branch2.md#2train3_improve4_sol2py--reject) |
| `2/train4_sol2.py` | **REJECT** | pass | pass | [Legitimate test counts and label vocabulary removed; Independent numeric filters fused; Native DMatrix training representation changed; Added categorical missing-value fill](branch2.md#2train4_sol2py--reject) |
| `ensemble/ensemble0.py` | **REJECT** | pass | pass | [Linear preprocessing remains hidden inside stack members](branch2.md#ensembleensemble0py--reject) |

## Stratum checks of the raw converter outputs

None. All 55 unchanged raw plans scored under the Stratum scheduler. No failure-reproducer Markdown was needed. Best scores agree with plain skrub to floating-point rounding precision; ablation variants are also compared at the runner’s six-decimal table precision.

## Original correction boundary — now approved and implemented

Create the mirrored `skrubify_improve/<relative path>` only for each rejected raw pipeline, applying its cited corrections and retaining all other source behavior. Keep statically sound raw pipelines as fallbacks once their execution checks are complete. No pipeline repairs were applied during the initial review. The later approved implementations and final validation are documented in [the repair results](APPROVED_REPAIRS.md).

The invoked [verification skill](../../../../.agents/skills/verify-skrubify/SKILL.md) says: “The first response only points things out” and “Change a skrubified file only after the user approves, and only the items they approved.” The detailed sections are the concrete proposed changes for that approval.
