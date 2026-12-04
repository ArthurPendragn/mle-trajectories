# Unexplained Stratum score discrepancy in ensemble0

The corrected, self-contained plan `mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify_improve/ensemble/ensemble0.py` completes on both engines, but its scores differ:

| Execution | R² |
| --- | ---: |
| Raw conversion, plain skrub | 0.6651721830755908 |
| Corrected plan, plain skrub | 0.6651721830755908 |
| Corrected plan, Stratum scheduler | 0.6652161514430013 |

Stratum minus corrected plain skrub is **+0.000043968367410496256**. Corrected plain skrub matches the raw conversion exactly. The separately recorded agent original scored `0.6611882901609301`; its comparison includes the documented leakage corrections and is not the engine-parity comparison above.

The cause of the engine difference remains **unexplained**. It is not established to be roundoff, input layout, ill-conditioning, thread behavior, or the separately confirmed `if_else` false-branch routing bug. The production plan includes float32 features, RobustScaler, polynomial KernelRidge, additional base models and stacking; this list identifies possible inspection points, not a diagnosis. Both runs emitted existing Huber convergence warnings, which do not by themselves explain the discrepancy. No production-plan or engine change was made to force Stratum parity.

## Reproduction scope

Both engine runs used the same unchanged corrected file, SHA-256:

```text
bc120b9d90e5ee2ac0aa82ceb91e0bfa440065ff9a682be1d0010f73800da3ca
```

Data: complete local Mercedes-Benz input, 3,367 train rows and 842 external test-reference rows; the plan's seed-42 80/20 split scores 674 rows. The source and raw converter outputs remain unchanged. Actual stage logs are `/tmp/mercedes-repair/logs/ensemble__ensemble0.py.skrub.log` and `.stratum.log`; the raw/source scores are retained in `/tmp/mercedes-review/results.json`.

Environment: Python 3.14.4, skrub 0.11.0, stratum-ai 0.0.0.dev2 (repository lock revision `af143eea2723d70f5ff47d3bb0e4d9efa7943a56`), pandas 3.0.2, NumPy 2.5.1, scikit-learn 1.8.0, XGBoost 3.3.0, LightGBM 4.7.0 and CatBoost 1.2.10. These distribution versions were read from the same repository environment after the runs.

From the repository root, run these commands **sequentially**, each with the dataset as working directory so `./input` resolves correctly:

```bash
cd mercedes-benz-greener-manufacturing
../.venv/bin/python mle_star_flash_run_1/skrubify_improve/ensemble/ensemble0.py
../.venv/bin/python ../.agents/skills/verify-skrubify/run_stratum.py mle_star_flash_run_1/skrubify_improve/ensemble/ensemble0.py
```

No local helper import is required: the corrected file contains its graph builder. Recheck its hash if further faithfulness corrections change the file.

A small synthetic control containing correlated float32 features, RobustScaler and the same polynomial KernelRidge settings was also executed sequentially. Both engines returned exactly `0.917744862587951`; it does **not** isolate the production discrepancy. The cause remains undiagnosed, and the actual self-contained full-plan commands above are the reproduction procedure for this observation.
