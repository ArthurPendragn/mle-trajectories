# Runtime evidence

Each script ran unchanged with the repository `.venv/bin/python`, against a temporary working directory whose `input` symlinks to the complete dataset input. Stages were serialized. CLI validation ran first; raw scripts were then executed directly even if a static check rejected them. Originals’ output files stayed in the temporary working directory.

Versions: Python 3.14; skrub 0.11.0; stratum-ai 0.0.0.dev2 (repository uv lock revision af143eea2723d70f5ff47d3bb0e4d9efa7943a56); pandas 3.0.2; NumPy 2.5.1; scikit-learn 1.8.0; XGBoost 3.3.0; LightGBM 4.7.0; CatBoost 1.2.10. No estimator parameter or thread limit was changed; all stages inherited the same environment. A stage timeout is 900 seconds and would be reported as inconclusive, not proof of an engine defect.

Input SHA-256:

```text
test.csv: 03e3c30cf03c9e19121b45a7d049e234bc2100898544b9cbad3dd6705cfe129a
train.csv: 028e659118ded52113df311c76dc2ccc872d3ffa7733fc24137b2591b1b9e135
```

For ablations, printed labels and values below retain variant identity; sorted grid row positions must not be matched to source order. The Stratum runner prints all rows to six decimals and only its best score at full precision.

## 1/ablation_0.py

Verdict: **REJECT**.

```text
plan SHA-256: 814a645f9ea1b0250bc2f4e2ce87be53cfe48e1d615c63568b42cd1d7c26278d
source SHA-256: aea54aef886354fd11447b3b6215bdf9ee3b92c4529af609300be2be6ff2859f
```

### check — pass

Exit status `0`; elapsed `2.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py: plan builds (22 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Baseline (All Estimators)', 'Without lgb', 'Without xgb', 'Without cb', 'Without krr', 'Without enet']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `48.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py']
                     variant  mean_test_score
0  Baseline (All Estimators)         0.665175
1                Without xgb         0.664484
2                 Without cb         0.663443
3                Without lgb         0.662950
4                Without krr         0.662847
5               Without enet         0.662830
Variant score: 0.6651746005531776
Variant score: 0.664484184275017
Variant score: 0.6634430489881822
Variant score: 0.6629498607392111
Variant score: 0.6628473175355285
Variant score: 0.6628298571798705
Final Validation Performance: 0.6651746005531776
```

### original — pass

Exit status `0`; elapsed `45.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_0.py']
Baseline (All Estimators) R2: 0.66519
Ablation [Without lgb ] -> Validation R2: 0.66309 (Delta: -0.00210)
Ablation [Without xgb ] -> Validation R2: 0.66450 (Delta: -0.00069)
Ablation [Without cb  ] -> Validation R2: 0.66341 (Delta: -0.00178)
Ablation [Without krr ] -> Validation R2: 0.66287 (Delta: -0.00232)
Ablation [Without enet] -> Validation R2: 0.66286 (Delta: -0.00233)
--- Ablation Study Summary ---
```

### stratum — pass

Exit status `0`; elapsed `48.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_0.py']
shape: (6, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Baseline (All Estimato… ┆ 0.665175 │
│ variant:Without xgb             ┆ 0.664484 │
│ variant:Without cb              ┆ 0.663443 │
│ variant:Without lgb             ┆ 0.66295  │
│ variant:Without krr             ┆ 0.662847 │
│ variant:Without enet            ┆ 0.66283  │
└─────────────────────────────────┴──────────┘
stratum score:    0.6651746005531776
stratum elapsed:  45.3s
```

## 1/ablation_1.py

Verdict: **REJECT**.

```text
plan SHA-256: a4a8136b20de61eb99896061ec04f5dc2ad597caaa29144ee505afe712dcb880
source SHA-256: 9117e1e5cef3420c4f95ed5510f2a48f9104f10c4171003915908e30f31024a4
```

### check — pass

Exit status `0`; elapsed `15.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Full Baseline (Decomp + OHE + LassoCV Positive)', 'Ablation 1 (Without Decomposition Features)', 'Ablation 2 (Meta-Learner: RidgeCV instead of LassoCV Positive)', 'Ablation 3 (Without One-Hot Encoding in Linear Preprocessor)']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `107.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py']
                                             variant  mean_test_score
0  Ablation 2 (Meta-Learner: RidgeCV instead of L...         0.668867
1    Full Baseline (Decomp + OHE + LassoCV Positive)         0.665099
2  Ablation 3 (Without One-Hot Encoding in Linear...         0.665099
3        Ablation 1 (Without Decomposition Features)         0.663423
Variant score: 0.6688667002089561
Variant score: 0.6650991985381207
Variant score: 0.6650991985381207
Variant score: 0.6634231289924707
Final Validation Performance: 0.6688667002089561
```

### original — pass

Exit status `0`; elapsed `39.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_1.py']
--- Starting Ablation Study ---
Full Baseline (Decomp + OHE + LassoCV Positive): R2 = 0.66625
Ablation 1 (Without Decomposition Features): R2 = 0.66347
Ablation 2 (Meta-Learner: RidgeCV instead of LassoCV Positive): R2 = 0.66968
Ablation 3 (Without One-Hot Encoding in Linear Preprocessor): R2 = 0.66625
--- Ablation Study Summary & Relative Impact ---
Ablation 1 (Without Decomposition Features) -> Delta R2: -0.00277 (Score: 0.66347)
Ablation 2 (Meta-Learner: RidgeCV instead of LassoCV Positive) -> Delta R2: +0.00343 (Score: 0.66968)
Ablation 3 (Without One-Hot Encoding in Linear Preprocessor) -> Delta R2: +0.00000 (Score: 0.66625)
Most critical component identified: Ablation 1 (Without Decomposition Features) (Disabling/changing it causes largest drop: -0.00277 R2)
```

### stratum — pass

Exit status `0`; elapsed `44.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_1.py']
shape: (4, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Ablation 2 (Meta-Learn… ┆ 0.668867 │
│ variant:Ablation 3 (Without On… ┆ 0.665099 │
│ variant:Full Baseline (Decomp … ┆ 0.665099 │
│ variant:Ablation 1 (Without De… ┆ 0.663423 │
└─────────────────────────────────┴──────────┘
stratum score:    0.6688667002089561
stratum elapsed:  41.8s
```

## 1/ablation_2.py

Verdict: **REJECT**.

```text
plan SHA-256: f69cd0499cd185324439db9e7486a1203f4ec3469652bdc6d65c5baefdb3c25c
source SHA-256: 69031567f0cc7bd6f848a49dd21b97b2b240c4933082e34161bfbe95c5296028
```

### check — pass

Exit status `0`; elapsed `17.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Baseline', 'Tree Models without Decomposition', 'Meta-Learner Passthrough True', 'Linear Preprocessor StandardScaler']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `128.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py']
                              variant  mean_test_score
0                            Baseline         0.667774
1  Linear Preprocessor StandardScaler         0.666749
2   Tree Models without Decomposition         0.666601
3       Meta-Learner Passthrough True         0.645888
Variant score: 0.6677738527812946
Variant score: 0.6667488946477593
Variant score: 0.6666009870793805
Variant score: 0.6458877269234393
Final Validation Performance: 0.6677738527812946
```

### original — pass

Exit status `0`; elapsed `38.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_2.py']
Running Baseline and Ablation Experiments...
Baseline Validation R2 Score: 0.66919
Ablation 1 (Tree Models on Raw Features Only): R2 = 0.66658 (Delta: -0.00262)
Ablation 2 (Stacking Meta Passthrough = True): R2 = 0.64734 (Delta: -0.02185)
Ablation 3 (StandardScaler instead of RobustScaler in Linear Prep): R2 = 0.66861 (Delta: -0.00058)
--- Ablation Study Summary ---
```

### stratum — pass

Exit status `0`; elapsed `47.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_2.py']
shape: (4, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Baseline                ┆ 0.667774 │
│ variant:Linear Preprocessor St… ┆ 0.666749 │
│ variant:Tree Models without De… ┆ 0.666601 │
│ variant:Meta-Learner Passthrou… ┆ 0.645888 │
└─────────────────────────────────┴──────────┘
stratum score:    0.6677738527812946
stratum elapsed:  44.1s
```

## 1/ablation_3.py

Verdict: **REJECT**.

```text
plan SHA-256: 187ccd4c29515f9da6f290e035087f540bb4d7fadd7d8f1e3a0f2bb8adba5926
source SHA-256: aa64912bb5de90aca462a2021869ed3ce56dfe61eb9433914b4c024d50e152ad
```

### check — pass

Exit status `0`; elapsed `14.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Baseline (Full Ensemble: Hybrid + All Decomps @ 10)', 'Ablation 1 (Without Random Projections: PCA/TSVD/ICA only)', 'Ablation 2 (Tree Models Only: LGB + XGB + CB)', 'Ablation 3 (Low Decomposition Capacity: n_components=4)']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `96.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py']
                                             variant  mean_test_score
0  Baseline (Full Ensemble: Hybrid + All Decomps ...         0.668732
1  Ablation 3 (Low Decomposition Capacity: n_comp...         0.668091
2  Ablation 1 (Without Random Projections: PCA/TS...         0.667489
3      Ablation 2 (Tree Models Only: LGB + XGB + CB)         0.666093
Variant score: 0.6687317915725784
Variant score: 0.6680908300876814
Variant score: 0.6674886003370878
Variant score: 0.6660934997221429
Final Validation Performance: 0.6687317915725784
```

### original — pass

Exit status `0`; elapsed `30.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/ablation_3.py']
Running Baseline Model...
Running Ablation 1: Without Random Projections (GRP/SRP)...
Running Ablation 2: Tree Models Only (Removing Linear/Kernel Models)...
Running Ablation 3: Low Decomposition Capacity (n_components=4)...
Configuration                                                | Validation R2   | Delta R2
Baseline (Full Ensemble: Hybrid + All Decomps @ 10)          | 0.67033         | Baseline
Ablation 1 (Without Random Projections: PCA/TSVD/ICA only)   | 0.67094         | +0.00061
Ablation 2 (Tree Models Only: LGB + XGB + CB)                | 0.66771         | -0.00262
Ablation 3 (Low Decomposition Capacity: n_components=4)      | 0.66605         | -0.00428
Most influential component studied: 'Ablation 3 (Low Decomposition Capacity: n_components=4)'
```

### stratum — pass

Exit status `0`; elapsed `35.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/ablation_3.py']
shape: (4, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Baseline (Full Ensembl… ┆ 0.668732 │
│ variant:Ablation 3 (Low Decomp… ┆ 0.668091 │
│ variant:Ablation 1 (Without Ra… ┆ 0.667489 │
│ variant:Ablation 2 (Tree Model… ┆ 0.666093 │
└─────────────────────────────────┴──────────┘
stratum score:    0.6687317915725784
stratum elapsed:  32.2s
```

## 1/init_code_1.py

Verdict: **REJECT**.

```text
plan SHA-256: be2cbd2510a7f1d5ee5d4c38b3b0e561718fd0d97d351b63fa6ac5e68eef50ea
source SHA-256: 34f17d747e1749f70aa080f0bed16036976b1d9edf4ef1ef32bc1483dda4b534
```

### check — pass

Exit status `0`; elapsed `3.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py: plan builds (17 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `11.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py']
   mean_test_score
0         0.652535
Variant score: 0.6525346756108968
Final Validation Performance: 0.6525346756108968
```

### original — pass

Exit status `0`; elapsed `8.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_1.py']
Final Validation Performance: 0.642517865934789
```

### stratum — pass

Exit status `0`; elapsed `18.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.652535 │
└─────────┴──────────┘
stratum score:    0.6525346756108968
stratum elapsed:  16.1s
```

Harness comparison: `0.6525346756108968 vs 0.642517865934789  delta +0.0100168  (DIFFERENT)`.

## 1/init_code_2.py

Verdict: **ACCEPT**.

```text
plan SHA-256: ff18854e1ae660b40d3daf42aefee50c07e103c200d20f3c32988777018aa932
source SHA-256: 1fd7184eb05442082c8ba2c1a0246391b3d8785b5725b6a8ecef7b7573d4d378
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py: plan builds (12 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `3.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py']
   mean_test_score
0         0.647897
Variant score: 0.6478974125903656
Final Validation Performance: 0.6478974125903656
```

### original — pass

Exit status `0`; elapsed `1.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_2.py']
Final Validation Performance: 0.6474617249089711
```

### stratum — pass

Exit status `0`; elapsed `2.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.647897 │
└─────────┴──────────┘
stratum score:    0.6478974125903656
stratum elapsed:  0.7s
```

Harness comparison: `0.6478974125903656 vs 0.6474617249089711  delta +0.000435688  (close)`.

## 1/init_code_3.py

Verdict: **ACCEPT**.

```text
plan SHA-256: d55e1e0253674efccbb04829619af877536e58e377fccffc04ff76f5fb66b2aa
source SHA-256: 65e647ea2703adb5ebfa0abfadafffd5be2dc24a5327c96bf669fb53967578b9
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `6.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py']
   mean_test_score
0         0.651841
Variant score: 0.6518412099257843
Final Validation Performance: 0.6518412099257843
```

### original — pass

Exit status `0`; elapsed `4.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_3.py']
Final Validation Performance: 0.6584128042021705
```

### stratum — pass

Exit status `0`; elapsed `6.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.651841 │
└─────────┴──────────┘
stratum score:    0.6518412099257843
stratum elapsed:  4.1s
```

Harness comparison: `0.6518412099257843 vs 0.6584128042021705  delta -0.00657159  (DIFFERENT)`.

## 1/init_code_4.py

Verdict: **REJECT**.

```text
plan SHA-256: a4f5fa92fbea05bd633b1a6a6932a2cb1f7d2db06d9b80f0ed968bd1e81e3f0c
source SHA-256: b3d95f18f41840ade2a43ede4d3026fbf4f9dbb089250dd9025cf648469410f2
```

### check — pass

Exit status `0`; elapsed `2.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `12.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py']
   mean_test_score
0         0.663443
Variant score: 0.6634430489881822
Final Validation Performance: 0.6634430489881822
```

### original — pass

Exit status `0`; elapsed `11.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/init_code_4.py']
Final Validation Performance: 0.6634085010605153
```

### stratum — pass

Exit status `0`; elapsed `12.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/init_code_4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.663443 │
└─────────┴──────────┘
stratum score:    0.6634430489881822
stratum elapsed:  9.6s
```

Harness comparison: `0.6634430489881822 vs 0.6634085010605153  delta +3.45479e-05  (close)`.

## 1/train0.py

Verdict: **REJECT**.

```text
plan SHA-256: a189712f4d14fce911cc7ed8968d3080bf509ef4f5c0e5940e033ad0878a066a
source SHA-256: 4010201bd129aa66c9c7613cc029d48a4d01229e745394e2cf3e7241025af4f6
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `10.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py']
   mean_test_score
0         0.665175
Variant score: 0.6651746005531776
Final Validation Performance: 0.6651746005531776
```

### original — pass

Exit status `0`; elapsed `10.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0.py']
Final Validation Performance: 0.6651867245602362
```

### stratum — pass

Exit status `0`; elapsed `10.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665175 │
└─────────┴──────────┘
stratum score:    0.6651746005531776
stratum elapsed:  7.6s
```

Harness comparison: `0.6651746005531776 vs 0.6651867245602362  delta -1.2124e-05  (close)`.

## 1/train0_0.py

Verdict: **REJECT**.

```text
plan SHA-256: 23bd2343acd9206ae6634820b310bdd3df47d41fad700e6c433e029fb148869c
source SHA-256: b3d95f18f41840ade2a43ede4d3026fbf4f9dbb089250dd9025cf648469410f2
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `12.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py']
   mean_test_score
0         0.663443
Variant score: 0.6634430489881822
Final Validation Performance: 0.6634430489881822
```

### original — pass

Exit status `0`; elapsed `11.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_0.py']
Final Validation Performance: 0.6634085010605153
```

### stratum — pass

Exit status `0`; elapsed `13.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.663443 │
└─────────┴──────────┘
stratum score:    0.6634430489881822
stratum elapsed:  10.6s
```

Harness comparison: `0.6634430489881822 vs 0.6634085010605153  delta +3.45479e-05  (close)`.

## 1/train0_1.py

Verdict: **REJECT**.

```text
plan SHA-256: 3dfcd7185cf7c1cb508a4f81dcc3bf1f629353d05d78d8e4bc9ab165b5255ad1
source SHA-256: 4010201bd129aa66c9c7613cc029d48a4d01229e745394e2cf3e7241025af4f6
```

### check — pass

Exit status `0`; elapsed `2.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `10.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py']
   mean_test_score
0         0.665175
Variant score: 0.6651746005531776
Final Validation Performance: 0.6651746005531776
```

### original — pass

Exit status `0`; elapsed `8.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_1.py']
Final Validation Performance: 0.6651867245602362
```

### stratum — pass

Exit status `0`; elapsed `10.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665175 │
└─────────┴──────────┘
stratum score:    0.6651746005531776
stratum elapsed:  7.7s
```

Harness comparison: `0.6651746005531776 vs 0.6651867245602362  delta -1.2124e-05  (close)`.

## 1/train0_3.py

Verdict: **REJECT**.

```text
plan SHA-256: 1968f8ae0e4b41744f5ae5db7abf753bbdcf7fb7686ee3f25d476b6adbdaaa58
source SHA-256: 4d85cb8302f5635269425a346d198cf9c82d5ee7558d4fbcab3ed44c2c0e73ec
```

### check — pass

Exit status `0`; elapsed `2.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py: plan builds (42 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `32.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py']
   mean_test_score
0         0.663172
Variant score: 0.6631718966107919
Final Validation Performance: 0.6631718966107919
```

### original — pass

Exit status `0`; elapsed `31.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_3.py']
Final Validation Performance: 0.6598361557332098
```

### stratum — pass

Exit status `0`; elapsed `15.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.663172 │
└─────────┴──────────┘
stratum score:    0.6631718966107919
stratum elapsed:  13.3s
```

Harness comparison: `0.6631718966107919 vs 0.6598361557332098  delta +0.00333574  (DIFFERENT)`.

## 1/train0_improve0.py

Verdict: **REJECT**.

```text
plan SHA-256: a4dd7780c78f9921b34fcacf07cf30d1cb717bbd09108445707d2148da56b4f0
source SHA-256: fc290a3b8c6c2951a4f113b653e316a82436d6a8cb0cc66ba91236963426f6e1
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py: plan builds (19 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `21.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py']
   mean_test_score
0         0.664842
Variant score: 0.6648421460505141
Final Validation Performance: 0.6648421460505141
```

### original — pass

Exit status `0`; elapsed `17.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve0.py']
Final Validation Performance: 0.6647474150564369
```

### stratum — pass

Exit status `0`; elapsed `19.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.664842 │
└─────────┴──────────┘
stratum score:    0.6648421460505141
stratum elapsed:  16.6s
```

Harness comparison: `0.6648421460505141 vs 0.6647474150564369  delta +9.4731e-05  (close)`.

## 1/train0_improve1.py

Verdict: **REJECT**.

```text
plan SHA-256: c2dd8cd75f4167d0cfd964c8d467cf08fc60dc2db39549775115058646548895
source SHA-256: 4d1f82c7570265a9f120501b71f66d02bdd5904814fb3bc46dc35c62668fe99f
```

### check — pass

Exit status `0`; elapsed `2.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py: plan builds (18 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `10.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py']
   mean_test_score
0         0.662352
Variant score: 0.6623521505674386
Final Validation Performance: 0.6623521505674386
```

### original — pass

Exit status `0`; elapsed `9.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve1.py']
Final Validation Performance: 0.662355600478588
```

### stratum — pass

Exit status `0`; elapsed `9.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.662352 │
└─────────┴──────────┘
stratum score:    0.6623521505674386
stratum elapsed:  7.2s
```

Harness comparison: `0.6623521505674386 vs 0.662355600478588  delta -3.44991e-06  (close)`.

## 1/train0_improve2.py

Verdict: **REJECT**.

```text
plan SHA-256: a7227382848bc3658b12ffd611286b2a696b11fa20681a26ea35c4c7a9e39b00
source SHA-256: 520f799e481aba78cfd9a70edca65a6be03414a3ea75f57ae4cf84271d21f7db
```

### check — pass

Exit status `0`; elapsed `6.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py: plan builds (18 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `26.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py']
   mean_test_score
0         0.665099
Variant score: 0.6650991985381207
Final Validation Performance: 0.6650991985381207
```

### original — pass

Exit status `0`; elapsed `11.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve2.py']
Final Validation Performance: 0.6662466201351507
```

### stratum — pass

Exit status `0`; elapsed `13.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665099 │
└─────────┴──────────┘
stratum score:    0.6650991985381207
stratum elapsed:  11.3s
```

Harness comparison: `0.6650991985381207 vs 0.6662466201351507  delta -0.00114742  (DIFFERENT)`.

## 1/train0_improve3.py

Verdict: **REJECT**.

```text
plan SHA-256: 6ab78afacdb49b146cd613b02a34b8cb8d2e76fdbfd5134bcbdd221f5f740951
source SHA-256: d2bac30c0f19f990bf3765aae176ae344e61df5514bcdc7ab563c982efd2dac1
```

### check — pass

Exit status `0`; elapsed `2.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py: plan builds (18 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `12.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py']
   mean_test_score
0         0.660144
Variant score: 0.6601438668213302
Final Validation Performance: 0.6601438668213302
```

### original — pass

Exit status `0`; elapsed `10.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve3.py']
Final Validation Performance: 0.6601788005250786
```

### stratum — pass

Exit status `0`; elapsed `11.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.660144 │
└─────────┴──────────┘
stratum score:    0.6601438668213303
stratum elapsed:  8.5s
```

Harness comparison: `0.6601438668213302 vs 0.6601788005250786  delta -3.49337e-05  (close)`.

## 1/train0_improve4.py

Verdict: **REJECT**.

```text
plan SHA-256: 17c72dcf5fba19a5cfeaebff0f9ff0fb37e6faf1c43e4f7c36c8e4db92621f5c
source SHA-256: 0dfadb369b2c946369e3a447f811a209c7cfef10b5038fb571671ec49270fc41
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py: plan builds (18 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `11.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py']
   mean_test_score
0         0.665622
Variant score: 0.6656224729872102
Final Validation Performance: 0.6656224729872102
```

### original — pass

Exit status `0`; elapsed `9.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train0_improve4.py']
Final Validation Performance: 0.6656583150453028
```

### stratum — pass

Exit status `0`; elapsed `9.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train0_improve4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665622 │
└─────────┴──────────┘
stratum score:    0.6656224729872102
stratum elapsed:  7.2s
```

Harness comparison: `0.6656224729872102 vs 0.6656583150453028  delta -3.58421e-05  (close)`.

## 1/train1.py

Verdict: **REJECT**.

```text
plan SHA-256: 82db813f4526b513bb1788a5d880447c4525171c804327b2263cc34e4b52ae3f
source SHA-256: 520f799e481aba78cfd9a70edca65a6be03414a3ea75f57ae4cf84271d21f7db
```

### check — pass

Exit status `0`; elapsed `6.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py: plan builds (14 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `26.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py']
   mean_test_score
0         0.665099
Variant score: 0.6650991985381207
Final Validation Performance: 0.6650991985381207
```

### original — pass

Exit status `0`; elapsed `11.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1.py']
Final Validation Performance: 0.6662466201351507
```

### stratum — pass

Exit status `0`; elapsed `14.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665099 │
└─────────┴──────────┘
stratum score:    0.6650991985381207
stratum elapsed:  12.0s
```

Harness comparison: `0.6650991985381207 vs 0.6662466201351507  delta -0.00114742  (DIFFERENT)`.

## 1/train1_improve0.py

Verdict: **REJECT**.

```text
plan SHA-256: 0432fc3acaafeb9312b145d196b0e9c6378fd4b5112c9d603fba1722022ef66a
source SHA-256: 7ffd163125b38c477690ddca8381b903ccfd457e6563e6b04cdea2e34a49c97d
```

### check — pass

Exit status `0`; elapsed `6.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py: plan builds (14 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `36.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py']
   mean_test_score
0         0.669438
Variant score: 0.6694375309947317
Final Validation Performance: 0.6694375309947317
```

### original — pass

Exit status `0`; elapsed `21.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve0.py']
Final Validation Performance: 0.6684857670789526
```

### stratum — pass

Exit status `0`; elapsed `23.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.669438 │
└─────────┴──────────┘
stratum score:    0.6694375309947317
stratum elapsed:  20.9s
```

Harness comparison: `0.6694375309947317 vs 0.6684857670789526  delta +0.000951764  (close)`.

## 1/train1_improve1.py

Verdict: **REJECT**.

```text
plan SHA-256: 0350c99e833382c52c85472900651925ca04c5f9306d5bfe0343c63327a5111c
source SHA-256: bdaedf243e4954437b9ce5c0c6b17820a76e4317e62e872ae90e7aba97ba8192
```

### check — pass

Exit status `0`; elapsed `7.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `32.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py']
   mean_test_score
0         0.664927
Variant score: 0.6649266232310971
Final Validation Performance: 0.6649266232310971
```

### original — pass

Exit status `0`; elapsed `16.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve1.py']
Final Validation Performance: 0.665351451839567
```

### stratum — pass

Exit status `0`; elapsed `17.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.664927 │
└─────────┴──────────┘
stratum score:    0.664926623231097
stratum elapsed:  14.5s
```

Harness comparison: `0.6649266232310971 vs 0.665351451839567  delta -0.000424829  (close)`.

## 1/train1_improve2.py

Verdict: **REJECT**.

```text
plan SHA-256: c74b33a1597b07eb450b9bd4ad5cdc52c67447a07046bc758c707b8d757630de
source SHA-256: a635a59bcc0e866cc58180ac32277c5ac6ead0e425c67c65dabd420c96fbc9e5
```

### check — pass

Exit status `0`; elapsed `8.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py: plan builds (17 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `46.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py']
   mean_test_score
0         0.664052
Variant score: 0.6640516204578766
Final Validation Performance: 0.6640516204578766
```

### original — pass

Exit status `0`; elapsed `28.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve2.py']
Final Validation Performance: 0.6640857084632219
```

### stratum — pass

Exit status `0`; elapsed `32.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.664052 │
└─────────┴──────────┘
stratum score:    0.6640516204578766
stratum elapsed:  29.2s
```

Harness comparison: `0.6640516204578766 vs 0.6640857084632219  delta -3.4088e-05  (close)`.

## 1/train1_improve3.py

Verdict: **REJECT**.

```text
plan SHA-256: 5048139e1c68c31643ac965390e32f3c84ec6724e7fc9d084fe71eb7bac098a0
source SHA-256: 171a0f73b5a0eb2a74f795b124af67051caf4efa3074df2e2973ed545e1c8e39
```

### check — pass

Exit status `0`; elapsed `7.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `28.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py']
   mean_test_score
0         0.667774
Variant score: 0.6677738527812946
Final Validation Performance: 0.6677738527812946
```

### original — pass

Exit status `0`; elapsed `11.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve3.py']
Final Validation Performance: 0.6691908621073802
```

### stratum — pass

Exit status `0`; elapsed `13.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.667774 │
└─────────┴──────────┘
stratum score:    0.6677738527812946
stratum elapsed:  10.8s
```

Harness comparison: `0.6677738527812946 vs 0.6691908621073802  delta -0.00141701  (DIFFERENT)`.

## 1/train1_improve4.py

Verdict: **REJECT**.

```text
plan SHA-256: 955f7312e521079daff53e23d900edd70a161dc2658c3d41ec8f494bf976391d
source SHA-256: da87c75a2a97cc5bff8456306e464dcf1fc853a10e2ab51c960598033d41ef98
```

### check — pass

Exit status `0`; elapsed `18.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py: plan builds (6 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `65.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py']
   mean_test_score
0         0.662433
Variant score: 0.6624329882468949
Final Validation Performance: 0.6624329882468949
```

### original — pass

Exit status `0`; elapsed `20.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train1_improve4.py']
Final Validation Performance: 0.6624329882468949
```

### stratum — pass

Exit status `0`; elapsed `23.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train1_improve4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.662433 │
└─────────┴──────────┘
stratum score:    0.6624329882468949
stratum elapsed:  21.0s
```

Harness comparison: `0.6624329882468949 vs 0.6624329882468949  delta +0  (identical)`.

## 1/train2.py

Verdict: **REJECT**.

```text
plan SHA-256: 64d2da101c3ba81be1a3111c43a5950c786a3fa007addb663db5c5151196916d
source SHA-256: 171a0f73b5a0eb2a74f795b124af67051caf4efa3074df2e2973ed545e1c8e39
```

### check — pass

Exit status `0`; elapsed `7.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `26.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py']
   mean_test_score
0         0.667774
Variant score: 0.6677738527812946
Final Validation Performance: 0.6677738527812946
```

### original — pass

Exit status `0`; elapsed `10.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2.py']
Final Validation Performance: 0.6691908621073802
```

### stratum — pass

Exit status `0`; elapsed `12.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.667774 │
└─────────┴──────────┘
stratum score:    0.6677738527812946
stratum elapsed:  9.5s
```

Harness comparison: `0.6677738527812946 vs 0.6691908621073802  delta -0.00141701  (DIFFERENT)`.

## 1/train2_improve0.py

Verdict: **REJECT**.

```text
plan SHA-256: c146b31fe367c5a2270413120fa2ca55a85599fa021b5a22e6ed021e86c2e895
source SHA-256: e8a6645cba9b2661698bc64f317930ed572ebda8dac4d1fe2310f919d86fbde1
```

### check — pass

Exit status `0`; elapsed `7.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py: plan builds (26 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `26.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py']
   mean_test_score
0         0.668713
Variant score: 0.6687127568518123
Final Validation Performance: 0.6687127568518123
```

### original — pass

Exit status `0`; elapsed `10.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve0.py']
Final Validation Performance: 0.6630399567690075
```

### stratum — pass

Exit status `0`; elapsed `11.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.668713 │
└─────────┴──────────┘
stratum score:    0.6687127568518123
stratum elapsed:  9.2s
```

Harness comparison: `0.6687127568518123 vs 0.6630399567690075  delta +0.0056728  (DIFFERENT)`.

## 1/train2_improve1.py

Verdict: **REJECT**.

```text
plan SHA-256: 12054f843f49bb8da99f64a46a26d84e9124a6aa3694d1165b6c8416763b791d
source SHA-256: a4b954f4206e729ffdd9cdecacc943ad9701675b38b5a19dfaae64633d659f86
```

### check — pass

Exit status `0`; elapsed `7.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py: plan builds (40 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `28.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py']
   mean_test_score
0         0.665147
Variant score: 0.6651466717372004
Final Validation Performance: 0.6651466717372004
```

### original — pass

Exit status `0`; elapsed `12.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve1.py']
Final Validation Performance: 0.6651466717372004
```

### stratum — pass

Exit status `0`; elapsed `15.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665147 │
└─────────┴──────────┘
stratum score:    0.6651466717372004
stratum elapsed:  12.5s
```

Harness comparison: `0.6651466717372004 vs 0.6651466717372004  delta +0  (identical)`.

## 1/train2_improve2.py

Verdict: **REJECT**.

```text
plan SHA-256: 32c9bbb4c1858eced905fe4b73e3c36bbfe536ff33edf5881abdbdae639dbe30
source SHA-256: 5d146cb2939399f98ce24a5bdc5ffbc07158fec09899e03be97e46018b4522b3
```

### check — pass

Exit status `0`; elapsed `6.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py: plan builds (29 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 1 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `24.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py']
   mean_test_score
0         0.656506
Variant score: 0.6565057557438643
Final Validation Performance: 0.6565057557438643
```

### original — pass

Exit status `0`; elapsed `11.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve2.py']
Final Validation Performance: 0.6565057557438643
```

### stratum — pass

Exit status `0`; elapsed `13.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.656506 │
└─────────┴──────────┘
stratum score:    0.6565057557438643
stratum elapsed:  10.7s
```

Harness comparison: `0.6565057557438643 vs 0.6565057557438643  delta +0  (identical)`.

## 1/train2_improve3.py

Verdict: **REJECT**.

```text
plan SHA-256: a8c6c0bdbadc75d43c81a005e91c3a5c1a2f0845c875c5f9034cc7e7673f5019
source SHA-256: 0f48af94f3525cef423de4d5d671d737174974a5ffd941ae4999f9e69683785e
```

### check — pass

Exit status `0`; elapsed `7.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py: plan builds (44 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `25.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py']
   mean_test_score
0         0.663483
Variant score: 0.663482920982986
Final Validation Performance: 0.663482920982986
```

### original — pass

Exit status `0`; elapsed `11.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve3.py']
Final Validation Performance: 0.663482920982986
```

### stratum — pass

Exit status `0`; elapsed `12.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.663483 │
└─────────┴──────────┘
stratum score:    0.663482920982986
stratum elapsed:  10.2s
```

Harness comparison: `0.663482920982986 vs 0.663482920982986  delta +0  (identical)`.

## 1/train2_improve4.py

Verdict: **REJECT**.

```text
plan SHA-256: 7416205c9193c33656e2f5bec7672a1f6c563d644b1cd5323d5a26677bf65da4
source SHA-256: 47d83c1498c1644e4305f933fe0fb7e7e973ac66f458a1e2ffd1778ad69cb4d3
```

### check — pass

Exit status `0`; elapsed `6.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py: plan builds (51 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `27.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py']
   mean_test_score
0         0.656803
Variant score: 0.656803182135292
Final Validation Performance: 0.656803182135292
```

### original — pass

Exit status `0`; elapsed `15.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train2_improve4.py']
Final Validation Performance: 0.656803182135292
```

### stratum — pass

Exit status `0`; elapsed `16.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train2_improve4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.656803 │
└─────────┴──────────┘
stratum score:    0.656803182135292
stratum elapsed:  14.1s
```

Harness comparison: `0.656803182135292 vs 0.656803182135292  delta +0  (identical)`.

## 1/train3.py

Verdict: **REJECT**.

```text
plan SHA-256: 9355afe056201f7671615842ba99ff4b28c3a22adeab66da8acc0e3965ae9dc1
source SHA-256: 171a0f73b5a0eb2a74f795b124af67051caf4efa3074df2e2973ed545e1c8e39
```

### check — pass

Exit status `0`; elapsed `7.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `25.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py']
   mean_test_score
0         0.667774
Variant score: 0.6677738527812946
Final Validation Performance: 0.6677738527812946
```

### original — pass

Exit status `0`; elapsed `9.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3.py']
Final Validation Performance: 0.6691908621073802
```

### stratum — pass

Exit status `0`; elapsed `12.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.667774 │
└─────────┴──────────┘
stratum score:    0.6677738527812946
stratum elapsed:  9.9s
```

Harness comparison: `0.6677738527812946 vs 0.6691908621073802  delta -0.00141701  (DIFFERENT)`.

## 1/train3_improve0.py

Verdict: **REJECT**.

```text
plan SHA-256: 4b2b014b3e3107b8873f264b110ef8a6d7975a0419929fb1902666d4e3bfb28c
source SHA-256: 9d8e60845b8338e5e3bc852796d1fe57bbb207119de591622944f1789436c6a0
```

### check — pass

Exit status `0`; elapsed `6.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `27.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py']
   mean_test_score
0         0.665782
Variant score: 0.665781603705693
Final Validation Performance: 0.665781603705693
```

### original — pass

Exit status `0`; elapsed `12.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve0.py']
Final Validation Performance: 0.6670426421889671
```

### stratum — pass

Exit status `0`; elapsed `18.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665782 │
└─────────┴──────────┘
stratum score:    0.665781603705693
stratum elapsed:  15.4s
```

Harness comparison: `0.665781603705693 vs 0.6670426421889671  delta -0.00126104  (DIFFERENT)`.

## 1/train3_improve1.py

Verdict: **REJECT**.

```text
plan SHA-256: 984be4891dea92e90c15630ff188ea6916be1ea3b2e9cbb8ac9e1c4b3df65a89
source SHA-256: 7d7e5c389e08983dbdfb14073151574bcb1573f49f7a1932e9af4a4f8d834370
```

### check — pass

Exit status `0`; elapsed `8.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `38.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py']
   mean_test_score
0         0.664565
Variant score: 0.6645652239811966
Final Validation Performance: 0.6645652239811966
```

### original — pass

Exit status `0`; elapsed `19.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve1.py']
Final Validation Performance: 0.6641621452996997
```

### stratum — pass

Exit status `0`; elapsed `21.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve1.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.664565 │
└─────────┴──────────┘
stratum score:    0.6645652239811966
stratum elapsed:  18.6s
```

Harness comparison: `0.6645652239811966 vs 0.6641621452996997  delta +0.000403079  (close)`.

## 1/train3_improve2.py

Verdict: **REJECT**.

```text
plan SHA-256: ab1b4b34ed55c15e32a6fa09c34ba4c0b8456e4e6b152a519f33715983d23a91
source SHA-256: dd6dba2b12e429726f7da5d2549d7b5fb994ca641277b5be15ceacf99fdea46b
```

### check — pass

Exit status `0`; elapsed `7.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py: plan builds (15 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `28.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py']
   mean_test_score
0         0.665461
Variant score: 0.6654605664126829
Final Validation Performance: 0.6654605664126829
```

### original — pass

Exit status `0`; elapsed `12.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve2.py']
Final Validation Performance: 0.6661691633451077
```

### stratum — pass

Exit status `0`; elapsed `13.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665461 │
└─────────┴──────────┘
stratum score:    0.6654605664126829
stratum elapsed:  11.2s
```

Harness comparison: `0.6654605664126829 vs 0.6661691633451077  delta -0.000708597  (close)`.

## 1/train3_improve3.py

Verdict: **REJECT**.

```text
plan SHA-256: d07704774c50fc8f3e6562fc4a3f3aa103a1cbe9658fb4d02ce9ecfa2953f98d
source SHA-256: f53c678fc9d155277acbc3d42e5186b2109bec6851eefda61259f57d7004a034
```

### check — pass

Exit status `0`; elapsed `8.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `51.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py']
   mean_test_score
0         0.665145
Variant score: 0.6651448289702296
Final Validation Performance: 0.6651448289702296
```

### original — pass

Exit status `0`; elapsed `32.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve3.py']
Final Validation Performance: 0.6670510177340125
```

### stratum — pass

Exit status `0`; elapsed `35.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve3.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665145 │
└─────────┴──────────┘
stratum score:    0.6651448289702296
stratum elapsed:  32.6s
```

Harness comparison: `0.6651448289702296 vs 0.6670510177340125  delta -0.00190619  (DIFFERENT)`.

## 1/train3_improve4.py

Verdict: **REJECT**.

```text
plan SHA-256: 50c4c40371284bce9d361964e1553fcff745289134d88faa29a6d8ae814f9789
source SHA-256: 0578741848ce10f4e88652f917f2d6c0373454a149c73e64994ad3364db7d6b6
```

### check — pass

Exit status `0`; elapsed `7.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `27.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py']
   mean_test_score
0         0.665716
Variant score: 0.6657156555604316
Final Validation Performance: 0.6657156555604316
```

### original — pass

Exit status `0`; elapsed `10.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train3_improve4.py']
Final Validation Performance: 0.6670327598466056
```

### stratum — pass

Exit status `0`; elapsed `13.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train3_improve4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665716 │
└─────────┴──────────┘
stratum score:    0.6657156555604316
stratum elapsed:  10.6s
```

Harness comparison: `0.6657156555604316 vs 0.6670327598466056  delta -0.0013171  (DIFFERENT)`.

## 1/train4.py

Verdict: **REJECT**.

```text
plan SHA-256: f5a3de730df1aa30aa7e433166d61fc82ddf4ef24bbfd8dff981be1761892d3b
source SHA-256: 171a0f73b5a0eb2a74f795b124af67051caf4efa3074df2e2973ed545e1c8e39
```

### check — pass

Exit status `0`; elapsed `6.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `24.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py']
   mean_test_score
0         0.667774
Variant score: 0.6677738527812946
Final Validation Performance: 0.6677738527812946
```

### original — pass

Exit status `0`; elapsed `10.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/1/train4.py']
Final Validation Performance: 0.6691908621073802
```

### stratum — pass

Exit status `0`; elapsed `11.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/1/train4.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.667774 │
└─────────┴──────────┘
stratum score:    0.6677738527812946
stratum elapsed:  9.0s
```

Harness comparison: `0.6677738527812946 vs 0.6691908621073802  delta -0.00141701  (DIFFERENT)`.

## 2/ablation_0_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 04e583806c9246e15329b726fe304b2ed4f96791920728f9364787a10ff4550d
source SHA-256: 58d0a5eba6eea386e1ba498b1aab391557a11e30fc456f99430447080c815f17
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py: plan builds (34 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Full Ensemble (Baseline)', 'Ablation 1 (CatBoost Only - Disabling XGBoost)', 'Ablation 2 (XGBoost Only - Disabling CatBoost)']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `11.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py']
                                          variant  mean_test_score
0  Ablation 2 (XGBoost Only - Disabling CatBoost)         0.658494
1                        Full Ensemble (Baseline)         0.656749
2  Ablation 1 (CatBoost Only - Disabling XGBoost)         0.651841
Variant score: 0.658494447556685
Variant score: 0.6567492885181495
Variant score: 0.6518412099257843
Final Validation Performance: 0.658494447556685
```

### original — pass

Exit status `0`; elapsed `5.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_0_sol2.py']
=== Ablation Study Results ===
Full Ensemble (Baseline) R2: 0.65949
Ablation 1 (CatBoost Only - Disabling XGBoost) R2: 0.65841 (Delta: -0.00108)
Ablation 2 (XGBoost Only - Disabling CatBoost) R2: 0.65798 (Delta: -0.00151)
```

### stratum — pass

Exit status `0`; elapsed `7.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_0_sol2.py']
shape: (3, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Ablation 2 (XGBoost On… ┆ 0.658494 │
│ variant:Full Ensemble (Baselin… ┆ 0.656749 │
│ variant:Ablation 1 (CatBoost O… ┆ 0.651841 │
└─────────────────────────────────┴──────────┘
stratum score:    0.658494447556685
stratum elapsed:  5.3s
```

## 2/ablation_2_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 4d3b45eba38d2ff62e72931869dc44116137021ec21cad9e21e4110aa366e582
source SHA-256: d92db8ddf3bedbbbf61d8542d2e4317ec96cfb4b2d8cff960ddccb2501f4d361
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py: plan builds (160 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Baseline (Full Manifold: SVD + NMF + KMeans)', 'Ablation 1 (Without SVD & NMF Features)', 'Ablation 2 (Without KMeans Cluster Distances)', 'Ablation 3 (Without Any Geometric/Latent Features)']… · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `25.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py']
                                             variant  mean_test_score
0      Ablation 2 (Without KMeans Cluster Distances)         0.658789
1            Ablation 1 (Without SVD & NMF Features)         0.657172
2  Ablation 3 (Without Any Geometric/Latent Featu...         0.656749
3       Baseline (Full Manifold: SVD + NMF + KMeans)         0.656092
Variant score: 0.658788615912623
Variant score: 0.6571718834243696
Variant score: 0.6567492885181495
Variant score: 0.6560924967523893
Final Validation Performance: 0.658788615912623
```

### original — pass

Exit status `0`; elapsed `18.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_2_sol2.py']
=== Running Ablation Studies on Geometric & Latent Manifold Features ===
Baseline (Full Manifold: SVD + NMF + KMeans) R2 Score: 0.66026
Ablation 1 (Without SVD & NMF Features) R2 Score: 0.65931 (Delta vs Baseline: -0.00095)
Ablation 2 (Without KMeans Cluster Distances) R2 Score: 0.66069 (Delta vs Baseline: +0.00043)
Ablation 3 (Without Any Geometric/Latent Features) R2 Score: 0.65949 (Delta vs Baseline: -0.00077)
=== Ablation Summary & Impact Analysis ===
```

### stratum — pass

Exit status `0`; elapsed `22.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_2_sol2.py']
shape: (4, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Ablation 2 (Without KM… ┆ 0.658789 │
│ variant:Ablation 1 (Without SV… ┆ 0.657172 │
│ variant:Ablation 3 (Without An… ┆ 0.656749 │
│ variant:Baseline (Full Manifol… ┆ 0.656092 │
└─────────────────────────────────┴──────────┘
stratum score:    0.658788615912623
stratum elapsed:  20.4s
```

## 2/ablation_3_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: a2f918206786c1bd1bbcd2b6cdc674f37e4e3fc75831b69a53e4aed7bc18396b
source SHA-256: 7eb0b84947dbc72cd34f25bf3618a7973ae35e909e4723708fb6fd35e890aa10
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py: plan builds (235 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · grid: - variant: ['Full Baseline (All Components Enabled)', 'Ablation 1 (Without Feature Hygiene)', 'Ablation 2 (Without Freq & OOF Target Encodings)', 'Ablation 3 (Without Multi-View Decompositions)']… · 0 check error(s), 1 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `23.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py']
                                            variant  mean_test_score
0  Ablation 2 (Without Freq & OOF Target Encodings)         0.658801
1            Full Baseline (All Components Enabled)         0.656054
2              Ablation 1 (Without Feature Hygiene)         0.655573
3    Ablation 3 (Without Multi-View Decompositions)         0.655181
Variant score: 0.6588012732829697
Variant score: 0.6560539402143066
Variant score: 0.655573198575027
Variant score: 0.6551806051220781
Final Validation Performance: 0.6588012732829697
```

### original — pass

Exit status `0`; elapsed `21.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/ablation_3_sol2.py']
--- Starting Ablation Study ---
Full Baseline (All Components Enabled) R2: 0.65511
Ablation 1 (Without Feature Hygiene) R2: 0.65753 (Delta: +0.00242)
Ablation 2 (Without Freq & OOF Target Encodings) R2: 0.65833 (Delta: +0.00322)
Ablation 3 (Without Multi-View Decompositions) R2: 0.65915 (Delta: +0.00404)
--- Ablation Study Summary ---
```

### stratum — pass

Exit status `0`; elapsed `18.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/ablation_3_sol2.py']
shape: (4, 2)
┌─────────────────────────────────┬──────────┐
│ id                              ┆ scores   │
│ ---                             ┆ ---      │
│ str                             ┆ f64      │
╞═════════════════════════════════╪══════════╡
│ variant:Ablation 2 (Without Fr… ┆ 0.658801 │
│ variant:Full Baseline (All Com… ┆ 0.656054 │
│ variant:Ablation 1 (Without Fe… ┆ 0.655573 │
│ variant:Ablation 3 (Without Mu… ┆ 0.655181 │
└─────────────────────────────────┴──────────┘
stratum score:    0.6588012732829697
stratum elapsed:  16.1s
```

## 2/init_code_1_sol2.py

Verdict: **ACCEPT**.

```text
plan SHA-256: 74bc1427977a82076848932131032df55d1399616da7b6ee5eaad7387e4b1f72
source SHA-256: 82d52db58993eae9484bff1be966e0743cf49de88e187696c8d02bf4a7d65d53
```

### check — pass

Exit status `0`; elapsed `2.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py: plan builds (30 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `6.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py']
   mean_test_score
0         0.659158
Variant score: 0.6591581785818424
Final Validation Performance: 0.6591581785818424
```

### original — pass

Exit status `0`; elapsed `5.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_1_sol2.py']
Final Validation Performance: 0.6557934297966245
```

### stratum — pass

Exit status `0`; elapsed `5.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_1_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.659158 │
└─────────┴──────────┘
stratum score:    0.6591581785818424
stratum elapsed:  3.2s
```

Harness comparison: `0.6591581785818424 vs 0.6557934297966245  delta +0.00336475  (DIFFERENT)`.

## 2/init_code_2_sol2.py

Verdict: **ACCEPT**.

```text
plan SHA-256: 946bf52047f916c5e0f865ca5c1d30c3b992e811b9b792cb94d327e2bc97cb7f
source SHA-256: 515b0ca2e703682a9e9770b8507d24ed768462c70e64880867b8f20460fe1cd6
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py: plan builds (28 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 1 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `6.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py']
   mean_test_score
0         0.658494
Variant score: 0.658494447556685
Final Validation Performance: 0.658494447556685
```

### original — pass

Exit status `0`; elapsed `4.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_2_sol2.py']
Final Validation Performance: 0.6579828474078695
```

### stratum — pass

Exit status `0`; elapsed `5.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_2_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.658494 │
└─────────┴──────────┘
stratum score:    0.658494447556685
stratum elapsed:  3.7s
```

Harness comparison: `0.658494447556685 vs 0.6579828474078695  delta +0.0005116  (close)`.

## 2/init_code_3_sol2.py

Verdict: **ACCEPT**.

```text
plan SHA-256: 65e391de4247c95e4a2192875480aa5f1f1ab324ad7535bcf4464541a3ab9bca
source SHA-256: c583ffe6db744ef27230ed9098cf7cb6fd948c1e63b33ea9e276be8a0799ff4c
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `4.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py']
   mean_test_score
0         0.651841
Variant score: 0.6518412099257843
Final Validation Performance: 0.6518412099257843
```

### original — pass

Exit status `0`; elapsed `3.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_3_sol2.py']
Final Validation Performance: 0.6584128042021705
```

### stratum — pass

Exit status `0`; elapsed `4.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_3_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.651841 │
└─────────┴──────────┘
stratum score:    0.6518412099257843
stratum elapsed:  2.4s
```

Harness comparison: `0.6518412099257843 vs 0.6584128042021705  delta -0.00657159  (DIFFERENT)`.

## 2/init_code_4_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: ac7518e9648dc0653e26b4ffd16672814b2e30b2064e99636183c5eb9fd9c041
source SHA-256: f174272f08cebb8e75be54c29ab6cd9a45d69c61a93349034d1146c6eef48b28
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py: plan builds (9 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `9.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py']
   mean_test_score
0         0.605701
Variant score: 0.6057012324629978
Final Validation Performance: 0.6057012324629978
```

### original — pass

Exit status `0`; elapsed `8.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/init_code_4_sol2.py']
Final Validation Performance: 0.6057665718308285
```

### stratum — pass

Exit status `0`; elapsed `9.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/init_code_4_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.605701 │
└─────────┴──────────┘
stratum score:    0.6057012324629978
stratum elapsed:  7.1s
```

Harness comparison: `0.6057012324629978 vs 0.6057665718308285  delta -6.53394e-05  (close)`.

## 2/train0_0_sol2.py

Verdict: **ACCEPT**.

```text
plan SHA-256: 7a68d9c17f00dfb1d5e8d56c6c71ba969500565a7fcc7bd44eaa68c9c8dd2ad2
source SHA-256: c583ffe6db744ef27230ed9098cf7cb6fd948c1e63b33ea9e276be8a0799ff4c
```

### check — pass

Exit status `0`; elapsed `2.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py: plan builds (16 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `4.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py']
   mean_test_score
0         0.651841
Variant score: 0.6518412099257843
Final Validation Performance: 0.6518412099257843
```

### original — pass

Exit status `0`; elapsed `3.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train0_0_sol2.py']
Final Validation Performance: 0.6584128042021705
```

### stratum — pass

Exit status `0`; elapsed `4.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train0_0_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.651841 │
└─────────┴──────────┘
stratum score:    0.6518412099257843
stratum elapsed:  2.8s
```

Harness comparison: `0.6518412099257843 vs 0.6584128042021705  delta -0.00657159  (DIFFERENT)`.

## 2/train2_improve0_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 5279efb9dc9777af9b697adaf52c9de7b11bffc8a65cc66b16849a4e679d9a46
source SHA-256: d377913502c305ecfa2e32a099efb0fbbf25b9add5727f68d34e638ed3139cf6
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py: plan builds (77 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 1 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `9.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py']
   mean_test_score
0         0.659237
Variant score: 0.6592372293739062
Final Validation Performance: 0.6592372293739062
```

### original — pass

Exit status `0`; elapsed `7.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve0_sol2.py']
Final Validation Performance: 0.6596540329711031
```

### stratum — pass

Exit status `0`; elapsed `8.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve0_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.659237 │
└─────────┴──────────┘
stratum score:    0.6592372293739062
stratum elapsed:  6.7s
```

Harness comparison: `0.6592372293739062 vs 0.6596540329711031  delta -0.000416804  (close)`.

## 2/train2_improve2_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: b3934d28a4542fbdbc5d64d98029396f6afc5de17cfd130916866ac5c843c6ac
source SHA-256: aa9ae14222fa39fa823648477a7dbeff54f9c97674da2dc1f89151dc7ee08dfd
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py: plan builds (50 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `20.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py']
   mean_test_score
0         0.655429
Variant score: 0.6554289139156843
Final Validation Performance: 0.6554289139156843
```

### original — pass

Exit status `0`; elapsed `25.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve2_sol2.py']
Final Validation Performance: 0.6588601718262783
```

### stratum — pass

Exit status `0`; elapsed `18.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve2_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.655429 │
└─────────┴──────────┘
stratum score:    0.6554289139156843
stratum elapsed:  16.2s
```

Harness comparison: `0.6554289139156843 vs 0.6588601718262783  delta -0.00343126  (DIFFERENT)`.

## 2/train2_improve3_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 32a8151ab612095e146dd01d21d33d8f505d085a863a43cfbaf2f84ff06b49b9
source SHA-256: 0ea8058828f88cae48f6e0d017fae6ff34732485db23f44b8da84396ec1e2beb
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py: plan builds (109 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 2 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `10.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py']
   mean_test_score
0         0.654068
Variant score: 0.6540678741605144
Final Validation Performance: 0.6540678741605144
```

### original — pass

Exit status `0`; elapsed `8.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve3_sol2.py']
Final Validation Performance: 0.6565948808337043
```

### stratum — pass

Exit status `0`; elapsed `10.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve3_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.654068 │
└─────────┴──────────┘
stratum score:    0.6540678741605144
stratum elapsed:  8.2s
```

Harness comparison: `0.6540678741605144 vs 0.6565948808337043  delta -0.00252701  (DIFFERENT)`.

## 2/train2_improve4_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: da55c90a4fbbaf4884379c36557ab98c35dc45c16bc8c5c859123a0c05712176
source SHA-256: 2ee3eb3d0d8df509f0e85e933eccd3fda7adb30ccdf72f8b9e6b83a673751b72
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py: plan builds (71 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `9.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py']
   mean_test_score
0         0.653501
Variant score: 0.6535013506183105
Final Validation Performance: 0.6535013506183105
```

### original — pass

Exit status `0`; elapsed `24.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_improve4_sol2.py']
Final Validation Performance: 0.6567462597046304
```

### stratum — pass

Exit status `0`; elapsed `10.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_improve4_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.653501 │
└─────────┴──────────┘
stratum score:    0.6535013506183105
stratum elapsed:  8.1s
```

Harness comparison: `0.6535013506183105 vs 0.6567462597046304  delta -0.00324491  (DIFFERENT)`.

## 2/train2_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 585feea04b9d41f481394a9e16f6793b6afb317c7ea23488c6a0f6754f8fe50e
source SHA-256: 41ddc9154e46284d24affe69c8a1f00c87e9c11a8d710ab59fd262eca40db0bd
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py: plan builds (78 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `8.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py']
   mean_test_score
0         0.656092
Variant score: 0.6560924967523893
Final Validation Performance: 0.6560924967523893
```

### original — pass

Exit status `0`; elapsed `7.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train2_sol2.py']
Final Validation Performance: 0.6602550432398859
```

### stratum — pass

Exit status `0`; elapsed `10.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train2_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.656092 │
└─────────┴──────────┘
stratum score:    0.6560924967523893
stratum elapsed:  8.2s
```

Harness comparison: `0.6560924967523893 vs 0.6602550432398859  delta -0.00416255  (DIFFERENT)`.

## 2/train3_improve0_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 8ca28c3e08a902cdf85e9a6896df519f837bbf86b86eae01f4bfe9ed4ef6c857
source SHA-256: 5afbe873478893e073b0f031c00b7c5855ec597d3ec298a5c02dcf9f1dcb0a5f
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py: plan builds (51 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `9.1` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py']
   mean_test_score
0         0.656041
Variant score: 0.6560405988610742
Final Validation Performance: 0.6560405988610742
```

### original — pass

Exit status `0`; elapsed `5.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve0_sol2.py']
Final Validation Performance: 0.6575771654877176
```

### stratum — pass

Exit status `0`; elapsed `9.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve0_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.656041 │
└─────────┴──────────┘
stratum score:    0.6560405988610742
stratum elapsed:  7.6s
```

Harness comparison: `0.6560405988610742 vs 0.6575771654877176  delta -0.00153657  (DIFFERENT)`.

## 2/train3_improve1_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 2259e1963eab3b0a45eb3165ebf64bab055b14b486ab0b9f756356ba898f5f6c
source SHA-256: 66c5d81adf502cb13028c5234fb0b2ae8ec3773002da655614c5a856c2283868
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py: plan builds (55 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `8.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py']
   mean_test_score
0         0.658973
Variant score: 0.6589732681480299
Final Validation Performance: 0.6589732681480299
```

### original — pass

Exit status `0`; elapsed `6.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve1_sol2.py']
Final Validation Performance: 0.6615357047839574
```

### stratum — pass

Exit status `0`; elapsed `7.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve1_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.658973 │
└─────────┴──────────┘
stratum score:    0.6589732681480299
stratum elapsed:  5.9s
```

Harness comparison: `0.6589732681480299 vs 0.6615357047839574  delta -0.00256244  (DIFFERENT)`.

## 2/train3_improve3_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 13ef770427af079980d3319f7ee35d5cc9388dd3e3948ea6b2d1658086802757
source SHA-256: e2fb003e3ce0fe797ed1ec0c88e2b502899b878bc62099206b411aecdca31c52
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py: plan builds (60 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `8.7` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py']
   mean_test_score
0         0.657522
Variant score: 0.6575220169831547
Final Validation Performance: 0.6575220169831547
```

### original — pass

Exit status `0`; elapsed `6.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve3_sol2.py']
Final Validation Performance: 0.6600325748197372
```

### stratum — pass

Exit status `0`; elapsed `8.4` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve3_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.657522 │
└─────────┴──────────┘
stratum score:    0.6575220169831547
stratum elapsed:  6.5s
```

Harness comparison: `0.6575220169831547 vs 0.6600325748197372  delta -0.00251056  (DIFFERENT)`.

## 2/train3_improve4_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 925a4e07b25e8cbe6126155f8868205d24b7e9c98aa4a3b537df5fdcd644c4a4
source SHA-256: 0fe6d4f7b7433e35b9ddb85103a0406b7c3549c28aaf524a6cf86609393391da
```

### check — pass

Exit status `0`; elapsed `2.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py: plan builds (60 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 4 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `9.5` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py']
   mean_test_score
0         0.652472
Variant score: 0.6524722375954393
Final Validation Performance: 0.6524722375954393
```

### original — pass

Exit status `0`; elapsed `11.2` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train3_improve4_sol2.py']
Final Validation Performance: 0.6598708951799758
```

### stratum — pass

Exit status `0`; elapsed `8.8` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train3_improve4_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.652472 │
└─────────┴──────────┘
stratum score:    0.6524722375954393
stratum elapsed:  6.9s
```

Harness comparison: `0.6524722375954393 vs 0.6598708951799758  delta -0.00739866  (DIFFERENT)`.

## 2/train4_sol2.py

Verdict: **REJECT**.

```text
plan SHA-256: 5f9995cfb6e11122b0b557396fdad1ff43df99080e252117f5091468383bf91f
source SHA-256: 66c5d81adf502cb13028c5234fb0b2ae8ec3773002da655614c5a856c2283868
```

### check — pass

Exit status `0`; elapsed `1.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py: plan builds (55 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 0 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `8.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py']
   mean_test_score
0         0.658973
Variant score: 0.6589732681480299
Final Validation Performance: 0.6589732681480299
```

### original — pass

Exit status `0`; elapsed `7.0` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/2/train4_sol2.py']
Final Validation Performance: 0.6615357047839574
```

### stratum — pass

Exit status `0`; elapsed `7.6` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/2/train4_sol2.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.658973 │
└─────────┴──────────┘
stratum score:    0.6589732681480299
stratum elapsed:  5.7s
```

Harness comparison: `0.6589732681480299 vs 0.6615357047839574  delta -0.00256244  (DIFFERENT)`.

## ensemble/ensemble0.py

Verdict: **REJECT**.

```text
plan SHA-256: fac60b983ca1bee5b361f16f9c969ecbfdfb1c135726a5993e31c6993347a8f1
source SHA-256: 4a36ff191adaa51bd559d0d6dbfb303eff610d2f972cd1197b9ccb31018012a1
```

### check — pass

Exit status `0`; elapsed `2.3` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '-m', 'skrubify', '--check', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py', '--build-timeout', '90']
OK   /home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py: plan builds (50 nodes) · cv=ShuffleSplit(n_splits=1, random_state=42, test_size=0.2, train_size=None) · 0 check error(s), 1 warning(s)
```

### skrub — pass

Exit status `0`; elapsed `27.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py']
   mean_test_score
0         0.665172
Variant score: 0.6651721830755908
Final Validation Performance: 0.6651721830755908
```

### original — pass

Exit status `0`; elapsed `26.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/pipelines/ensemble/ensemble0.py']
Final Validation Performance: 0.6611882901609301
```

### stratum — pass

Exit status `0`; elapsed `20.9` seconds.

```text
COMMAND: ['/home/tim/mle-trajectories/.venv/bin/python', '/home/tim/mle-trajectories/.agents/skills/verify-skrubify/run_stratum.py', '/home/tim/mle-trajectories/mercedes-benz-greener-manufacturing/mle_star_flash_run_1/skrubify/ensemble/ensemble0.py']
shape: (1, 2)
┌─────────┬──────────┐
│ id      ┆ scores   │
│ ---     ┆ ---      │
│ str     ┆ f64      │
╞═════════╪══════════╡
│ default ┆ 0.665172 │
└─────────┴──────────┘
stratum score:    0.6651721830755908
stratum elapsed:  18.4s
```

Harness comparison: `0.6651721830755908 vs 0.6611882901609301  delta +0.00398389  (DIFFERENT)`.
