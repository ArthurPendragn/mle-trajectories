# Missing-category semantics under pandas 3.0.2

These feature-only probes fit small encoders, not predictive models. The task’s current categorical input has no missing values; no current-input score movement is claimed.

The label-code rows below describe a **direct-Series** source call, `LabelEncoder().fit(series)` / `fit_transform(series)`. They do not establish a code change for every source encoder path.

| Operation | Source representation | Added literal fill representation |
| --- | --- | --- |
| Values | `['a', None, 'z', 'nan']` | `['a', 'nan', 'z', 'nan']` |
| Direct-Series label codes | `[0, 3, 2, 1]` | `[0.0, 1.0, 2.0, 1.0]` |
| Those codes after numeric zero fill | `[0, 3, 2, 1]` | `[0.0, 1.0, 2.0, 1.0]` |
| Pair strings | `['a_a', None, 'z_z', 'nan_nan']` | `['a_a', 'nan_nan', 'z_z', 'nan_nan']` |
| Mapped frequency | `[0.3333333333333333, 0.0, 0.3333333333333333, 0.3333333333333333]` | `[0.25, 0.5, 0.25, 0.5]` |

Repair verification established a source-call distinction: many test-reference label branches use `LabelEncoder().fit(list(set(train_strings).union(set(test_strings))))`. In the installed sklearn version, that mixed string/NaN list is coerced to Unicode, so NaN and a literal `"nan"` already become the same label. By contrast, fitting the equivalent concatenated pandas Series preserves a distinct final NaN class. For training values `['a', NaN, 'z', 'nan']` and reference `['b']`:

| Fit input containing the same training/reference values | Learned classes | Training codes |
| --- | --- | --- |
| Concatenated Series | `['a', 'b', 'nan', 'z', NaN]` | `[0, 4, 3, 2]` |
| Source list union | `['a', 'b', 'nan', 'z']` | `[0, 2, 3, 2]` |

A shared categorical fill can therefore leave that source list-union label path’s codes unchanged while still changing raw CatBoost missingness, OHE inputs, frequency/target groups or pair strings. Pair-label codes may also change because filling operands creates `"nan_a"`, while the source first propagates a missing pair and only later coerces that whole missing label.

The actual repairs preserve each exact source fit call and its learned classes dtype, including the direct-Series fallback when a test column is absent. They preserve raw missing values in the other branches and the source’s later map/numeric fallbacks. This clarification was established during repair verification; it corrects the explanation without changing the historical raw-review verdicts, score evidence or **49 REJECT / 6 ACCEPT** count.
