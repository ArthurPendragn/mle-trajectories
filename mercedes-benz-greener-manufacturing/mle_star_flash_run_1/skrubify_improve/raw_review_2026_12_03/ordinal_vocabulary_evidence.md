# Branch-1 ordinal vocabulary evidence

Input: `mercedes-benz-greener-manufacturing/input/train.csv`, **3,367 rows**. Exact outer `ShuffleSplit(n_splits=1,test_size=0.2,random_state=42)`: **2,693 training / 674 scored rows**. Read-only pandas/NumPy category sorting and lookup; no encoder or model fitted. Source object-column selection and `.astype(str)` lexicographic semantics retained. No categorical missing values occur in this input.

| Column | Full-table levels | Fold-training levels | Levels absent from training | Changed training entries | Changed scored entries with seen levels | Scored rows with unseen levels |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| X0 | 46 | 45 | `g` | 1543 | 409 | 1 |
| X1 | 27 | 27 | none | 0 | 0 | 0 |
| X2 | 43 | 41 | `au`, `o` | 697 | 204 | 4 |
| X3 | 7 | 7 | none | 0 | 0 | 0 |
| X4 | 4 | 4 | none | 0 | 0 | 0 |
| X5 | 29 | 28 | `y` | 0 | 0 | 1 |
| X6 | 12 | 12 | none | 0 | 0 | 0 |
| X8 | 25 | 25 | none | 0 | 0 | 0 |

Totals across columns: **2,240 training entries** change code; these involve **1,873 distinct training rows**. **613 scored entries** at known levels change code. **5 distinct scored rows** contain an unseen level; **501 distinct scored rows** have at least one changed code, including unknowns.

X0: removing `g` shifts the 18 known levels `h, i, j, k, l, m, n, o, q, r, s, t, u, v, w, x, y, z` down by one code. X2: removing `au` shifts `av, aw, ay, b, c, d, e, f, g, h, i, k, l, m, n` down by one and removing `o` additionally shifts `p, q, r, s, t, x, y, z` down by two relative to the full-table code. X5: missing `y` is the final level, so existing known codes stay unchanged.

The allowed fold-local encoder maps holdout-only levels to `unknown_value=-1`; the source full-table encoder gives those levels ordinary learned codes. This explains why a legitimate vocabulary-leak fix can change many matrix entries even though only six unseen-category entries occur across five scored rows. It supports the identified cause of a score delta; it does not quantify the score impact or establish equality of complete model inputs.
