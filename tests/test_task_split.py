from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from task_split.__main__ import main as task_split_main
from task_split.core import SplitError, prepare, read_labeled_csv, unzip_archives


def _write_dataset(
    root: Path,
    name: str,
    prepare_toml: str,
    csv_name: str = "train.csv",
    df: pd.DataFrame | None = None,
) -> Path:
    ds = root / name
    (ds / "raw").mkdir(parents=True)
    (ds / "dataset.toml").write_text(
        f'label = "{name}"\n\n[prepare]\n{prepare_toml}\n',
        encoding="utf-8",
    )
    if df is not None:
        df.to_csv(ds / "raw" / csv_name, index=False)
    return ds


class TaskSplitTest(unittest.TestCase):
    def test_rows_split_basic_and_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({
                "id": range(50),
                "x1": [i * 0.5 for i in range(50)],
                "y": [float(i * 2 + 1) for i in range(50)],
            })
            ds = _write_dataset(
                Path(tmp),
                "reg_task",
                'competition = "reg"\ntrain_file = "train.csv"\ntarget = "y"\ntest_size = 0.2\nseed = 42\nstrategy = "rows"',
                df=df,
            )
            res = prepare(ds)
            self.assertEqual(res.n_source, 50)
            self.assertEqual(res.n_train, 40)
            self.assertEqual(res.n_test, 10)
            self.assertEqual(res.strategy, "rows")

            train_df = pd.read_csv(res.train_csv)
            test_df = pd.read_csv(res.test_csv)
            answer_df = pd.read_csv(res.answer_csv)

            self.assertEqual(list(train_df.columns), ["id", "x1", "y"])
            self.assertEqual(list(test_df.columns), ["id", "x1"])
            self.assertEqual(list(answer_df.columns), ["y"])
            self.assertEqual(len(test_df), len(answer_df))
            self.assertEqual(set(train_df["id"]) | set(test_df["id"]), set(range(50)))
            self.assertEqual(set(train_df["id"]) & set(test_df["id"]), set())
            for row_id, ans in zip(test_df["id"], answer_df["y"]):
                self.assertAlmostEqual(ans, row_id * 2 + 1)

            first_test = res.test_csv.read_bytes()
            first_ans = res.answer_csv.read_bytes()
            prepare(ds)
            self.assertEqual(res.test_csv.read_bytes(), first_test)
            self.assertEqual(res.answer_csv.read_bytes(), first_ans)

    def test_stratified_split_preserves_class_balance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({
                "id": range(100),
                "f": [i % 7 for i in range(100)],
                "Survived": [0] * 70 + [1] * 30,
            })
            ds = _write_dataset(
                Path(tmp),
                "clf_task",
                'competition = "titanic"\ntarget = "Survived"\ntest_size = 0.2\nseed = 42\nstrategy = "stratified"',
                df=df,
            )
            res = prepare(ds)
            train_df = pd.read_csv(res.train_csv)
            ans_df = pd.read_csv(res.answer_csv)
            self.assertEqual(train_df["Survived"].value_counts().to_dict(), {0: 56, 1: 24})
            self.assertEqual(ans_df["Survived"].value_counts().to_dict(), {0: 14, 1: 6})

    def test_groups_split_with_ventilator_preprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for breath in range(20):
                for step in range(5):
                    rows.append({
                        "id": breath * 5 + step,
                        "breath_id": breath,
                        "u_in": float(step),
                        "pressure": float(breath + step * 0.1),
                    })
            df = pd.DataFrame(rows)
            ds = _write_dataset(
                Path(tmp),
                "ventilator",
                (
                    'competition = "ventilator-pressure-prediction"\n'
                    'target = "pressure"\n'
                    'test_size = 0.2\n'
                    'seed = 42\n'
                    'strategy = "groups"\n'
                    'group_column = "breath_id"\n'
                    'preprocess = "ventilator"'
                ),
                df=df,
            )
            res = prepare(ds)
            train_df = pd.read_csv(res.train_csv)
            test_df = pd.read_csv(res.test_csv)
            self.assertNotIn("pressure", test_df.columns)
            train_groups = set(train_df["breath_id"])
            test_groups = set(test_df["breath_id"])
            self.assertEqual(train_groups & test_groups, set())
            self.assertEqual(train_groups | test_groups, set(range(20)))
            self.assertEqual(len(test_groups), 4)
            self.assertEqual(len(test_df), 20)

    def test_ventilator_preprocess_missing_column_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({"id": range(10), "grp": [i // 2 for i in range(10)], "pressure": range(10)})
            ds = _write_dataset(
                Path(tmp),
                "bad_vent",
                'target = "pressure"\nstrategy = "groups"\ngroup_column = "grp"\npreprocess = "ventilator"',
                df=df,
            )
            with self.assertRaises(SplitError):
                prepare(ds)

    def test_multi_target_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({
                "id": range(40),
                "spacegroup": [i % 4 for i in range(40)],
                "formation_energy_ev_natom": [0.01 * i for i in range(40)],
                "bandgap_energy_ev": [1.0 + 0.05 * i for i in range(40)],
            })
            ds = _write_dataset(
                Path(tmp),
                "nomad",
                (
                    'competition = "nomad2018-predict-transparent-conductors"\n'
                    'target = ["formation_energy_ev_natom", "bandgap_energy_ev"]\n'
                    'test_size = 0.25\n'
                    'seed = 42\n'
                    'strategy = "rows"'
                ),
                df=df,
            )
            res = prepare(ds)
            self.assertEqual(res.n_train, 30)
            self.assertEqual(res.n_test, 10)
            test_df = pd.read_csv(res.test_csv)
            ans_df = pd.read_csv(res.answer_csv)
            self.assertEqual(list(test_df.columns), ["id", "spacegroup"])
            self.assertEqual(list(ans_df.columns), ["formation_energy_ev_natom", "bandgap_energy_ev"])
            for row_id, f_val, b_val in zip(
                test_df["id"],
                ans_df["formation_energy_ev_natom"],
                ans_df["bandgap_energy_ev"],
            ):
                self.assertAlmostEqual(f_val, 0.01 * row_id)
                self.assertAlmostEqual(b_val, 1.0 + 0.05 * row_id)

    def test_max_rows_reservoir_sampling_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "big.csv"
            df = pd.DataFrame({
                "id": range(500),
                "val": [i * 3 for i in range(500)],
                "y": [i % 4 for i in range(500)],
            })
            df.to_csv(csv_path, index=False)

            s1 = read_labeled_csv(csv_path, max_rows=50, seed=42)
            s2 = read_labeled_csv(csv_path, max_rows=50, seed=42)
            s3 = read_labeled_csv(csv_path, max_rows=50, seed=7)

            self.assertEqual(len(s1), 50)
            self.assertEqual(len(set(s1["id"])), 50)
            pd.testing.assert_frame_equal(s1, s2)
            self.assertNotEqual(list(s1["id"]), list(s3["id"]))
            self.assertTrue((s1["val"] == s1["id"] * 3).all())

            with self.assertRaises(SplitError):
                read_labeled_csv(csv_path, max_rows=0, seed=42)

    def test_tps_dec_2021_filters_singleton_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({
                "Id": range(41),
                "f1": range(41),
                "Cover_Type": [1] * 20 + [2] * 20 + [5],
            })
            ds = _write_dataset(
                Path(tmp),
                "tps",
                (
                    'competition = "tabular-playground-series-dec-2021"\n'
                    'target = "Cover_Type"\n'
                    'test_size = 0.2\n'
                    'seed = 42\n'
                    'strategy = "stratified"\n'
                    'preprocess = "tps_dec_2021"'
                ),
                df=df,
            )
            res = prepare(ds)
            self.assertEqual(res.n_source, 40)
            self.assertEqual(res.n_train, 32)
            self.assertEqual(res.n_test, 8)
            train_df = pd.read_csv(res.train_csv)
            ans_df = pd.read_csv(res.answer_csv)
            self.assertNotIn(5, set(train_df["Cover_Type"]))
            self.assertNotIn(5, set(ans_df["Cover_Type"]))

    def test_nested_zip_extraction_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({
                "id": range(30),
                "x": [i * 2 for i in range(30)],
                "target": [i % 2 for i in range(30)],
            })
            ds = _write_dataset(
                Path(tmp),
                "nested_comp",
                'competition = "old-comp"\ntrain_file = "train.csv"\ntarget = "target"\ntest_size = 0.2\nseed = 42\nstrategy = "stratified"',
                df=None,
            )
            inner_buf = io.BytesIO()
            with zipfile.ZipFile(inner_buf, "w") as z_inner:
                z_inner.writestr("train.csv", df.to_csv(index=False))
            with zipfile.ZipFile(ds / "raw" / "outer.zip", "w") as z_outer:
                z_outer.writestr("sub/train.csv.zip", inner_buf.getvalue())

            res = prepare(ds)
            self.assertEqual(res.n_source, 30)
            self.assertEqual(res.n_train, 24)
            self.assertEqual(res.n_test, 6)
            remaining_zips = list((ds / "raw").rglob("*.zip"))
            self.assertEqual(remaining_zips, [])
            self.assertTrue((ds / "raw" / "sub" / "train.csv").is_file())

    def test_zip_slip_relative_path_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            raw.mkdir()
            evil_zip = raw / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escaped.csv", "a,b\n1,2\n")

            with self.assertRaises(SplitError):
                unzip_archives(raw)
            self.assertFalse((base / "escaped.csv").exists())

    def test_zip_slip_absolute_path_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw = base / "raw"
            raw.mkdir()
            escaped_target = base / "abs_escaped.csv"
            evil_zip = raw / "evil_abs.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr(str(escaped_target), "a,b\n1,2\n")

            with self.assertRaises(SplitError):
                unzip_archives(raw)
            self.assertFalse(escaped_target.exists())

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({"id": range(20), "y": range(20)})
            ds = _write_dataset(
                Path(tmp),
                "cli_ok",
                'target = "y"\ntest_size = 0.2\nseed = 42',
                df=df,
            )
            self.assertEqual(task_split_main([str(ds)]), 0)
            self.assertEqual(task_split_main([str(Path(tmp) / "missing_ds")]), 2)


if __name__ == "__main__":
    unittest.main()
