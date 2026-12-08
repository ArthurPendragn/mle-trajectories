from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

import pandas as pd

import import_mle_star as imp
from task_split.core import prepare as task_split_prepare
from website.backend import registry


def _make_synthetic_mle_star_repo(
    root: Path,
    *,
    workspace_name: str = "ws_baseline_3_7_flash_r1",
    task_name: str = "synthetic-task",
    meta: dict | None = None,
    include_meta: bool = True,
    use_skrub: bool = False,
    lower: bool = False,
    metric_in_desc: str = "accuracy",
    task_desc: str | None = None,
    drop_disk_file: str | None = None,
) -> tuple[Path, Path]:
    repo = root / "mle-star-stratum"
    run_dir = repo / "machine_learning_engineering" / "workspace" / workspace_name / task_name
    sol1 = run_dir / "1"
    sol2 = run_dir / "2"
    ens = run_dir / "ensemble"
    for d in (
        sol1 / "model_candidates",
        sol1 / "input",
        sol1 / "catboost_info",
        sol1 / "__pycache__",
        sol2 / "model_candidates",
        sol2 / "input",
        sol2 / "catboost_info",
        ens / "final",
        ens / "input",
        ens / "catboost_info",
        run_dir / ".adk",
    ):
        d.mkdir(parents=True)

    sol1_codes = {
        "init_code_1": "print('sol1 init 1')\n",
        "init_code_2": "print('sol1 init 2')\n",
        "train0_0": "print('sol1 merge 0')\n",
        "train0": "print('sol1 base 0')\n",
        "ablation_0": "print('sol1 ablation 0')\n",
        "train0_improve0": "print('sol1 improve 0')\n",
        "train1": "print('sol1 improve 0')\n",
    }
    sol2_codes = {
        "init_code_1": "print('sol2 init 1')\n",
        "init_code_2": "print('sol2 init 2')\n",
        "train0_0": "print('sol2 merge 0')\n",
        "train0": "print('sol2 base 0')\n",
        "ablation_0": "print('sol2 ablation 0')\n",
        "train0_improve0": "print('sol2 improve 0')\n",
        "train1": "print('sol2 improve 0')\n",
    }
    ens_codes = {
        "ensemble0": "print('ensemble 0')\n",
        "final_solution": "print('final solution')\n",
    }

    for stem, code in sol1_codes.items():
        if drop_disk_file != f"1/{stem}.py":
            (sol1 / f"{stem}.py").write_text(code, encoding="utf-8")
    for stem, code in sol2_codes.items():
        if drop_disk_file != f"2/{stem}.py":
            (sol2 / f"{stem}.py").write_text(code, encoding="utf-8")
    for stem, code in ens_codes.items():
        if drop_disk_file != f"ensemble/{stem}.py":
            (ens / f"{stem}.py").write_text(code, encoding="utf-8")

    (sol1 / "model_candidates" / "model_1.txt").write_text("LightGBM\n", encoding="utf-8")
    (sol1 / "model_candidates" / "model_2.txt").write_text("CatBoost\n", encoding="utf-8")
    (sol2 / "model_candidates" / "model_1.txt").write_text("XGBoost\n", encoding="utf-8")

    (sol1 / "input" / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (sol1 / "catboost_info" / "learn_error.tsv").write_text("iter\tloss\n", encoding="utf-8")
    (sol1 / "submission.csv").write_text("y\n0\n", encoding="utf-8")
    (sol1 / "__pycache__" / "init_code_1.cpython-314.pyc").write_bytes(b"\x00\x01")
    (sol2 / "input" / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (sol2 / "catboost_info" / "meta.tsv").write_text("x\n", encoding="utf-8")
    (sol2 / "submission.csv").write_text("y\n1\n", encoding="utf-8")
    (ens / "final" / "submission.csv").write_text("y\n1\n", encoding="utf-8")
    (ens / "final" / "extra.py").write_text("# should not be copied\n", encoding="utf-8")
    (ens / "input" / "test.csv").write_text("a\n1\n", encoding="utf-8")
    (ens / "catboost_info" / "meta.tsv").write_text("x\n", encoding="utf-8")
    (run_dir / ".adk" / "session.json").write_text("{}", encoding="utf-8")

    description = task_desc or (
        f"# Task\n\nPredict the target for {task_name}\nacross tabular features.\n\n"
        f"Extra details paragraph.\n\n# Metric\n\n{metric_in_desc}\n"
    )
    state: dict = {
        "task_name": task_name,
        "task_type": "Tabular Classification",
        "lower": lower,
        "workspace_dir": f"machine_learning_engineering/workspace/{workspace_name}",
        "agent_model": "gemini-3.7-flash",
        "use_skrub": use_skrub,
        "seed": 42,
        "num_solutions": 2,
        "task_description": description,
        "refine_plans_0_1": ["Add feature interactions"],
        "refine_plans_0_2": ["Tune learning rate"],
        "ablation_summary_0_1": "Feature scaling helps most",
        "ablation_summary_0_2": "Encoding helps most",
        "ensemble_plans": ["Weighted blend of sol1 and sol2"],
    }

    def add_step(key: str, code: str, score: float | None, ablation: str | None = None) -> None:
        state[key.replace("_exec_result", "")] = code
        rec: dict = {"execution_time": 1.25, "returncode": 0, "score": score}
        if ablation is not None:
            rec["ablation_result"] = ablation
        state[key] = rec

    add_step("init_code_exec_result_1_1", sol1_codes["init_code_1"], 0.80)
    add_step("init_code_exec_result_1_2", sol1_codes["init_code_2"], 0.82)
    add_step("merger_code_exec_result_1_0", sol1_codes["train0_0"], 0.83)
    add_step("train_code_exec_result_0_1", sol1_codes["train0"], 0.83)
    add_step("ablation_code_exec_result_0_1", sol1_codes["ablation_0"], None, ablation="ok")
    add_step("train_code_improve_exec_result_0_0_1", sol1_codes["train0_improve0"], 0.85)
    add_step("train_code_exec_result_1_1", sol1_codes["train1"], 0.85)

    add_step("init_code_exec_result_2_1", sol2_codes["init_code_1"], 0.79)
    add_step("init_code_exec_result_2_2", sol2_codes["init_code_2"], 0.81)
    add_step("merger_code_exec_result_2_0", sol2_codes["train0_0"], 0.84)
    add_step("train_code_exec_result_0_2", sol2_codes["train0"], 0.84)
    add_step("ablation_code_exec_result_0_2", sol2_codes["ablation_0"], None, ablation="ok")
    add_step("train_code_improve_exec_result_0_0_2", sol2_codes["train0_improve0"], 0.86)
    add_step("train_code_exec_result_1_2", sol2_codes["train1"], 0.86)

    add_step("ensemble_code_exec_result_0", ens_codes["ensemble0"], 0.87)
    add_step("submission_code_exec_result", ens_codes["final_solution"], 0.87)

    (run_dir / "final_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    if include_meta:
        holdout_dir = repo / "eval" / "holdouts" / task_name
        holdout_dir.mkdir(parents=True)
        meta_payload = meta if meta is not None else {
            "task_name": task_name,
            "task_type": "Tabular Classification",
            "target_columns": ["Survived"],
            "metric": "accuracy",
            "lower": lower,
            "test_size": 0.2,
            "seed": 42,
            "stratify": True,
            "source_csv": f"/cache/{task_name}/train.csv",
            "competition": task_name,
            "dataset": None,
            "n_train": 80,
            "n_test": 20,
            "n_source": 100,
        }
        (holdout_dir / "meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return repo, run_dir


class ImportMleStarTest(unittest.TestCase):
    def test_derive_run_name_and_label(self) -> None:
        self.assertEqual(imp.derive_run_name("ws_baseline_3_7_flash_r1"), "mle_star_flash_run_1")
        self.assertEqual(imp.derive_run_name("ws_baseline_3_7_flash_r2"), "mle_star_flash_run_2")
        self.assertEqual(
            imp.derive_run_name("ws_skrub_3_7_flash_eagerfix_r1"),
            "mle_star_skrub_flash_run_1",
        )
        self.assertEqual(imp.derive_run_name("custom_ws"), "mle_star_custom_ws")
        self.assertEqual(imp.derive_run_label("mle_star_flash_run_1"), "MLE-STAR flash run 1")
        self.assertEqual(
            imp.derive_run_label("mle_star_skrub_flash_run_1"),
            "MLE-STAR skrub flash run 1",
        )

    def test_full_competition_import_and_end_to_end_task_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "mle-trajectories"
            target_repo.mkdir()
            _, run_dir = _make_synthetic_mle_star_repo(base, task_name="toy-titanic")

            rc = imp.main([str(run_dir), "--repo-root", str(target_repo)])
            self.assertEqual(rc, 0)

            ds_dir = target_repo / "toy-titanic"
            out_run = ds_dir / "mle_star_flash_run_1"
            self.assertTrue(out_run.is_dir())

            self.assertTrue((out_run / "pipelines" / "1" / "init_code_1.py").is_file())
            self.assertTrue((out_run / "pipelines" / "1" / "train0_improve0.py").is_file())
            self.assertTrue((out_run / "pipelines" / "2" / "init_code_1_sol2.py").is_file())
            self.assertTrue((out_run / "pipelines" / "2" / "train0_sol2.py").is_file())
            self.assertFalse((out_run / "pipelines" / "2" / "train0.py").exists())
            self.assertTrue((out_run / "pipelines" / "ensemble" / "ensemble0.py").is_file())
            self.assertTrue((out_run / "pipelines" / "ensemble" / "final_solution.py").is_file())

            self.assertTrue((out_run / "pipelines" / "1" / "model_candidates" / "model_1.txt").is_file())
            self.assertTrue((out_run / "pipelines" / "2" / "model_candidates" / "model_1.txt").is_file())

            self.assertFalse((out_run / "pipelines" / "1" / "input").exists())
            self.assertFalse((out_run / "pipelines" / "1" / "catboost_info").exists())
            self.assertFalse((out_run / "pipelines" / "1" / "submission.csv").exists())
            self.assertFalse((out_run / "pipelines" / "1" / "__pycache__").exists())
            self.assertFalse((out_run / "pipelines" / "ensemble" / "final").exists())
            self.assertFalse((out_run / ".adk").exists())

            self.assertEqual(
                (out_run / "final_state.json").read_bytes(),
                (run_dir / "final_state.json").read_bytes(),
            )

            run_cfg = tomllib.loads((out_run / "run.toml").read_text())
            self.assertEqual(run_cfg["agent"], "mle-star")
            self.assertEqual(run_cfg["label"], "MLE-STAR flash run 1")
            self.assertEqual(
                run_cfg["note"],
                "Imported from ws_baseline_3_7_flash_r1/toy-titanic. Model gemini-3.7-flash, use_skrub=false",
            )

            ds_cfg = tomllib.loads((ds_dir / "dataset.toml").read_text())
            self.assertEqual(ds_cfg["task"], "Predict the target for toy-titanic across tabular features.")
            self.assertEqual(ds_cfg["metric"], {"name": "accuracy", "lower_is_better": False})
            self.assertEqual(ds_cfg["prepare"]["competition"], "toy-titanic")
            self.assertEqual(ds_cfg["prepare"]["target"], "Survived")
            self.assertEqual(ds_cfg["prepare"]["strategy"], "stratified")

            get_data = ds_dir / "get_data.sh"
            self.assertTrue(get_data.is_file())
            self.assertTrue(bool(os.stat(get_data).st_mode & stat.S_IXUSR))
            script_text = get_data.read_text()
            self.assertIn('kaggle competitions download -c "$SLUG" -p "$RAW"', script_text)
            self.assertIn('"$PY" -m task_split "$DIR"', script_text)
            syntax = subprocess.run(["bash", "-n", str(get_data)], capture_output=True, text=True)
            self.assertEqual(syntax.returncode, 0, syntax.stderr)

            data_md = (ds_dir / "DATA.md").read_text()
            self.assertIn("https://www.kaggle.com/competitions/toy-titanic", data_md)
            self.assertIn("scoring/answer.csv", data_md)

            loaded = registry.load_dataset(ds_dir)
            self.assertEqual(loaded.warnings, [])
            self.assertEqual(len(loaded.runs), 1)
            reg_run = loaded.runs[0]
            self.assertEqual(reg_run.warnings, [])
            self.assertIsNotNone(reg_run.originals)
            have, total = reg_run.coverage(reg_run.originals)
            self.assertEqual((have, total), (16, 16))

            raw_dir = ds_dir / "raw"
            raw_dir.mkdir()
            df = pd.DataFrame({
                "PassengerId": range(50),
                "Age": [20 + (i % 30) for i in range(50)],
                "Survived": [0] * 30 + [1] * 20,
            })
            with zipfile.ZipFile(raw_dir / "train.csv.zip", "w") as zf:
                zf.writestr("train.csv", df.to_csv(index=False))

            prep_res = task_split_prepare(ds_dir)
            self.assertEqual((prep_res.n_source, prep_res.n_train, prep_res.n_test), (50, 40, 10))
            self.assertTrue((ds_dir / "input" / "train.csv").is_file())
            self.assertTrue((ds_dir / "input" / "test.csv").is_file())
            self.assertTrue((ds_dir / "scoring" / "answer.csv").is_file())
            self.assertNotIn("Survived", pd.read_csv(ds_dir / "input" / "test.csv").columns)
            self.assertEqual(list(pd.read_csv(ds_dir / "scoring" / "answer.csv").columns), ["Survived"])

    def test_kaggle_dataset_multi_target_groups_and_max_rows_variants(self) -> None:
        variants = [
            (
                "california-housing",
                {
                    "task_name": "california-housing",
                    "target_columns": ["median_house_value"],
                    "metric": "root_mean_squared_error",
                    "lower": True,
                    "test_size": 0.2,
                    "seed": 42,
                    "stratify": False,
                    "source_csv": "/cache/housing.csv",
                    "competition": None,
                    "dataset": "camnugent/california-housing-prices",
                    "n_train": 16512,
                    "n_test": 4128,
                    "n_source": 20640,
                },
                True,
            ),
            (
                "nomad2018",
                {
                    "task_name": "nomad2018",
                    "target_columns": ["formation_energy_ev_natom", "bandgap_energy_ev"],
                    "metric": "root_mean_squared_logarithmic_error",
                    "lower": True,
                    "test_size": 0.2,
                    "seed": 42,
                    "stratify": False,
                    "split": {"strategy": "rows", "group_column": None},
                    "preprocess": None,
                    "max_rows": None,
                    "source_csv": "/cache/train.csv",
                    "competition": "nomad2018-predict-transparent-conductors",
                    "dataset": None,
                    "n_train": 1920,
                    "n_test": 480,
                    "n_source": 2400,
                },
                True,
            ),
            (
                "ventilator",
                {
                    "task_name": "ventilator",
                    "target_columns": ["pressure"],
                    "metric": "mean_absolute_error",
                    "lower": True,
                    "test_size": 0.2,
                    "seed": 42,
                    "stratify": False,
                    "split": {"strategy": "groups", "group_column": "breath_id"},
                    "preprocess": "ventilator",
                    "source_csv": "/cache/train.csv",
                    "competition": "ventilator-pressure-prediction",
                    "dataset": None,
                },
                True,
            ),
            (
                "tps-dec-2021",
                {
                    "task_name": "tps-dec-2021",
                    "target_columns": ["Cover_Type"],
                    "metric": "accuracy",
                    "lower": False,
                    "test_size": 0.2,
                    "seed": 42,
                    "stratify": True,
                    "split": {"strategy": "stratified", "group_column": None},
                    "preprocess": "tps_dec_2021",
                    "max_rows": 100000,
                    "source_csv": "/cache/train.csv",
                    "competition": "tabular-playground-series-dec-2021",
                    "dataset": None,
                    "n_train": 80000,
                    "n_test": 20000,
                    "n_source": 100000,
                },
                False,
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            target_repo.mkdir()
            for task_name, meta, lower in variants:
                sub = base / f"src_{task_name}"
                _, run_dir = _make_synthetic_mle_star_repo(
                    sub,
                    task_name=task_name,
                    meta=meta,
                    lower=lower,
                )
                plan = imp.build_import_plan(run_dir, repo_root=target_repo)
                report = imp.execute_import(plan)
                self.assertEqual(report.warnings, ())
                ds_dir = target_repo / task_name

                cfg = tomllib.loads((ds_dir / "dataset.toml").read_text())
                prep = cfg["prepare"]
                if meta["dataset"]:
                    self.assertEqual(prep["dataset"], meta["dataset"])
                    self.assertNotIn("competition", prep)
                    self.assertEqual(prep["train_file"], "housing.csv")
                    self.assertIn(
                        'kaggle datasets download -d "$SLUG" --unzip -p "$RAW"',
                        (ds_dir / "get_data.sh").read_text(),
                    )
                    self.assertIn(
                        f"https://www.kaggle.com/datasets/{meta['dataset']}",
                        (ds_dir / "DATA.md").read_text(),
                    )
                else:
                    self.assertEqual(prep["competition"], meta["competition"])
                    self.assertIn(
                        'kaggle competitions download -c "$SLUG" -p "$RAW"',
                        (ds_dir / "get_data.sh").read_text(),
                    )
                if len(meta["target_columns"]) == 1:
                    self.assertEqual(prep["target"], meta["target_columns"][0])
                else:
                    self.assertEqual(prep["target"], meta["target_columns"])

                if meta.get("max_rows") is not None:
                    self.assertEqual(prep["max_rows"], meta["max_rows"])
                else:
                    self.assertNotIn("max_rows", prep)

                if (meta.get("split") or {}).get("group_column"):
                    self.assertEqual(prep["group_column"], "breath_id")
                else:
                    self.assertNotIn("group_column", prep)

                if meta.get("preprocess"):
                    self.assertEqual(prep["preprocess"], meta["preprocess"])
                else:
                    self.assertNotIn("preprocess", prep)

                syntax = subprocess.run(
                    ["bash", "-n", str(ds_dir / "get_data.sh")],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(syntax.returncode, 0, syntax.stderr)

                loaded = registry.load_dataset(ds_dir)
                self.assertEqual(loaded.warnings, [])
                self.assertEqual(loaded.runs[0].warnings, [])

    def test_idempotency_force_and_second_run_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            target_repo.mkdir()
            _, run1 = _make_synthetic_mle_star_repo(
                base / "r1",
                workspace_name="ws_baseline_3_7_flash_r1",
                task_name="titanic",
            )
            _, run2 = _make_synthetic_mle_star_repo(
                base / "r2",
                workspace_name="ws_baseline_3_7_flash_r2",
                task_name="titanic",
            )

            plan1 = imp.build_import_plan(run1, repo_root=target_repo)
            rep1 = imp.execute_import(plan1)
            self.assertEqual(rep1.created_dataset_files, ("dataset.toml", "get_data.sh", "DATA.md"))

            ds_dir = target_repo / "titanic"
            marker = "# custom comment kept\n"
            (ds_dir / "dataset.toml").write_text(
                marker + (ds_dir / "dataset.toml").read_text(),
                encoding="utf-8",
            )
            sentinel = (ds_dir / "mle_star_flash_run_1" / "run.toml").read_text()

            with self.assertRaises(imp.ImportSpecError):
                imp.execute_import(plan1, force=False)
            self.assertEqual((ds_dir / "mle_star_flash_run_1" / "run.toml").read_text(), sentinel)

            rep1_force = imp.execute_import(plan1, force=True)
            self.assertEqual(rep1_force.created_dataset_files, ())
            self.assertTrue((ds_dir / "dataset.toml").read_text().startswith(marker))

            (ds_dir / "DATA.md").unlink()
            plan2 = imp.build_import_plan(run2, repo_root=target_repo)
            rep2 = imp.execute_import(plan2)
            self.assertEqual(rep2.run_dir.name, "mle_star_flash_run_2")
            self.assertEqual(rep2.created_dataset_files, ("DATA.md",))
            self.assertTrue((ds_dir / "DATA.md").is_file())
            self.assertTrue((ds_dir / "dataset.toml").read_text().startswith(marker))

    def test_existing_dataset_without_prepare_or_conflicting_prepare_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            ds_no_prep = target_repo / "nyc_taxi_fare"
            ds_no_prep.mkdir(parents=True)
            (ds_no_prep / "dataset.toml").write_text(
                'label = "NYC"\ntask = "regression"\n\n[metric]\nname = "rmse"\nlower_is_better = true\n',
                encoding="utf-8",
            )

            _, run_dir = _make_synthetic_mle_star_repo(base / "src", task_name="nyc_taxi_fare")
            plan = imp.build_import_plan(run_dir, repo_root=target_repo)
            with self.assertRaises(imp.ImportSpecError) as ctx:
                imp.execute_import(plan)
            self.assertIn("no [prepare]", str(ctx.exception))
            self.assertFalse(plan.run_dir.exists())

            ds_conflict = target_repo / "conflict_ds"
            ds_conflict.mkdir(parents=True)
            (ds_conflict / "dataset.toml").write_text(
                'label = "C"\ntask = "t"\n\n[metric]\nname = "accuracy"\nlower_is_better = false\n\n'
                '[prepare]\ncompetition = "nyc_taxi_fare"\ntrain_file = "train.csv"\n'
                'target = "Survived"\ntest_size = 0.2\nseed = 999\nstrategy = "stratified"\n',
                encoding="utf-8",
            )
            plan_conflict = imp.build_import_plan(
                run_dir,
                repo_root=target_repo,
                dataset="conflict_ds",
            )
            with self.assertRaises(imp.ImportSpecError) as ctx2:
                imp.execute_import(plan_conflict)
            self.assertIn("seed", str(ctx2.exception))
            self.assertFalse(plan_conflict.run_dir.exists())

    def test_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            target_repo.mkdir()
            _, run_dir = _make_synthetic_mle_star_repo(base / "src", task_name="dry-task")

            rc = imp.main([str(run_dir), "--repo-root", str(target_repo), "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertFalse((target_repo / "dry-task").exists())

    def test_missing_trajectory_pipeline_file_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            target_repo.mkdir()
            _, run_dir = _make_synthetic_mle_star_repo(
                base / "src",
                task_name="broken-task",
                drop_disk_file="2/train0_improve0.py",
            )
            with self.assertRaises(imp.ImportSpecError) as ctx:
                imp.build_import_plan(run_dir, repo_root=target_repo)
            self.assertIn("train0_improve0_sol2", str(ctx.exception))

    def test_missing_meta_json_fails_loudly_for_new_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            target_repo = base / "repo"
            target_repo.mkdir()
            _, run_dir = _make_synthetic_mle_star_repo(
                base / "src",
                task_name="no-meta-task",
                include_meta=False,
            )
            plan = imp.build_import_plan(run_dir, repo_root=target_repo)
            self.assertIsNone(plan.dataset.prepare)
            with self.assertRaises(imp.ImportSpecError) as ctx:
                imp.execute_import(plan)
            self.assertIn("meta.json", str(ctx.exception))
            self.assertFalse((target_repo / "no-meta-task").exists())


if __name__ == "__main__":
    unittest.main()
