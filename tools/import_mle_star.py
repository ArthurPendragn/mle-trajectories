"""Import a baseline MLE-STAR run from mle-star-stratum into this repository.

Copies every executed pipeline script, ``model_candidates/*.txt``, and
``final_state.json``, writes ``run.toml``, and scaffolds reproducible dataset
metadata (``dataset.toml``, ``get_data.sh``, ``DATA.md``) backed by
``tools/task_split`` from ``eval/holdouts/<task>/meta.json``.

Usage:
    python tools/import_mle_star.py RUN_DIR [options]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import sys
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_TOOLS_DIR = REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from website.backend import registry  # noqa: E402


class ImportSpecError(Exception):
    """Raised when the source run, holdout metadata, or target dataset is invalid."""


@dataclass(frozen=True)
class PrepareSpec:
    source_kind: Literal["competition", "dataset"]
    source_id: str
    train_file: str
    targets: tuple[str, ...]
    test_size: float
    seed: int
    strategy: Literal["rows", "stratified", "groups"]
    group_column: str | None
    preprocess: str | None
    max_rows: int | None
    n_train: int | None
    n_test: int | None
    n_source: int | None


@dataclass(frozen=True)
class SourceRunSpec:
    run_dir: Path
    workspace_name: str
    task_name: str
    agent_model: str | None
    use_skrub: bool
    lower_is_better: bool
    task_type: str | None
    task_description: str
    solution_dirs: tuple[tuple[str, Path], ...]
    ensemble_dir: Path | None


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    label: str
    task: str
    metric_name: str
    lower_is_better: bool
    prepare: PrepareSpec | None


@dataclass(frozen=True)
class FileCopy:
    src: Path
    dst_rel: Path


@dataclass(frozen=True)
class HoldoutScore:
    score: float
    metric: str
    n_rows: int
    pipeline: str | None
    scored_at: str
    note: str | None
    final_note: str | None


@dataclass(frozen=True)
class ImportPlan:
    source: SourceRunSpec
    dataset: DatasetSpec
    dataset_dir: Path
    run_name: str
    run_dir: Path
    run_label: str
    run_note: str
    copies: tuple[FileCopy, ...]
    expected_modules: tuple[str, ...]
    dataset_exists: bool
    holdout_score: HoldoutScore | None = None


@dataclass(frozen=True)
class ImportReport:
    dataset_dir: Path
    run_dir: Path
    n_pipelines: int
    n_steps: int
    created_dataset_files: tuple[str, ...]
    warnings: tuple[str, ...]
    test_score: float | None = None


_WORKSPACE_RE = re.compile(
    r"^ws_(baseline|skrub)_(?:(?:\d+_)+)?([a-z][a-z0-9]*)(?:_[a-z0-9]+)*_r(\d+)$"
)
_ACRONYMS = {"nyc": "NYC", "tps": "TPS", "ml": "ML", "ai": "AI", "id": "ID"}


def derive_run_name(workspace_name: str) -> str:
    """Derive a corpus run folder name from an MLE-STAR workspace name."""
    m = _WORKSPACE_RE.match(workspace_name)
    if not m:
        return f"mle_star_{workspace_name}"
    mode, tier, run_num = m.groups()
    if mode == "skrub":
        return f"mle_star_skrub_{tier}_run_{run_num}"
    return f"mle_star_{tier}_run_{run_num}"


def derive_run_label(run_name: str) -> str:
    """Derive a human-readable run label from a run folder name."""
    if run_name.startswith("mle_star_"):
        rest = run_name[len("mle_star_"):]
        return "MLE-STAR " + rest.replace("_", " ")
    return run_name.replace("_", " ")


def derive_dataset_label(name: str) -> str:
    """Derive a human-readable dataset label from a folder/task slug."""
    tokens = [t for t in re.split(r"[-_]+", name) if t]
    if not tokens:
        return name
    words = [_ACRONYMS.get(t.lower(), t.capitalize()) for t in tokens]
    return " ".join(words)


def _extract_markdown_section(text: str, heading: str) -> str:
    lines = text.splitlines()
    target = re.compile(rf"^\s*#+\s+{re.escape(heading)}\s*$", re.IGNORECASE)
    any_heading = re.compile(r"^\s*#+\s+")
    collecting = False
    buf: list[str] = []
    for line in lines:
        if collecting:
            if any_heading.match(line):
                break
            buf.append(line)
        elif target.match(line):
            collecting = True
    return "\n".join(buf).strip()


def extract_task_blurb(task_description: str, fallback: str) -> str:
    """First paragraph under ``# Task`` in ``task_description``, newlines collapsed."""
    section = _extract_markdown_section(task_description, "Task")
    if section:
        first_para = re.split(r"\n\s*\n", section, maxsplit=1)[0]
        collapsed = " ".join(first_para.split())
        if collapsed:
            return collapsed
    return fallback


def extract_metric_name(meta: dict | None, task_description: str) -> str:
    """Metric name from ``meta.json`` or fallback from ``# Metric`` in ``task_description``."""
    if meta and isinstance(meta.get("metric"), str) and meta["metric"].strip():
        return meta["metric"].strip()
    section = _extract_markdown_section(task_description, "Metric")
    for line in section.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return "unknown"


def find_meta_json(
    run_dir: Path,
    task_name: str,
    mle_star_repo: Path | None = None,
) -> Path | None:
    """Locate ``eval/holdouts/<task_name>/meta.json``."""
    rel = Path("eval") / "holdouts" / task_name / "meta.json"
    if mle_star_repo is not None:
        repo = mle_star_repo.resolve()
        if not (repo / "eval" / "holdouts").is_dir():
            raise ImportSpecError(
                f"--mle-star-repo {repo} has no eval/holdouts directory"
            )
        candidate = repo / rel
        return candidate if candidate.is_file() else None
    resolved = run_dir.resolve()
    for parent in (resolved, *resolved.parents):
        candidate = parent / rel
        if candidate.is_file():
            return candidate
    return None


def parse_prepare_spec(meta_path: Path) -> tuple[PrepareSpec, dict]:
    """Parse ``eval/holdouts/<task>/meta.json`` into a :class:`PrepareSpec`."""
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportSpecError(f"{meta_path}: failed to read JSON ({exc})") from None
    if not isinstance(meta, dict):
        raise ImportSpecError(f"{meta_path}: expected JSON object")

    comp = meta.get("competition")
    ds = meta.get("dataset")
    source_kind: Literal["competition", "dataset"]
    if comp:
        source_kind = "competition"
        source_id = str(comp)
    elif ds:
        source_kind = "dataset"
        source_id = str(ds)
    else:
        raise ImportSpecError(
            f"{meta_path}: expected non-empty 'competition' or 'dataset'"
        )

    split_cfg = meta.get("split") if isinstance(meta.get("split"), dict) else {}
    raw_strategy = split_cfg.get("strategy") or (
        "stratified" if meta.get("stratify") else "rows"
    )
    if raw_strategy not in ("rows", "stratified", "groups"):
        raise ImportSpecError(
            f"{meta_path}: unsupported split strategy {raw_strategy!r}"
        )
    strategy: Literal["rows", "stratified", "groups"] = raw_strategy

    group_col_raw = split_cfg.get("group_column")
    group_column = str(group_col_raw) if group_col_raw else None
    if strategy == "groups" and not group_column:
        raise ImportSpecError(
            f"{meta_path}: strategy 'groups' requires split.group_column"
        )

    source_csv = meta.get("source_csv")
    train_file = Path(str(source_csv)).name if source_csv else "train.csv"

    raw_targets = meta.get("target_columns")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ImportSpecError(f"{meta_path}: target_columns must be a non-empty list")
    targets = tuple(str(t).strip() for t in raw_targets if str(t).strip())
    if not targets:
        raise ImportSpecError(f"{meta_path}: target_columns is empty")

    test_size = float(meta.get("test_size", 0.2))
    seed = int(meta.get("seed", 42))
    preprocess_raw = meta.get("preprocess")
    preprocess = str(preprocess_raw) if preprocess_raw else None
    max_rows = int(meta["max_rows"]) if meta.get("max_rows") is not None else None
    n_train = int(meta["n_train"]) if meta.get("n_train") is not None else None
    n_test = int(meta["n_test"]) if meta.get("n_test") is not None else None
    n_source = int(meta["n_source"]) if meta.get("n_source") is not None else None

    spec = PrepareSpec(
        source_kind=source_kind,
        source_id=source_id,
        train_file=train_file,
        targets=targets,
        test_size=test_size,
        seed=seed,
        strategy=strategy,
        group_column=group_column,
        preprocess=preprocess,
        max_rows=max_rows,
        n_train=n_train,
        n_test=n_test,
        n_source=n_source,
    )
    return spec, meta


def parse_source_run(run_dir: Path) -> tuple[SourceRunSpec, object]:
    """Read and validate an MLE-STAR source run directory."""
    resolved = run_dir.resolve()
    if not resolved.is_dir():
        raise ImportSpecError(f"source run directory does not exist: {resolved}")
    state_path = resolved / "final_state.json"
    if not state_path.is_file():
        raise ImportSpecError(f"missing final_state.json in {resolved}")

    try:
        state = json.loads(state_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportSpecError(f"{state_path}: failed to parse JSON ({exc})") from None
    if not isinstance(state, dict):
        raise ImportSpecError(f"{state_path}: expected JSON object")

    traj_mod = registry._traj
    detected = traj_mod.detect_type(state)
    if detected != "mle-star":
        raise ImportSpecError(
            f"{state_path}: expected an MLE-STAR trajectory (detected {detected!r})"
        )
    try:
        traj = traj_mod.parse(state, resolved, kind="mle-star")
    except ValueError as exc:
        raise ImportSpecError(f"{state_path}: trajectory parse failed ({exc})") from None
    if not traj.steps:
        raise ImportSpecError(f"{state_path}: trajectory contains no executed steps")

    task_name = str(state.get("task_name") or resolved.name).strip()
    if not task_name:
        raise ImportSpecError(f"{state_path}: cannot determine task_name")

    ws_raw = state.get("workspace_dir")
    if resolved.parent.name.startswith("ws_"):
        workspace_name = resolved.parent.name
    elif ws_raw:
        workspace_name = Path(str(ws_raw)).name
    else:
        workspace_name = resolved.parent.name
    agent_model_raw = state.get("agent_model")
    agent_model = str(agent_model_raw) if agent_model_raw is not None else None
    use_skrub = bool(state.get("use_skrub", False))
    lower_is_better = bool(state.get("lower", False))
    task_type_raw = state.get("task_type")
    task_type = str(task_type_raw) if task_type_raw else None
    task_description = str(state.get("task_description") or "")

    sol_dirs = tuple(
        (child.name, child)
        for child in sorted(
            (p for p in resolved.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
    )
    ens_candidate = resolved / "ensemble"
    ensemble_dir = ens_candidate if ens_candidate.is_dir() else None

    spec = SourceRunSpec(
        run_dir=resolved,
        workspace_name=workspace_name,
        task_name=task_name,
        agent_model=agent_model,
        use_skrub=use_skrub,
        lower_is_better=lower_is_better,
        task_type=task_type,
        task_description=task_description,
        solution_dirs=sol_dirs,
        ensemble_dir=ensemble_dir,
    )
    return spec, traj


def _collect_copies(source: SourceRunSpec) -> tuple[FileCopy, ...]:
    copies: list[FileCopy] = []
    seen_dst: set[Path] = set()

    def add(src: Path, dst_rel: Path) -> None:
        if dst_rel in seen_dst:
            raise ImportSpecError(f"duplicate destination path in import plan: {dst_rel}")
        seen_dst.add(dst_rel)
        copies.append(FileCopy(src=src, dst_rel=dst_rel))

    for sol, sol_dir in source.solution_dirs:
        suffix = "" if sol == "1" else f"_sol{sol}"
        for py in sorted(p for p in sol_dir.glob("*.py") if p.is_file()):
            add(py, Path("pipelines") / sol / f"{py.stem}{suffix}.py")
        mc_dir = sol_dir / "model_candidates"
        if mc_dir.is_dir():
            for txt in sorted(p for p in mc_dir.glob("*.txt") if p.is_file()):
                add(txt, Path("pipelines") / sol / "model_candidates" / txt.name)

    if source.ensemble_dir is not None:
        for py in sorted(p for p in source.ensemble_dir.glob("*.py") if p.is_file()):
            add(py, Path("pipelines") / "ensemble" / py.name)

    add(source.run_dir / "final_state.json", Path("final_state.json"))
    return tuple(copies)


_ID_COLUMNS = frozenset({
    "id",
    "Id",
    "ID",
    "PassengerId",
    "key",
    "index",
    "Index",
    "Unnamed: 0",
})


def _to_float_array(series: Any, label: str) -> Any:
    import numpy as np
    import pandas as pd

    if series.isna().any():
        raise ImportSpecError(f"{label}: contains NaN values")
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ImportSpecError(f"{label}: invalid numeric values ({exc})") from None
    arr = numeric.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ImportSpecError(f"{label}: contains non-finite values")
    return arr


def _extract_single_series(y_true: Any, sub: Any) -> tuple[Any, Any]:
    if y_true.shape[1] != 1:
        raise ImportSpecError(
            f"expected 1 target column in answer.csv, got {y_true.shape[1]} ({list(y_true.columns)})"
        )
    target_col = y_true.columns[0]
    if target_col in sub.columns:
        pred = sub[target_col]
    elif sub.shape[1] == 1:
        pred = sub.iloc[:, 0]
    else:
        raise ImportSpecError(
            f"submission missing target column {target_col!r} (columns: {list(sub.columns)})"
        )
    return y_true.iloc[:, 0], pred


def _extract_aligned_numeric(y_true: Any, sub: Any) -> tuple[Any, Any]:
    import numpy as np

    target_cols = list(y_true.columns)
    if len(target_cols) == 1:
        yt_s, yp_s = _extract_single_series(y_true, sub)
        return (
            _to_float_array(yt_s, f"answer[{target_cols[0]}]"),
            _to_float_array(yp_s, "submission"),
        )
    missing = [c for c in target_cols if c not in sub.columns]
    if missing:
        raise ImportSpecError(f"submission missing target column(s): {', '.join(missing)}")
    yt = np.column_stack([_to_float_array(y_true[c], f"answer[{c}]") for c in target_cols])
    yp = np.column_stack([_to_float_array(sub[c], f"submission[{c}]") for c in target_cols])
    return yt, yp


def _normalize_hard_labels(raw: Any, classes: list[str]) -> tuple[list[str], bool]:
    import numpy as np
    import pandas as pd

    if raw.isna().any():
        raise ImportSpecError("submission: contains NaN values")
    if pd.api.types.is_float_dtype(raw):
        arr = raw.to_numpy(dtype=float)
        if not np.all(np.isfinite(arr)):
            raise ImportSpecError("submission: contains non-finite values")
        if not np.all(arr == np.floor(arr)):
            raise ImportSpecError(
                "single-column multiclass_log_loss submission has non-integer values"
            )
        preds = [str(int(v)) for v in arr]
    else:
        preds = [str(v).strip() for v in raw.tolist()]

    class_set = set(classes)
    if all(p in class_set for p in preds):
        return preds, False

    ci_map = {c.lower(): c for c in classes}
    if all(p.lower() in ci_map for p in preds):
        return [ci_map[p.lower()] for p in preds], False

    if all(re.fullmatch(r"-?\d+", p) for p in preds):
        int_preds = [int(p) for p in preds]
        one_based = [f"Class_{i}" for i in int_preds]
        if all(c in class_set for c in one_based):
            return one_based, False
        zero_based_class = [f"Class_{i + 1}" for i in int_preds]
        if all(c in class_set for c in zero_based_class):
            return zero_based_class, True
        if all(0 <= i < len(classes) for i in int_preds):
            return [classes[i] for i in int_preds], True

    unknown = sorted(set(preds) - class_set)
    preview = ", ".join(unknown[:5])
    raise ImportSpecError(f"submission has unknown class label(s): {preview}")


def _score_accuracy(y_true: Any, sub: Any) -> tuple[float, str | None]:
    import numpy as np
    import pandas as pd
    from sklearn import metrics

    yt_s, yp_s = _extract_single_series(y_true, sub)
    if yt_s.isna().any():
        raise ImportSpecError("answer: contains NaN values")
    if yp_s.isna().any():
        raise ImportSpecError("submission: contains NaN values")
    yt_is_bool = pd.api.types.is_bool_dtype(yt_s)
    yp_is_numeric = pd.api.types.is_numeric_dtype(yp_s) and not pd.api.types.is_bool_dtype(yp_s)
    if (pd.api.types.is_numeric_dtype(yt_s) and not yt_is_bool) or (yt_is_bool and yp_is_numeric):
        yt = _to_float_array(yt_s, "answer")
        yp = _to_float_array(yp_s, "submission")
        if (
            np.all(np.isin(yt, [0.0, 1.0]))
            and not np.all(yp == np.floor(yp))
            and np.all((yp >= 0.0) & (yp <= 1.0))
        ):
            yt = yt.astype(np.int64)
            yp = (yp >= 0.5).astype(np.int64)
        elif np.all(yt == np.floor(yt)) and np.all(yp == np.floor(yp)):
            yt = yt.astype(np.int64)
            yp = yp.astype(np.int64)
        try:
            return float(metrics.accuracy_score(yt, yp)), None
        except ValueError as exc:
            raise ImportSpecError(f"accuracy scoring failed: {exc}") from None
    return float(metrics.accuracy_score(yt_s.astype(str), yp_s.astype(str))), None


def _score_roc_auc(y_true: Any, sub: Any) -> tuple[float, str | None]:
    import pandas as pd
    from sklearn import metrics

    yt_s, yp_s = _extract_single_series(y_true, sub)
    if yt_s.isna().any():
        raise ImportSpecError("answer: contains NaN values")
    yp = _to_float_array(yp_s, "submission")
    if pd.api.types.is_bool_dtype(yt_s):
        yt = yt_s.astype(int).to_numpy()
    elif pd.api.types.is_numeric_dtype(yt_s):
        yt = _to_float_array(yt_s, "answer")
    else:
        yt = yt_s.astype(str).to_numpy()
    try:
        return float(metrics.roc_auc_score(yt, yp)), None
    except ValueError as exc:
        raise ImportSpecError(f"area_under_the_roc_curve scoring failed: {exc}") from None


def _score_binary_log_loss(y_true: Any, sub: Any) -> tuple[float, str | None]:
    import numpy as np
    import pandas as pd
    from sklearn import metrics

    yt_s, yp_s = _extract_single_series(y_true, sub)
    if yt_s.isna().any():
        raise ImportSpecError("answer: contains NaN values")
    if pd.api.types.is_bool_dtype(yt_s):
        yt = yt_s.astype(int).to_numpy()
    else:
        yt_f = _to_float_array(yt_s, "answer")
        if not np.all(np.isin(yt_f, [0.0, 1.0])):
            raise ImportSpecError("log_loss requires binary targets in {0, 1}")
        yt = yt_f.astype(int)
    yp = np.clip(_to_float_array(yp_s, "submission"), 1e-15, 1.0 - 1e-15)
    try:
        return float(metrics.log_loss(yt, yp, labels=[0, 1])), None
    except ValueError as exc:
        raise ImportSpecError(f"log_loss scoring failed: {exc}") from None


def _score_multiclass_log_loss(y_true: Any, sub: Any) -> tuple[float, str | None]:
    import numpy as np
    from sklearn import metrics

    if y_true.shape[1] != 1:
        raise ImportSpecError(
            f"expected 1 target column in answer.csv, got {y_true.shape[1]} ({list(y_true.columns)})"
        )
    yt_s = y_true.iloc[:, 0]
    if yt_s.isna().any():
        raise ImportSpecError("answer: contains NaN values")
    yt = yt_s.astype(str)
    classes = sorted(set(yt.tolist()))
    if len(classes) < 2:
        raise ImportSpecError("multiclass_log_loss requires at least 2 classes")

    n_rows = len(yt)
    n_classes = len(classes)
    note: str | None = None

    if sub.shape[1] == 1:
        labels, zero_based = _normalize_hard_labels(sub.iloc[:, 0], classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        proba = np.zeros((n_rows, n_classes), dtype=float)
        idx = [class_to_idx[c] for c in labels]
        proba[np.arange(n_rows), idx] = 1.0
        note = "hard labels converted to one-hot (not comparable to probability submissions)"
        if zero_based:
            note += "; treated integer labels as 0-based"
    else:
        col_for_class = {c: c for c in classes if c in sub.columns}
        if not col_for_class:
            prefixed = {c: f"Class_{c}" for c in classes if f"Class_{c}" in sub.columns}
            shifted = {
                c: f"Class_{int(c) + 1}"
                for c in classes
                if c.isdigit() and f"Class_{int(c) + 1}" in sub.columns
            }
            col_for_class = shifted if len(shifted) > len(prefixed) else prefixed
        if not col_for_class:
            raise ImportSpecError(
                f"submission columns {list(sub.columns)[:10]} do not match any target classes"
            )

        proba = np.zeros((n_rows, n_classes), dtype=float)
        missing: list[str] = []
        for j, cls in enumerate(classes):
            sub_col = col_for_class.get(cls)
            if sub_col is None:
                missing.append(cls)
            else:
                proba[:, j] = _to_float_array(sub[sub_col], f"submission[{sub_col}]")
        if missing:
            preview = ", ".join(missing[:5])
            suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            note = f"filled {len(missing)} missing class column(s) with 0.0: {preview}{suffix}"

    row_sums = proba.sum(axis=1, keepdims=True)
    pos = row_sums[:, 0] > 0
    proba[pos] = proba[pos] / row_sums[pos]
    proba = np.clip(proba, 1e-15, 1.0 - 1e-15)
    proba = proba / proba.sum(axis=1, keepdims=True)
    try:
        score = float(metrics.log_loss(yt, proba, labels=classes))
    except ValueError as exc:
        raise ImportSpecError(f"multiclass_log_loss scoring failed: {exc}") from None
    return score, note


def _score_r2(y_true: Any, sub: Any) -> tuple[float, str | None]:
    from sklearn import metrics

    yt, yp = _extract_aligned_numeric(y_true, sub)
    return float(metrics.r2_score(yt, yp)), None


def _score_mae(y_true: Any, sub: Any) -> tuple[float, str | None]:
    from sklearn import metrics

    yt, yp = _extract_aligned_numeric(y_true, sub)
    return float(metrics.mean_absolute_error(yt, yp)), None


def _score_rmse(y_true: Any, sub: Any) -> tuple[float, str | None]:
    from sklearn import metrics

    yt, yp = _extract_aligned_numeric(y_true, sub)
    return float(metrics.root_mean_squared_error(yt, yp)), None


def _score_rmsle(y_true: Any, sub: Any) -> tuple[float, str | None]:
    import numpy as np
    from sklearn import metrics

    yt, yp = _extract_aligned_numeric(y_true, sub)
    if np.any(yt < 0):
        raise ImportSpecError("root_mean_squared_logarithmic_error: negative target values")
    if np.any(yp < 0):
        raise ImportSpecError("root_mean_squared_logarithmic_error: negative predictions")
    return float(metrics.root_mean_squared_log_error(yt, yp)), None


_METRIC_SCORERS: dict[str, Callable[[Any, Any], tuple[float, str | None]]] = {
    "accuracy": _score_accuracy,
    "area_under_the_roc_curve": _score_roc_auc,
    "log_loss": _score_binary_log_loss,
    "multiclass_log_loss": _score_multiclass_log_loss,
    "r2": _score_r2,
    "mean_absolute_error": _score_mae,
    "root_mean_squared_error": _score_rmse,
    "root_mean_squared_logarithmic_error": _score_rmsle,
}


def score_holdout_submission(
    metric: str,
    answer_csv: Path,
    submission_csv: Path,
) -> tuple[float, int, str | None]:
    """Score a holdout submission CSV against ``answer.csv`` for ``metric``."""
    scorer = _METRIC_SCORERS.get(metric)
    if scorer is None:
        raise ImportSpecError(f"unsupported holdout metric: {metric!r}")

    import pandas as pd

    try:
        y_true = pd.read_csv(answer_csv)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise ImportSpecError(f"{answer_csv}: failed to read CSV ({exc})") from None
    try:
        sub = pd.read_csv(submission_csv)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
        raise ImportSpecError(f"{submission_csv}: failed to read CSV ({exc})") from None

    if len(y_true) == 0 or y_true.shape[1] == 0:
        raise ImportSpecError(f"{answer_csv}: empty holdout answers")
    if len(y_true) != len(sub):
        raise ImportSpecError(
            f"row count mismatch: {answer_csv.name} has {len(y_true)} rows, "
            f"{submission_csv.name} has {len(sub)} rows"
        )

    drop_cols = [c for c in sub.columns if c in _ID_COLUMNS and c not in y_true.columns]
    if drop_cols:
        sub = sub.drop(columns=drop_cols)
    if sub.shape[1] == 0:
        raise ImportSpecError(
            f"{submission_csv}: no prediction columns remaining after dropping ID columns"
        )

    score, caveat = scorer(y_true, sub)
    if not math.isfinite(score):
        raise ImportSpecError(f"{metric}: non-finite score {score!r}")
    return float(score), len(y_true), caveat


def build_import_plan(
    run_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    dataset: str | Path | None = None,
    run_name: str | None = None,
    label: str | None = None,
    dataset_label: str | None = None,
    mle_star_repo: Path | None = None,
    score_holdout: bool = True,
) -> ImportPlan:
    """Inspect source run + holdout metadata and return an immutable :class:`ImportPlan`."""
    repo_root = repo_root.resolve()
    source, traj = parse_source_run(run_dir)

    meta_path = find_meta_json(source.run_dir, source.task_name, mle_star_repo)
    prepare_spec: PrepareSpec | None = None
    meta: dict | None = None
    if meta_path is not None:
        prepare_spec, meta = parse_prepare_spec(meta_path)

    if dataset is None:
        dataset_dir = (repo_root / source.task_name).resolve()
    else:
        ds_path = Path(dataset)
        if ds_path.is_absolute() or len(ds_path.parts) > 1:
            dataset_dir = ds_path.resolve()
        else:
            dataset_dir = (repo_root / ds_path).resolve()

    resolved_run_name = run_name or derive_run_name(source.workspace_name)
    if not resolved_run_name or "/" in resolved_run_name or resolved_run_name in (".", ".."):
        raise ImportSpecError(f"invalid run name: {resolved_run_name!r}")
    target_run_dir = dataset_dir / resolved_run_name

    resolved_run_label = label or derive_run_label(resolved_run_name)
    model_str = source.agent_model or "unknown"
    run_note = (
        f"Imported from {source.workspace_name}/{source.task_name}. "
        f"Model {model_str}, use_skrub={str(source.use_skrub).lower()}"
    )

    resolved_ds_label = dataset_label or derive_dataset_label(dataset_dir.name)
    task_blurb = extract_task_blurb(
        source.task_description,
        fallback=source.task_type or dataset_dir.name,
    )
    metric_name = extract_metric_name(meta, source.task_description)

    dataset_spec = DatasetSpec(
        name=dataset_dir.name,
        label=resolved_ds_label,
        task=task_blurb,
        metric_name=metric_name,
        lower_is_better=source.lower_is_better,
        prepare=prepare_spec,
    )

    copies = _collect_copies(source)
    expected_modules = tuple(s.module for s in traj.steps if s.module)
    copied_stems = {
        c.dst_rel.stem
        for c in copies
        if len(c.dst_rel.parts) >= 2
        and c.dst_rel.parts[0] == "pipelines"
        and c.dst_rel.suffix == ".py"
    }
    missing = [m for m in expected_modules if m not in copied_stems]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
        raise ImportSpecError(
            f"trajectory references {len(missing)} pipeline(s) missing on disk: {preview}{suffix}"
        )

    holdout_score: HoldoutScore | None = None
    if score_holdout and meta_path is not None:
        answer_csv = meta_path.parent / "answer.csv"
        submission_csv = source.run_dir / "ensemble" / "final" / "submission.csv"
        if answer_csv.is_file() and submission_csv.is_file():
            score, n_rows, caveat = score_holdout_submission(
                metric_name, answer_csv, submission_csv
            )
            holdout_score = HoldoutScore(
                score=score,
                metric=metric_name,
                n_rows=n_rows,
                pipeline="final_solution" if "final_solution" in expected_modules else None,
                scored_at=date.today().isoformat(),
                note=(
                    f"Scored ensemble/final/submission.csv against "
                    f"eval/holdouts/{source.task_name}/answer.csv ({n_rows:,} rows)."
                ),
                final_note=caveat,
            )

    dataset_exists = (dataset_dir / "dataset.toml").is_file()
    return ImportPlan(
        source=source,
        dataset=dataset_spec,
        dataset_dir=dataset_dir,
        run_name=resolved_run_name,
        run_dir=target_run_dir,
        run_label=resolved_run_label,
        run_note=run_note,
        copies=copies,
        expected_modules=expected_modules,
        dataset_exists=dataset_exists,
        holdout_score=holdout_score,
    )


def _normalize_prepare_table(raw: dict) -> dict:
    comp = raw.get("competition")
    ds = raw.get("dataset")
    if comp:
        source_kind, source_id = "competition", str(comp)
    elif ds:
        source_kind, source_id = "dataset", str(ds)
    else:
        source_kind, source_id = None, None

    target_raw = raw.get("target")
    if isinstance(target_raw, str):
        targets = tuple(c.strip() for c in target_raw.split(",") if c.strip())
    elif isinstance(target_raw, list):
        targets = tuple(str(c) for c in target_raw)
    else:
        targets = ()

    return {
        "source_kind": source_kind,
        "source_id": source_id,
        "train_file": str(raw.get("train_file", "train.csv")),
        "targets": targets,
        "test_size": float(raw.get("test_size", 0.2)),
        "seed": int(raw.get("seed", 42)),
        "strategy": str(raw.get("strategy", "rows")),
        "group_column": str(raw["group_column"]) if raw.get("group_column") else None,
        "preprocess": str(raw["preprocess"]) if raw.get("preprocess") else None,
        "max_rows": int(raw["max_rows"]) if raw.get("max_rows") is not None else None,
    }


def _normalize_prepare_spec(spec: PrepareSpec) -> dict:
    return {
        "source_kind": spec.source_kind,
        "source_id": spec.source_id,
        "train_file": spec.train_file,
        "targets": spec.targets,
        "test_size": float(spec.test_size),
        "seed": int(spec.seed),
        "strategy": spec.strategy,
        "group_column": spec.group_column,
        "preprocess": spec.preprocess,
        "max_rows": spec.max_rows,
    }


def _diff_prepare(existing: dict, incoming: dict) -> list[str]:
    diffs: list[str] = []
    for key in (
        "source_kind",
        "source_id",
        "train_file",
        "targets",
        "test_size",
        "seed",
        "strategy",
        "group_column",
        "preprocess",
        "max_rows",
    ):
        a, b = existing[key], incoming[key]
        if key == "test_size":
            same = math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)
        else:
            same = a == b
        if not same:
            diffs.append(f"{key}: existing={a!r} vs incoming={b!r}")
    return diffs


def check_dataset_compatibility(
    plan: ImportPlan,
    *,
    force_dataset: bool,
    no_dataset_scaffold: bool,
) -> list[str]:
    """Validate dataset scaffolding/compatibility before writing anything."""
    warnings: list[str] = []
    dataset_toml = plan.dataset_dir / "dataset.toml"
    exists = dataset_toml.is_file()

    if force_dataset:
        if plan.dataset.prepare is None:
            raise ImportSpecError(
                "--force-dataset requires holdout meta.json to scaffold dataset files "
                "(pass --mle-star-repo pointing at mle-star-stratum)"
            )
        return warnings

    if not exists:
        if plan.dataset.prepare is None:
            if no_dataset_scaffold:
                raise ImportSpecError(
                    f"--no-dataset-scaffold requires a pre-existing {dataset_toml}"
                )
            raise ImportSpecError(
                f"no dataset.toml in {plan.dataset_dir} and eval/holdouts/"
                f"{plan.source.task_name}/meta.json was not found; pass --mle-star-repo "
                "pointing at mle-star-stratum so dataset scaffolding can be generated"
            )
        return warnings

    if no_dataset_scaffold:
        return warnings

    try:
        existing_cfg = tomllib.loads(dataset_toml.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ImportSpecError(f"{dataset_toml}: invalid TOML ({exc})") from None

    existing_prep = existing_cfg.get("prepare")
    if plan.dataset.prepare is None:
        raise ImportSpecError(
            f"{dataset_toml} exists, but eval/holdouts/{plan.source.task_name}/meta.json "
            "was not found to verify [prepare] compatibility; pass --mle-star-repo or "
            "--no-dataset-scaffold"
        )

    if not isinstance(existing_prep, dict):
        raise ImportSpecError(
            f"existing {dataset_toml} has no [prepare] recipe (likely a full-competition "
            "dataset), refusing to import a holdout-split MLE-STAR run into it; import into "
            "a separate --dataset folder or pass --force-dataset to replace dataset scaffolding"
        )

    diffs = _diff_prepare(
        _normalize_prepare_table(existing_prep),
        _normalize_prepare_spec(plan.dataset.prepare),
    )
    if diffs:
        detail = "; ".join(diffs)
        raise ImportSpecError(
            f"existing {dataset_toml} has a conflicting [prepare] recipe ({detail}); "
            "import into a separate --dataset folder or pass --force-dataset"
        )
    return warnings


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_bool(value: bool) -> str:
    return "true" if value else "false"


def render_dataset_toml(spec: DatasetSpec) -> str:
    """Render ``dataset.toml`` using only keys accepted by ``registry`` and ``task_split``."""
    lines = [
        f"label = {_toml_str(spec.label)}",
        f"task = {_toml_str(spec.task)}",
    ]
    if spec.prepare is not None:
        p = spec.prepare
        if p.source_kind == "competition":
            note = f"Kaggle {p.source_id} {p.train_file}, split so the test set can be scored (see DATA.md)."
        else:
            note = f"Kaggle dataset {p.source_id} {p.train_file}, split so the test set can be scored (see DATA.md)."
        lines.append(f"note = {_toml_str(note)}")

    lines.extend([
        "",
        "[metric]",
        f"name = {_toml_str(spec.metric_name)}",
        f"lower_is_better = {_toml_bool(spec.lower_is_better)}",
    ])

    if spec.prepare is not None:
        p = spec.prepare
        lines.extend([
            "",
            "[prepare]",
            f"{p.source_kind} = {_toml_str(p.source_id)}",
            f"train_file = {_toml_str(p.train_file)}",
        ])
        if len(p.targets) == 1:
            lines.append(f"target = {_toml_str(p.targets[0])}")
        else:
            joined = ", ".join(_toml_str(t) for t in p.targets)
            lines.append(f"target = [{joined}]")
        lines.append(f"test_size = {p.test_size!r}")
        lines.append(f"seed = {p.seed}")
        lines.append(f"strategy = {_toml_str(p.strategy)}")
        if p.group_column is not None:
            lines.append(f"group_column = {_toml_str(p.group_column)}")
        if p.preprocess is not None:
            lines.append(f"preprocess = {_toml_str(p.preprocess)}")
        if p.max_rows is not None:
            lines.append(f"max_rows = {p.max_rows}")

    return "\n".join(lines) + "\n"


def render_get_data_sh(spec: DatasetSpec) -> str:
    """Render an executable ``get_data.sh`` matching ``titanic/get_data.sh``."""
    if spec.prepare is None:
        raise ImportSpecError("cannot render get_data.sh without a PrepareSpec")
    p = spec.prepare
    target_desc = ", ".join(p.targets)

    split_parts = [f"strategy={p.strategy}", f"target={target_desc}", f"test_size={p.test_size}", f"seed={p.seed}"]
    if p.group_column:
        split_parts.append(f"group_column={p.group_column}")
    if p.max_rows is not None:
        split_parts.append(f"max_rows={p.max_rows}")
    if p.preprocess:
        split_parts.append(f"preprocess={p.preprocess}")
    split_summary = ", ".join(split_parts)

    if p.source_kind == "competition":
        source_header = f"Kaggle competition {p.source_id}"
        download_block = (
            '# The competition rules must be accepted in the browser once. Until they are,\n'
            '# this returns 403 rather than the data -- it is not a credentials problem.\n'
            'kaggle competitions download -c "$SLUG" -p "$RAW"\n'
            'unzip -o -q "$RAW/$SLUG.zip" -d "$RAW"\n'
            'rm "$RAW/$SLUG.zip"'
        )
    else:
        source_header = f"Kaggle dataset {p.source_id}"
        download_block = 'kaggle datasets download -d "$SLUG" --unzip -p "$RAW"'

    slug_lit = shlex.quote(p.source_id)
    return (
        f"#!/usr/bin/env bash\n"
        f"# {spec.label} ({source_header}). Downloads the source data and splits\n"
        f"# {p.train_file} the way the MLE-STAR run saw it. The split is [prepare] in\n"
        f"# dataset.toml ({split_summary}).\n"
        f"#\n"
        f"# Writes:\n"
        f"#   raw/                  the Kaggle download (not what pipelines read)\n"
        f"#   input/train.csv       labeled slice\n"
        f"#   input/test.csv        holdout with {target_desc} removed\n"
        f"#   scoring/answer.csv    held-out {target_desc}, one row per test row\n"
        f"#\n"
        f"# Pipelines read ./input/. Both input/ and scoring/answer.csv are gitignored.\n"
        f"#\n"
        f"#     python -m skrubify <run>/pipelines/x.py --run-in {spec.name}\n"
        f"set -euo pipefail\n"
        f"\n"
        f"SLUG={slug_lit}\n"
        f'DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"\n'
        f'ROOT="$(cd "$DIR/.." && pwd)"\n'
        f'RAW="$DIR/raw"\n'
        f'IN="$DIR/input"\n'
        f'EXPECTED=("$IN/train.csv" "$IN/test.csv" "$DIR/scoring/answer.csv")\n'
        f"\n"
        f"have_all() {{\n"
        f"    local f\n"
        f'    for f in "${{EXPECTED[@]}}"; do\n'
        f'        [ -e "$f" ] || return 1\n'
        f"    done\n"
        f"}}\n"
        f"\n"
        f'if [ "${{1:-}}" != "--force" ] && have_all; then\n'
        f'    echo "input/ and scoring/answer.csv already present -- nothing to do (--force rebuilds)."\n'
        f"    exit 0\n"
        f"fi\n"
        f"\n"
        f"command -v kaggle >/dev/null || {{\n"
        f'    echo "kaggle CLI not on PATH. It is a declared project dependency, so" >&2\n'
        f'    echo "\'uv sync\' then \'.venv/bin/kaggle\' (or activate the venv) gets it." >&2\n'
        f"    exit 1\n"
        f"}}\n"
        f'if [ ! -f "${{KAGGLE_CONFIG_DIR:-$HOME/.kaggle}}/kaggle.json" ] \\\n'
        f'    && [ ! -f "${{KAGGLE_CONFIG_DIR:-$HOME/.kaggle}}/access_token" ] \\\n'
        f'    && [ -z "${{KAGGLE_API_TOKEN:-}}" ]; then\n'
        f'    echo "No Kaggle credentials. Create an API token at https://www.kaggle.com/settings" >&2\n'
        f'    echo "and save it as ~/.kaggle/kaggle.json (chmod 600), or set KAGGLE_API_TOKEN." >&2\n'
        f"    exit 1\n"
        f"fi\n"
        f"\n"
        f'rm -rf "$RAW"\n'
        f'mkdir -p "$RAW"\n'
        f"{download_block}\n"
        f"\n"
        f'if [ -x "$ROOT/.venv/bin/python" ]; then\n'
        f'    PY="$ROOT/.venv/bin/python"\n'
        f"else\n"
        f"    PY=python3\n"
        f"fi\n"
        f'PYTHONPATH="$ROOT/tools${{PYTHONPATH:+:$PYTHONPATH}}" "$PY" -m task_split "$DIR"\n'
        f"\n"
        f"missing=()\n"
        f'for f in "${{EXPECTED[@]}}"; do\n'
        f'    [ -e "$f" ] || missing+=("$f")\n'
        f"done\n"
        f"if [ ${{#missing[@]}} -gt 0 ]; then\n"
        f'    echo "! prepare finished but missing: ${{missing[*]}}" >&2\n'
        f"    exit 1\n"
        f"fi\n"
        f"\n"
        f'echo "Done. $(du -sh "$IN" | cut -f1) in $IN:"\n'
        f'ls "$IN"\n'
    )


def render_data_md(spec: DatasetSpec) -> str:
    """Render ``DATA.md`` matching ``titanic/DATA.md``."""
    if spec.prepare is None:
        raise ImportSpecError("cannot render DATA.md without a PrepareSpec")
    p = spec.prepare
    if p.source_kind == "competition":
        url = f"https://www.kaggle.com/competitions/{p.source_id}"
        kind_desc = "competition"
    else:
        url = f"https://www.kaggle.com/datasets/{p.source_id}"
        kind_desc = "dataset"

    targets_md = ", ".join(f"`{t}`" for t in p.targets)
    src_rows = f" ({p.n_source:,} rows)" if p.n_source is not None else ""

    if p.strategy == "stratified":
        split_desc = f"a stratified holdout on {targets_md}"
    elif p.strategy == "groups":
        split_desc = f"a grouped holdout by `{p.group_column}`"
    else:
        split_desc = "a random row holdout"

    extras: list[str] = []
    if p.max_rows is not None:
        extras.append(f"reservoir-sampled to `{p.max_rows:,}` rows before splitting")
    if p.preprocess is not None:
        extras.append(f"preprocessed with `{p.preprocess}`")
    extra_clause = f" ({'; '.join(extras)})" if extras else ""

    train_rows = f"{p.n_train:,}" if p.n_train is not None else "—"
    test_rows = f"{p.n_test:,}" if p.n_test is not None else "—"
    col_word = "column" if len(p.targets) == 1 else "columns"

    return (
        f"# {spec.name} — where the data comes from\n"
        f"\n"
        f"[Kaggle {spec.label}]({url}). `./get_data.sh` downloads the {kind_desc} and\n"
        f"splits `{p.train_file}`{src_rows} into a new train and test set so the holdout\n"
        f"can be scored locally.\n"
        f"\n"
        f"The recipe is `[prepare]` in `dataset.toml`: {split_desc}, `test_size` "
        f"{p.test_size}, seed {p.seed}{extra_clause}.\n"
        f"\n"
        f"Pipelines read `./input/`. `input/` is gitignored. The Kaggle download itself\n"
        f"stays in `raw/`, which is also gitignored.\n"
        f"\n"
        f"| file | rows | {targets_md} |\n"
        f"| --- | --- | --- |\n"
        f"| `input/train.csv` | {train_rows} | kept |\n"
        f"| `input/test.csv` | {test_rows} | removed |\n"
        f"\n"
        f"`scoring/answer.csv` holds the removed {targets_md} {col_word}, one row per\n"
        f"test row, in the same order. It is gitignored, so the agent never sees it.\n"
    )


def render_run_toml(plan: ImportPlan) -> str:
    """Render ``run.toml`` for an imported MLE-STAR run."""
    return (
        'agent = "mle-star"\n'
        f"label = {_toml_str(plan.run_label)}\n"
        f"note = {_toml_str(plan.run_note)}\n"
    )


def render_test_scores_toml(hs: HoldoutScore) -> str:
    """Render ``test_scores.toml`` using only keys accepted by ``registry``."""
    if not math.isfinite(hs.score):
        raise ImportSpecError(f"cannot render non-finite holdout score: {hs.score!r}")
    lines = [
        f"metric = {_toml_str(hs.metric)}",
        f"scored_at = {hs.scored_at}",
    ]
    if hs.note is not None:
        lines.append(f"note = {_toml_str(hs.note)}")
    lines.extend([
        "",
        "[final]",
        f"score = {hs.score!r}",
    ])
    if hs.pipeline is not None:
        lines.append(f"pipeline = {_toml_str(hs.pipeline)}")
    if hs.final_note is not None:
        lines.append(f"note = {_toml_str(hs.final_note)}")
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, content: str, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(content, encoding="utf-8")
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _planned_dataset_files(
    plan: ImportPlan,
    *,
    force_dataset: bool,
    no_dataset_scaffold: bool,
) -> list[str]:
    if no_dataset_scaffold and not force_dataset:
        return []
    if plan.dataset.prepare is None:
        return []
    dataset_toml = plan.dataset_dir / "dataset.toml"
    if not dataset_toml.is_file() or force_dataset:
        return ["dataset.toml", "get_data.sh", "DATA.md"]
    missing: list[str] = []
    if not (plan.dataset_dir / "get_data.sh").exists():
        missing.append("get_data.sh")
    if not (plan.dataset_dir / "DATA.md").exists():
        missing.append("DATA.md")
    return missing


def execute_import(
    plan: ImportPlan,
    *,
    force: bool = False,
    force_dataset: bool = False,
    no_dataset_scaffold: bool = False,
    dry_run: bool = False,
) -> ImportReport:
    """Execute (or dry-run) an :class:`ImportPlan` with atomic staging and registry validation."""
    warnings = check_dataset_compatibility(
        plan,
        force_dataset=force_dataset,
        no_dataset_scaffold=no_dataset_scaffold,
    )

    if plan.run_dir.exists() and not force:
        raise ImportSpecError(
            f"{plan.run_dir} already exists; pass --force to replace it"
        )

    to_write_ds = _planned_dataset_files(
        plan,
        force_dataset=force_dataset,
        no_dataset_scaffold=no_dataset_scaffold,
    )
    n_pipelines = sum(
        1
        for c in plan.copies
        if len(c.dst_rel.parts) >= 2
        and c.dst_rel.parts[0] == "pipelines"
        and c.dst_rel.suffix == ".py"
    )

    test_score = plan.holdout_score.score if plan.holdout_score is not None else None
    if dry_run:
        return ImportReport(
            dataset_dir=plan.dataset_dir,
            run_dir=plan.run_dir,
            n_pipelines=n_pipelines,
            n_steps=len(plan.expected_modules),
            created_dataset_files=tuple(to_write_ds),
            warnings=tuple(warnings),
            test_score=test_score,
        )

    rendered_ds: dict[str, tuple[str, int | None]] = {}
    if "dataset.toml" in to_write_ds:
        rendered_ds["dataset.toml"] = (render_dataset_toml(plan.dataset), None)
    if "get_data.sh" in to_write_ds:
        rendered_ds["get_data.sh"] = (render_get_data_sh(plan.dataset), 0o755)
    if "DATA.md" in to_write_ds:
        rendered_ds["DATA.md"] = (render_data_md(plan.dataset), None)
    run_toml_text = render_run_toml(plan)
    test_scores_text = (
        render_test_scores_toml(plan.holdout_score)
        if plan.holdout_score is not None
        else None
    )

    plan.dataset_dir.mkdir(parents=True, exist_ok=True)
    for fname, (content, mode) in rendered_ds.items():
        _atomic_write_text(plan.dataset_dir / fname, content, mode=mode)

    stage = plan.dataset_dir / f".{plan.run_name}.tmp.{os.getpid()}"
    backup: Path | None = None
    if stage.exists():
        shutil.rmtree(stage)

    committed = False
    try:
        stage.mkdir(parents=True)
        for fc in plan.copies:
            dst = stage / fc.dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fc.src, dst)
        (stage / "run.toml").write_text(run_toml_text, encoding="utf-8")
        if test_scores_text is not None:
            (stage / "test_scores.toml").write_text(test_scores_text, encoding="utf-8")

        if plan.run_dir.exists():
            backup = plan.dataset_dir / f".{plan.run_name}.bak.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            plan.run_dir.rename(backup)
        stage.rename(plan.run_dir)
        committed = True

        ds = registry.load_dataset(plan.dataset_dir)
        imported = next((r for r in ds.runs if r.name == plan.run_name), None)
        if imported is None:
            raise ImportSpecError(
                f"post-import validation failed: registry did not discover {plan.run_name}"
            )
        reg_warnings = [*(f"dataset: {w}" for w in ds.warnings), *(f"run: {w}" for w in imported.warnings)]
        if reg_warnings:
            raise ImportSpecError(
                "post-import registry validation reported warnings:\n  "
                + "\n  ".join(reg_warnings)
            )
        if imported.originals is None:
            raise ImportSpecError(
                f"post-import validation failed: {plan.run_name} has no originals source"
            )
        have, total = imported.coverage(imported.originals)
        if have != total or total != len(plan.expected_modules):
            raise ImportSpecError(
                f"post-import validation failed: originals coverage {have}/{total} "
                f"(expected {len(plan.expected_modules)})"
            )
        if plan.holdout_score is not None:
            if imported.test is None or imported.test.final is None:
                raise ImportSpecError(
                    f"post-import validation failed: registry did not load test_scores.toml "
                    f"for {plan.run_name}"
                )
            if not math.isclose(
                imported.test.final,
                plan.holdout_score.score,
                rel_tol=1e-9,
            ):
                raise ImportSpecError(
                    f"post-import validation failed: registry test score {imported.test.final!r} "
                    f"does not match computed {plan.holdout_score.score!r}"
                )

        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return ImportReport(
            dataset_dir=plan.dataset_dir,
            run_dir=plan.run_dir,
            n_pipelines=n_pipelines,
            n_steps=len(imported.steps),
            created_dataset_files=tuple(to_write_ds),
            warnings=tuple(warnings),
            test_score=test_score,
        )
    except Exception:
        if committed:
            if plan.run_dir.exists():
                shutil.rmtree(plan.run_dir, ignore_errors=True)
            if backup is not None and backup.exists():
                backup.rename(plan.run_dir)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "run_dir",
        type=Path,
        help="source MLE-STAR run directory (holding final_state.json and solution folders)",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="target mle-trajectories repository root (default: this repo)",
    )
    ap.add_argument(
        "--dataset",
        help="target dataset folder name (under --repo-root) or path (default: <repo-root>/<task_name>)",
    )
    ap.add_argument(
        "--run-name",
        help="target run folder name (default: derived from workspace name)",
    )
    ap.add_argument(
        "--label",
        help="human-readable run label for run.toml",
    )
    ap.add_argument(
        "--dataset-label",
        help="human-readable dataset label for dataset.toml",
    )
    ap.add_argument(
        "--mle-star-repo",
        type=Path,
        help="path to mle-star-stratum repo (auto-detected from run_dir ancestors if omitted)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="replace an existing target run folder",
    )
    ap.add_argument(
        "--force-dataset",
        action="store_true",
        help="overwrite existing dataset.toml, get_data.sh, and DATA.md",
    )
    ap.add_argument(
        "--no-dataset-scaffold",
        action="store_true",
        help="skip dataset scaffolding and [prepare] checks for a pre-existing dataset",
    )
    ap.add_argument(
        "--no-test-scores",
        action="store_true",
        help="skip holdout scoring and test_scores.toml generation",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="plan and validate without writing any files",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    try:
        plan = build_import_plan(
            args.run_dir,
            repo_root=args.repo_root,
            dataset=args.dataset,
            run_name=args.run_name,
            label=args.label,
            dataset_label=args.dataset_label,
            mle_star_repo=args.mle_star_repo,
            score_holdout=not args.no_test_scores,
        )
        report = execute_import(
            plan,
            force=args.force,
            force_dataset=args.force_dataset,
            no_dataset_scaffold=args.no_dataset_scaffold,
            dry_run=args.dry_run,
        )
    except ImportSpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    prefix = "[dry-run] " if args.dry_run else ""
    ds_note = (
        f", dataset files: {', '.join(report.created_dataset_files)}"
        if report.created_dataset_files
        else ""
    )
    test_note = (
        f", test {report.test_score:.6g}"
        if report.test_score is not None
        else ""
    )
    print(
        f"{prefix}{report.run_dir}: {report.n_pipelines} pipelines, "
        f"{report.n_steps} trajectory steps, {len(plan.copies)} files copied{ds_note}{test_note}"
    )
    for w in report.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
