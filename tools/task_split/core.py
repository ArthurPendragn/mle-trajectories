"""The holdout split MLE-STAR's task prep applies before a run.

``get_data.sh`` downloads the competition into ``<dataset>/raw/``. This writes
what the agent read and the labels it did not:

    <dataset>/input/train.csv       labeled slice
    <dataset>/input/test.csv        holdout with the target removed
    <dataset>/scoring/answer.csv    held-out target, one row per test row

The recipe is ``[prepare]`` in ``dataset.toml``. ``strategy`` is ``rows``,
``stratified`` (one target column), or ``groups`` (``group_column`` stays
entirely on one side). ``preprocess`` names a hook that runs after an optional
``max_rows`` reservoir sample and before the split.
"""
from __future__ import annotations

import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


class SplitError(Exception):
    pass


_PREPARE_KEYS = {
    "competition", "dataset", "train_file", "target", "test_size", "seed",
    "strategy", "group_column", "preprocess", "max_rows",
}
_STRATEGIES = {"rows", "stratified", "groups"}


@dataclass
class Prepared:
    dataset: Path
    n_source: int
    n_train: int
    n_test: int
    strategy: str
    seed: int
    train_csv: Path
    test_csv: Path
    answer_csv: Path


def load_prepare(dataset: Path) -> dict:
    path = dataset / "dataset.toml"
    try:
        cfg = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise SplitError(f"{dataset.name}: no dataset.toml") from None
    except tomllib.TOMLDecodeError as exc:
        raise SplitError(f"{dataset.name}/dataset.toml: {exc}") from None
    raw = cfg.get("prepare")
    if not isinstance(raw, dict):
        raise SplitError(f"{dataset.name}/dataset.toml has no [prepare] recipe")
    unknown = set(raw) - _PREPARE_KEYS
    if unknown:
        raise SplitError(f"[prepare]: unknown key(s) {', '.join(sorted(unknown))}")
    if "target" not in raw:
        raise SplitError("[prepare]: target is required")
    strategy = str(raw.get("strategy", "rows"))
    if strategy not in _STRATEGIES:
        raise SplitError(f"[prepare]: strategy {strategy!r} is not one of {sorted(_STRATEGIES)}")
    if strategy == "groups" and not raw.get("group_column"):
        raise SplitError("[prepare]: strategy \"groups\" needs group_column")
    return raw


def unzip_archives(raw_dir: Path) -> None:
    """Recursively extract nested ``.zip`` archives inside ``raw_dir``.

    Older Kaggle competitions ship nested ``.zip`` files (e.g.
    ``train.csv.zip``) inside the competition zip. Every member's resolved
    destination path is verified to stay inside ``raw_dir`` before extracting
    (rejecting zip-slip paths with :class:`SplitError`), and each extracted
    ``.zip`` is removed.
    """
    if not raw_dir.is_dir():
        return
    root = raw_dir.resolve()
    while True:
        zips = sorted(
            p for p in raw_dir.rglob("*")
            if p.is_file() and p.suffix.lower() == ".zip"
        )
        if not zips:
            return
        for zpath in zips:
            zresolved = zpath.resolve()
            dest_dir = zpath.parent
            try:
                with zipfile.ZipFile(zpath) as zf:
                    for info in zf.infolist():
                        target = (dest_dir / info.filename).resolve()
                        if not target.is_relative_to(root):
                            raise SplitError(
                                f"zip-slip path {info.filename!r} in {zpath.name} escapes {raw_dir}"
                            )
                        if target == zresolved:
                            raise SplitError(
                                f"archive {zpath.name} contains a member overwriting itself: {info.filename!r}"
                            )
                    zf.extractall(dest_dir)
            except zipfile.BadZipFile as exc:
                raise SplitError(f"corrupt zip archive {zpath}: {exc}") from None
            zpath.unlink()


def find_train_csv(raw_dir: Path, train_file: str) -> Path:
    direct = raw_dir / train_file
    if direct.is_file():
        return direct
    matches = sorted(p for p in raw_dir.rglob(train_file) if p.is_file())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SplitError(f"{train_file} not found under {raw_dir}")
    raise SplitError(f"{train_file} matched {len(matches)} files under {raw_dir}")


def _targets(raw: dict) -> list[str]:
    target = raw["target"]
    if isinstance(target, str):
        cols = [c.strip() for c in target.split(",") if c.strip()]
    elif isinstance(target, list):
        cols = [str(c) for c in target]
    else:
        raise SplitError("[prepare]: target must be a column name or a list of them")
    if not cols:
        raise SplitError("[prepare]: target is empty")
    return cols


def read_labeled_csv(path: Path, *, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Load a labeled CSV, optionally reservoir-sampling to ``max_rows``.

    The reservoir is the one task prep uses: uniform over the whole file,
    reproducible from ``seed``, without holding the file in memory.
    """
    if max_rows is None:
        return pd.read_csv(path)
    if max_rows <= 0:
        raise SplitError(f"max_rows must be positive, got {max_rows}")

    rng = np.random.default_rng(seed)
    reservoir: pd.DataFrame | None = None
    columns: list[str] | None = None
    n_seen = 0
    for chunk in pd.read_csv(path, chunksize=100_000):
        if columns is None:
            columns = list(chunk.columns)
        chunk = chunk.reset_index(drop=True)
        chunk_len = len(chunk)
        if n_seen < max_rows:
            need = max_rows - n_seen
            if chunk_len <= need:
                reservoir = chunk if reservoir is None else pd.concat([reservoir, chunk], ignore_index=True)
                n_seen += chunk_len
                continue
            fill = chunk.iloc[:need]
            reservoir = fill.reset_index(drop=True) if reservoir is None else pd.concat(
                [reservoir, fill], ignore_index=True)
            n_seen = max_rows
            rest = chunk.iloc[need:]
        else:
            rest = chunk
        if len(rest) == 0:
            continue
        assert reservoir is not None and len(reservoir) == max_rows
        positions = np.arange(n_seen + 1, n_seen + len(rest) + 1)
        js = rng.integers(0, positions)
        replace = js < max_rows
        if replace.any():
            cols = columns or list(reservoir.columns)
            data = {c: reservoir[c].to_numpy(copy=True) for c in cols}
            rest_data = {c: rest[c].to_numpy() for c in cols}
            for c in cols:
                data[c][js[replace]] = rest_data[c][np.flatnonzero(replace)]
            reservoir = pd.DataFrame(data)
        n_seen += len(rest)
    if reservoir is None:
        return pd.DataFrame(columns=columns or [])
    return reservoir.reset_index(drop=True)


def _preprocess(df: pd.DataFrame, name: str | None, targets: list[str]) -> pd.DataFrame:
    if not name:
        return df
    if name == "tps_dec_2021":
        if len(targets) != 1:
            raise SplitError("preprocess tps_dec_2021 expects one target column")
        counts = df[targets[0]].value_counts()
        keep = counts[counts >= 2].index
        return df.loc[df[targets[0]].isin(keep)].reset_index(drop=True)
    if name == "ventilator":
        missing = [c for c in ("breath_id", "pressure") if c not in df.columns]
        if missing:
            raise SplitError(f"preprocess ventilator expects columns {missing}")
        return df
    raise SplitError(f"[prepare]: unknown preprocess {name!r}")


def split_frame(
    df: pd.DataFrame,
    *,
    targets: list[str],
    test_size: float,
    seed: int,
    strategy: str,
    group_column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [c for c in targets if c not in df.columns]
    if missing:
        raise SplitError(f"target column(s) {missing} not in {list(df.columns)}")
    if not 0.0 < test_size < 1.0:
        raise SplitError(f"test_size must be in (0, 1), got {test_size}")
    if strategy == "groups":
        if group_column not in df.columns:
            raise SplitError(f"group_column {group_column!r} not in {list(df.columns)}")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, groups=df[group_column]))
        return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    strat = None
    if strategy == "stratified":
        if len(targets) != 1:
            raise SplitError("stratified split needs exactly one target column")
        strat = df[targets[0]]
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def prepare(dataset: Path) -> Prepared:
    dataset = dataset.resolve()
    raw = load_prepare(dataset)
    targets = _targets(raw)
    strategy = str(raw.get("strategy", "rows"))
    test_size = float(raw.get("test_size", 0.2))
    seed = int(raw.get("seed", 42))
    train_file = str(raw.get("train_file", "train.csv"))
    raw_dir = dataset / "raw"
    unzip_archives(raw_dir)
    source = find_train_csv(raw_dir, train_file)
    max_rows = raw.get("max_rows")
    df = read_labeled_csv(source, max_rows=None if max_rows is None else int(max_rows), seed=seed)
    df = _preprocess(df, raw.get("preprocess"), targets)
    train_df, test_labeled = split_frame(
        df, targets=targets, test_size=test_size, seed=seed, strategy=strategy,
        group_column=raw.get("group_column"),
    )
    test_df = test_labeled.drop(columns=targets)
    answer_df = test_labeled[targets].copy()

    input_dir = dataset / "input"
    scoring = dataset / "scoring"
    input_dir.mkdir(parents=True, exist_ok=True)
    scoring.mkdir(parents=True, exist_ok=True)
    train_csv = input_dir / "train.csv"
    test_csv = input_dir / "test.csv"
    answer_csv = scoring / "answer.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    answer_df.to_csv(answer_csv, index=False)
    return Prepared(
        dataset=dataset, n_source=len(df), n_train=len(train_df), n_test=len(test_df),
        strategy=strategy, seed=seed, train_csv=train_csv, test_csv=test_csv, answer_csv=answer_csv,
    )
