"""Build input/ and scoring/answer.csv from a dataset's [prepare] recipe.

    python -m task_split titanic
    python -m task_split path/to/dataset

The Kaggle download is get_data.sh's job. This reads <dataset>/raw/<train_file>.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import SplitError, prepare


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="task_split", description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", type=Path, help="dataset folder (dataset.toml and raw/)")
    args = ap.parse_args(argv)
    try:
        result = prepare(args.dataset)
    except SplitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{result.dataset.name}: {result.n_source:,} source rows -> "
        f"train {result.n_train:,}, test {result.n_test:,} "
        f"({result.strategy}, seed {result.seed})"
    )
    print(f"  {result.train_csv}")
    print(f"  {result.test_csv}")
    print(f"  {result.answer_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
