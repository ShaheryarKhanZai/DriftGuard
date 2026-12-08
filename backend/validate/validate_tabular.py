"""Validate a tabular dataset directory (csv, tsv, parquet, xlsx, json, jsonl)."""
from pathlib import Path
from typing import Any, Dict

from ._common import build_result, cap, check_dir, iter_files, rel

SUPPORTED = {".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".json", ".jsonl"}
SAMPLE_ROWS = 5000


def _read(path: Path):
    import pandas as pd
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path, nrows=SAMPLE_ROWS)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t", nrows=SAMPLE_ROWS)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=SAMPLE_ROWS)
    if ext == ".jsonl":
        return pd.read_json(path, lines=True, nrows=SAMPLE_ROWS)
    return pd.read_json(path)


def _count_rows(path: Path, df) -> int:
    if path.suffix.lower() in (".csv", ".tsv"):
        with open(path, "rb") as f:
            return max(sum(1 for _ in f) - 1, 0)
    return len(df)


def validate(dataset_dir: str) -> Dict[str, Any]:
    errors, warnings = [], []
    root = check_dir(dataset_dir, errors)
    summary: Dict[str, Any] = {}
    if root is None:
        return build_result("tabular", errors, warnings, summary)

    files = iter_files(root)
    good = [f for f in files if f.suffix.lower() in SUPPORTED]
    ignored = [f for f in files if f.suffix.lower() not in SUPPORTED]
    if ignored:
        warnings.append(f"{len(ignored)} unsupported file(s) ignored, e.g. {', '.join(cap([rel(f, root) for f in ignored], 3))}")
    if not good:
        errors.append(f"No supported tabular files found. Supported: {', '.join(sorted(SUPPORTED))}")
        return build_result("tabular", errors, warnings, summary)

    columns, first_cols, total_rows, dtypes = [], None, 0, {}
    for f in good:
        try:
            df = _read(f)
        except Exception as e:
            errors.append(f"Cannot read {rel(f, root)}: {type(e).__name__}: {str(e)[:200]}")
            continue
        if df.shape[1] == 0 or len(df) == 0:
            errors.append(f"{rel(f, root)} has no rows or no columns")
            continue
        cols = [str(c) for c in df.columns]
        if first_cols is None:
            first_cols = cols
            dtypes = {str(c): str(t) for c, t in df.dtypes.items()}
        elif set(cols) != set(first_cols):
            warnings.append(f"{rel(f, root)} has different columns than the first file")
        for c in cols:
            if c not in columns:
                columns.append(c)
        total_rows += _count_rows(f, df)

    if not errors:
        summary = {
            "files": len(good),
            "file_names": cap([rel(f, root) for f in good]),
            "total_rows": total_rows,
            "n_columns": len(columns),
            "columns": columns,
            "column_dtypes": dtypes,
        }
        if total_rows < 30:
            warnings.append("Very few rows (<30). Statistical drift tests may be unreliable.")
    return build_result("tabular", errors, warnings, summary)
