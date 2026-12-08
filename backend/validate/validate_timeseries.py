"""Validate a time-series dataset directory (csv, tsv, parquet)."""
import warnings as _w
from pathlib import Path
from typing import Any, Dict, Optional

from ._common import build_result, cap, check_dir, iter_files, rel

SUPPORTED = {".csv", ".tsv", ".parquet"}
TIME_HINTS = ("time", "date", "timestamp", "datetime", "ds")


def _read(path: Path):
    import pandas as pd
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if ext == ".tsv" else ",")


def _time_col(df) -> Optional[str]:
    import pandas as pd
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return str(c)
    for c in df.columns:
        if any(h in str(c).lower() for h in TIME_HINTS):
            try:
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    pd.to_datetime(df[c])
                return str(c)
            except Exception:
                continue
    return None


def validate(dataset_dir: str) -> Dict[str, Any]:
    import pandas as pd
    errors, warnings = [], []
    root = check_dir(dataset_dir, errors)
    summary: Dict[str, Any] = {}
    if root is None:
        return build_result("timeseries", errors, warnings, summary)

    files = iter_files(root)
    good = [f for f in files if f.suffix.lower() in SUPPORTED]
    if len(files) > len(good):
        warnings.append(f"{len(files) - len(good)} unsupported file(s) ignored")
    if not good:
        errors.append(f"No supported time-series files found. Supported: {', '.join(sorted(SUPPORTED))}")
        return build_result("timeseries", errors, warnings, summary)

    all_cols, numeric, rows, tcol, trange = [], [], 0, None, None
    for f in good:
        try:
            df = _read(f)
        except Exception as e:
            errors.append(f"Cannot read {rel(f, root)}: {type(e).__name__}: {str(e)[:200]}")
            continue
        if len(df) == 0:
            errors.append(f"{rel(f, root)} has no rows")
            continue
        tc = _time_col(df)
        num = [str(c) for c in df.select_dtypes("number").columns if str(c) != tc]
        if not num:
            errors.append(f"{rel(f, root)} has no numeric value columns")
            continue
        if tc is None:
            warnings.append(f"{rel(f, root)}: no time column detected, row order will be used")
        else:
            tcol = tcol or tc
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                t = pd.to_datetime(df[tc], errors="coerce")
            if t.isna().any():
                warnings.append(f"{rel(f, root)}: {int(t.isna().sum())} unparseable timestamps in '{tc}'")
            elif not t.is_monotonic_increasing:
                warnings.append(f"{rel(f, root)}: timestamps are not sorted")
            if t.notna().any() and trange is None:
                trange = [str(t.min()), str(t.max())]
        for c in df.columns:
            if str(c) not in all_cols:
                all_cols.append(str(c))
        numeric = list(dict.fromkeys(numeric + num))
        rows += len(df)

    if not errors:
        summary = {
            "files": len(good), "file_names": cap([rel(f, root) for f in good]),
            "total_rows": rows, "columns": all_cols, "numeric_columns": numeric,
            "time_column": tcol, "time_range": trange,
        }
    return build_result("timeseries", errors, warnings, summary)
