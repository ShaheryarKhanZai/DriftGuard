"""Validate a text dataset directory (txt, md, json, jsonl, csv, tsv)."""
import io
import json
from typing import Any, Dict

from ._common import MAX_ITEMS, build_result, cap, check_dir, iter_files, rel

SUPPORTED = {".txt", ".md", ".json", ".jsonl", ".csv", ".tsv"}


def validate(dataset_dir: str) -> Dict[str, Any]:
    errors, warnings = [], []
    root = check_dir(dataset_dir, errors)
    summary: Dict[str, Any] = {}
    if root is None:
        return build_result("text", errors, warnings, summary)

    files = iter_files(root)
    good = [f for f in files if f.suffix.lower() in SUPPORTED]
    if len(files) > len(good):
        warnings.append(f"{len(files) - len(good)} unsupported file(s) ignored")
    if not good:
        errors.append(f"No supported text files found. Supported: {', '.join(sorted(SUPPORTED))}")
        return build_result("text", errors, warnings, summary)

    if len(good) > MAX_ITEMS:
        warnings.append(f"Only the first {MAX_ITEMS} of {len(good)} files were checked")
    total_bytes = 0
    for f in good[:MAX_ITEMS]:
        ext = f.suffix.lower()
        try:
            raw = f.read_bytes()
            text = raw.decode("utf-8")
            if not text.strip():
                errors.append(f"{rel(f, root)} is empty")
                continue
            if ext == ".json":
                json.loads(text)
            elif ext == ".jsonl":
                for line in text.splitlines()[:1000]:
                    if line.strip():
                        json.loads(line)
            elif ext in (".csv", ".tsv"):
                import pandas as pd
                df = pd.read_csv(io.StringIO(text), sep="\t" if ext == ".tsv" else ",", nrows=1000)
                if not any(pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]) for c in df.columns):
                    errors.append(f"{rel(f, root)} has no text (string) column")
            total_bytes += len(raw)
        except UnicodeDecodeError:
            errors.append(f"{rel(f, root)} is not valid UTF-8")
        except Exception as e:
            errors.append(f"{rel(f, root)} is invalid: {type(e).__name__}: {str(e)[:150]}")
        if len(errors) >= 20:
            errors.append("Too many errors, stopping early")
            break

    if not errors:
        summary = {
            "files": len(good), "file_names": cap([rel(f, root) for f in good]),
            "total_bytes": total_bytes,
            "extensions": sorted({f.suffix.lower() for f in good}),
        }
    return build_result("text", errors, warnings, summary)
