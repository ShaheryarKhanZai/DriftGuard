"""Shared helpers for validation scripts."""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_ITEMS = int(os.getenv("MAX_VALIDATE_ITEMS", "5000"))


def iter_files(root) -> List[Path]:
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts:
            out.append(p)
    return out


def check_dir(dataset_dir, errors: List[str]) -> Optional[Path]:
    p = Path(dataset_dir)
    if not p.is_dir():
        errors.append(f"Dataset directory does not exist: {dataset_dir}")
        return None
    return p


def build_result(modality: str, errors: List[str], warnings: List[str], summary: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "success": not errors,
        "modality": modality,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }


def cap(items: list, n: int = 20) -> list:
    return items[:n]


def rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name
