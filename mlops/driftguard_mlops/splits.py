"""Deterministic, leakage-safe dataset splits."""
import hashlib
import json
from typing import Any, Dict, Iterable, List, Set, Tuple

from .prompting import compact


def _u(rec_id: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{rec_id}".encode()).hexdigest()[:8], 16) / 2 ** 32


def input_hash(inp: Dict[str, Any]) -> str:
    return hashlib.sha256(compact(inp).encode()).hexdigest()


def split_records(records: List[Dict[str, Any]], val_frac: float = 0.1, test_frac: float = 0.1, seed: int = 13,
                  exclude_input_hashes: Iterable[str] = ()) -> Tuple[List[dict], List[dict], List[dict], int]:
    """Hash-based split by record id (stable when data grows). Records whose input matches an excluded hash
    (golden set) are dropped. Returns train, val, test, n_excluded."""
    excl: Set[str] = set(exclude_input_hashes)
    train, val, test, dropped = [], [], [], 0
    for r in records:
        if input_hash(r["input"]) in excl:
            dropped += 1
            continue
        u = _u(str(r["id"]), seed)
        (test if u < test_frac else val if u < test_frac + val_frac else train).append(r)
    return train, val, test, dropped


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError as e:
                    raise ValueError(f"{path}:{i} is not valid JSON ({e})")
    return out


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
