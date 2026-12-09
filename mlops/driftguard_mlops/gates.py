"""Model validation gates. A model is registered only if every gate passes."""
from typing import Any, Dict, Optional


def _chk(name: str, kind: str, passed: bool, value: Any, threshold: Any) -> Dict[str, Any]:
    return {"name": name, "kind": kind, "passed": bool(passed), "value": value, "threshold": threshold}


def decide(metrics: Dict[str, Any], cfg: Dict[str, Any], golden: Optional[Dict[str, Any]] = None,
           champion: Optional[Dict[str, Any]] = None, baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    g = cfg["gates"]
    checks = []
    # 1. absolute floors
    for k, floor in g["absolute"].items():
        v = metrics.get(k)
        checks.append(_chk(k, "absolute", v is not None and v >= floor, v, f">= {floor}"))
    if "latency_p95_s_max" in g and metrics.get("latency_p95_s") is not None:
        checks.append(_chk("latency_p95_s", "absolute", metrics["latency_p95_s"] <= g["latency_p95_s_max"], metrics["latency_p95_s"], f"<= {g['latency_p95_s_max']}"))
    # 2. slices (each modality must hold up, not just the average)
    sl = g.get("slices", {})
    for t, m in (metrics.get("by_dataset_type") or {}).items():
        if m.get("n", 0) >= sl.get("min_cases", 5):
            for k, floor in sl.get("floors", {}).items():
                v = m.get(k)
                checks.append(_chk(f"{k}[{t}]", "slice", v is not None and v >= floor, v, f">= {floor}"))
    # 3. must not be worse than the rule baseline
    if baseline is not None:
        for k in g.get("vs_baseline", []):
            v, b = metrics.get(k), baseline.get(k)
            if v is not None and b is not None:
                checks.append(_chk(f"{k} vs baseline", "baseline", v >= b, v, f">= {b}"))
    # 4. must not regress against the current champion
    if champion is not None:
        for k, tol in g.get("max_regression_vs_champion", {}).items():
            v, c = metrics.get(k), champion.get(k)
            if v is not None and c is not None:
                checks.append(_chk(f"{k} vs champion", "champion", v >= c - tol, v, f">= {round(c - tol, 4)}"))
    # 5. golden regression cases
    if golden is not None and g.get("golden_must_pass", True):
        checks.append(_chk("golden_cases", "golden", golden["all_passed"], f"{golden['passed']}/{golden['total']}", "all"))
    failed = [c for c in checks if not c["passed"]]
    return {"passed": not failed, "passed_int": 0 if failed else 1, "n_checks": len(checks), "checks": checks,
            "reasons": [f"{c['name']}: {c['value']} (need {c['threshold']})" for c in failed],
            "champion_compared": champion is not None}
