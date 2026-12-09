"""Production monitoring that decides whether to trigger continuous training.

Reads records written by the app (feedback/ and interpretations/, local dir or s3://) and checks:
  1. enough new labelled examples (feedback with a correction or a rating)
  2. quality: share of thumbs-down among rated interpretations
  3. input drift on the interpreter's own inputs (PSI on numeric features, shift in dataset-type mix)
"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .config import load_config
from .profile import flatten_numeric, psi, tvd


def iter_records(uri: str, since: Optional[datetime] = None) -> Iterator[Dict[str, Any]]:
    """Yield JSON records under a local dir or an s3:// prefix, optionally only those created after `since`."""
    def keep(rec):
        if since is None:
            return True
        try:
            return datetime.fromisoformat(rec["created_at"]) >= since
        except Exception:
            return True
    if uri.startswith("s3://"):
        import boto3
        bucket, _, prefix = uri[5:].partition("/")
        s3 = boto3.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".json") and (since is None or obj["LastModified"] >= since):
                    rec = json.loads(s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read())
                    if keep(rec):
                        yield rec
    else:
        for p in sorted(Path(uri).rglob("*.json")):
            rec = json.loads(p.read_text())
            if keep(rec):
                yield rec


def check(records_uri: str, reference_profile: Optional[Dict[str, Any]], cfg: Dict[str, Any], trained_at: Optional[datetime] = None,
          last_run_at: Optional[datetime] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    m = cfg["monitoring"]
    now = now or datetime.now(timezone.utc)
    window_start = now - timedelta(days=m["window_days"])
    reasons: List[str] = []
    stats: Dict[str, Any] = {}

    if last_run_at and (now - last_run_at) < timedelta(days=m["min_days_between_runs"]):
        return {"trigger": False, "reasons": [], "skipped": f"last run was less than {m['min_days_between_runs']} days ago", "stats": {}}

    feedback = list(iter_records(os.path.join(records_uri, "feedback") if not records_uri.startswith("s3://") else records_uri.rstrip("/") + "/feedback", trained_at))
    recent_fb = [r for r in feedback if _after(r, window_start)]
    labelled = [r for r in feedback if r.get("corrected_interpretation")]
    stats["feedback_since_training"], stats["labelled_since_training"] = len(feedback), len(labelled)
    if len(labelled) >= m["min_new_labelled_examples"]:
        reasons.append(f"new_data: {len(labelled)} corrected examples since last training (>= {m['min_new_labelled_examples']})")

    rated = [r for r in recent_fb if r.get("rating") in ("up", "down")]
    stats["rated_in_window"] = len(rated)
    if len(rated) >= m["min_feedback_for_quality_check"]:
        down = sum(1 for r in rated if r["rating"] == "down") / len(rated)
        stats["thumbs_down_rate"] = round(down, 4)
        if down > m["max_thumbs_down_rate"]:
            reasons.append(f"quality: {down:.0%} thumbs-down in the last {m['window_days']} days (> {m['max_thumbs_down_rate']:.0%})")

    if reference_profile:
        base = records_uri.rstrip("/")
        inter = [r for r in iter_records(base + "/interpretations", window_start) if isinstance(r.get("llm_input"), dict)]
        stats["interpretations_in_window"] = len(inter)
        if len(inter) >= 50:
            cols: Dict[str, List[float]] = {}
            types: Dict[str, int] = {}
            for r in inter:
                inp = r["llm_input"]
                types[inp.get("dataset_type", "?")] = types.get(inp.get("dataset_type", "?"), 0) + 1
                for k, v in flatten_numeric(inp).items():
                    cols.setdefault(k, []).append(v)
            worst = {}
            for k, ref in reference_profile.get("numeric", {}).items():
                if k in cols and len(cols[k]) >= 30:
                    worst[k] = round(psi(ref["edges"], cols[k]), 4)
            stats["psi"] = dict(sorted(worst.items(), key=lambda kv: -kv[1])[:5])
            hot = {k: v for k, v in worst.items() if v > m["psi_alert"]}
            if hot:
                reasons.append(f"input_drift: PSI above {m['psi_alert']} for {', '.join(sorted(hot))}")
            d = tvd(reference_profile.get("dataset_types", {}), types)
            stats["dataset_type_tvd"] = round(d, 4)
            if d > m["dataset_type_tvd_alert"]:
                reasons.append(f"input_drift: dataset-type mix shifted (TVD {d:.2f} > {m['dataset_type_tvd_alert']})")
    return {"trigger": bool(reasons), "reasons": reasons, "stats": stats, "checked_at": now.isoformat()}


def champion_profile(reg):
    """(reference_profile, trained_at) of the model currently approved in the registry, or (None, None)."""
    import tarfile
    import boto3
    c = reg.champion()
    if not c:
        return None, None
    uri = c["InferenceSpecification"]["Containers"][0]["ModelDataUrl"]
    bucket, _, key = uri[5:].partition("/")
    body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"]
    with tarfile.open(fileobj=body, mode="r|gz") as tar:      # streamed: the adapter can be large
        for m in tar:
            if m.name.endswith("reference_profile.json"):
                return json.loads(tar.extractfile(m).read()), c.get("CreationTime")
    return None, c.get("CreationTime")


def _after(rec: Dict[str, Any], t: datetime) -> bool:
    try:
        return datetime.fromisoformat(rec["created_at"]) >= t
    except Exception:
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Decide whether continuous training should run")
    ap.add_argument("--records", required=True, help="local dir or s3://bucket/prefix containing feedback/ and interpretations/")
    ap.add_argument("--reference-profile", help="reference_profile.json saved with the champion model")
    ap.add_argument("--trained-at", help="ISO time of the champion's training (only newer feedback counts)")
    ap.add_argument("--last-run-at", help="ISO time of the last CT run (cool-down)")
    ap.add_argument("--config")
    ap.add_argument("--registry", choices=["none", "sagemaker"], default="none", help="read profile and training time from the champion model")
    ap.add_argument("--out", default="trigger.json")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    ref = json.loads(Path(a.reference_profile).read_text()) if a.reference_profile and Path(a.reference_profile).exists() else None
    t = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None
    trained_at = t(a.trained_at)
    if a.registry == "sagemaker":
        from .registry import SageMakerRegistry
        prof, created = champion_profile(SageMakerRegistry(cfg["model_package_group"], os.getenv("AWS_REGION")))
        ref = ref or prof
        trained_at = trained_at or (created if isinstance(created, datetime) else None)
    res = check(a.records, ref, cfg, trained_at, t(a.last_run_at))
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"trigger={'true' if res['trigger'] else 'false'}\n")
            f.write("reasons=" + "; ".join(res["reasons"]).replace("\n", " ") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
