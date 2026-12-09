"""Structured (JSON-lines) events on stdout. CloudWatch metric filters and the monitoring job read these."""
import json
import sys
import time
from typing import Any


def emit(event: str, **fields: Any) -> None:
    rec = {"ts": round(time.time(), 3), "event": event, **fields}
    try:
        sys.stdout.write("DG_EVENT " + json.dumps(rec, default=str) + "\n")
        sys.stdout.flush()
    except Exception:  # telemetry must never break a job
        pass
