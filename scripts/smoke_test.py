#!/usr/bin/env python3
"""Post-deploy smoke test (standard library only).

  python scripts/smoke_test.py --base-url https://staging.example.com --expect-version <git sha>

Checks: UI is served, API health + version, and one real end-to-end job (two tiny CSV files) reaches 'completed'.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid


def http(method, url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def multipart(fields, files):
    b = uuid.uuid4().hex
    out = b""
    for k, v in fields.items():
        out += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, (name, content) in files:
        out += f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\nContent-Type: text/csv\r\n\r\n'.encode() + content + b"\r\n"
    return out + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def csv(shift):
    rows = ["age,income,score"] + [f"{30 + (i % 40) + shift},{40000 + i * 37 + shift * 900},{(i * 7) % 100 / 100}" for i in range(400)]
    return "\n".join(rows).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--expect-version")
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--skip-ui", action="store_true", help="API only (no frontend behind this URL)")
    a = ap.parse_args()
    base = a.base_url.rstrip("/")

    if not a.skip_ui:
        st, body = http("GET", base + "/")
        assert st == 200 and b"<div id=\"root\">" in body, f"UI not served (HTTP {st})"
    st, body = http("GET", base + "/api/health")
    assert st == 200, f"health HTTP {st}"
    health = json.loads(body)
    print("health:", health)
    assert health["status"] == "ok"
    if a.expect_version:
        assert health["version"] == a.expect_version, f"version {health['version']} != expected {a.expect_version}"
    assert all(health["drift_scripts"].values()), f"missing drift scripts: {health['drift_scripts']}"
    assert not health["mock_enabled"], "mock mode must be off outside development"

    data, ctype = multipart({"dataset_type": "tabular"}, [("reference", ("ref.csv", csv(0))), ("production", ("prod.csv", csv(6)))])
    st, body = http("POST", base + "/api/jobs", data, {"Content-Type": ctype})
    assert st == 202, f"job create HTTP {st}: {body[:200]}"
    jid = json.loads(body)["job_id"]
    t0 = time.time()
    while True:
        st, body = http("GET", f"{base}/api/jobs/{jid}")
        job = json.loads(body)
        if job["status"] in ("completed", "failed"):
            break
        assert time.time() - t0 < a.timeout, f"job still {job['status']} after {a.timeout}s"
        time.sleep(3)
    assert job["status"] == "completed", f"job failed: {job.get('error')}"
    drift = job["report"]["drift"]
    assert drift["features"] and drift["overall"].get("severity"), "report has no drift results"
    print(f"OK: job {jid} completed in {time.time() - t0:.0f}s, severity={drift['overall']['severity']}, llm={job['report']['llm']['status']}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"SMOKE TEST FAILED: {e}", file=sys.stderr)
        sys.exit(1)
