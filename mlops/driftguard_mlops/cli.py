"""Single entry point for every pipeline step (also the SageMaker container entrypoint).

  python -m driftguard_mlops.cli validate-data --data D --out-dir O
  python -m driftguard_mlops.cli split         --data D --out-dir O
  python -m driftguard_mlops.cli train         [--train F --validation F --model-dir M] [--dry-run]
  python -m driftguard_mlops.cli eval-model    --test F --model-dir M --out-dir O
  python -m driftguard_mlops.cli register      --evaluation E --model-uri U --registry sagemaker
  python -m driftguard_mlops.cli register-adapter --adapter adapter.zip --s3-prefix s3://B/ct/adapters --inference-image IMG
  python -m driftguard_mlops.cli monitor ...   |  local-pipeline ...
"""
import argparse
import json
import os
import sys

from .config import load_config
from .local_pipeline import GOLDEN


def _golden(a):
    return getattr(a, "golden", None) or os.getenv("GOLDEN_PATH") or GOLDEN


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="driftguard-mlops")
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate-data"); p.add_argument("--data", required=True); p.add_argument("--out-dir", required=True); p.add_argument("--golden")
    p = sub.add_parser("split"); p.add_argument("--data", required=True); p.add_argument("--out-dir", required=True); p.add_argument("--golden")
    p = sub.add_parser("train")
    p.add_argument("--train", default="/opt/ml/input/data/train/train.jsonl"); p.add_argument("--validation", default="/opt/ml/input/data/validation/validation.jsonl")
    p.add_argument("--model-dir", default=os.getenv("SM_MODEL_DIR", "/opt/ml/model")); p.add_argument("--dry-run", action="store_true")
    for k in ("base_model_id", "method"):
        p.add_argument(f"--{k.replace('_', '-')}")
    for k, t in (("epochs", int), ("learning_rate", float), ("per_device_batch_size", int), ("grad_accum_steps", int), ("max_seq_len", int)):
        p.add_argument(f"--{k.replace('_', '-')}", type=t)
    p = sub.add_parser("eval-model"); p.add_argument("--test", required=True); p.add_argument("--model-dir"); p.add_argument("--out-dir", required=True)
    p.add_argument("--golden"); p.add_argument("--registry", default=os.getenv("REGISTRY", "none")); p.add_argument("--registry-root", default="registry")
    p = sub.add_parser("register"); p.add_argument("--evaluation", required=True); p.add_argument("--model-uri", required=True)
    p.add_argument("--registry", default="local"); p.add_argument("--registry-root", default="registry"); p.add_argument("--inference-image", default="")
    p.add_argument("--metrics-s3-uri", default=""); p.add_argument("--git-sha", default=os.getenv("GIT_SHA", "")); p.add_argument("--region")
    p = sub.add_parser("register-adapter"); p.add_argument("--adapter", required=True, help="adapter.zip / folder / s3:// URI of the zip"); p.add_argument("--s3-prefix", required=True)
    p.add_argument("--inference-image", default=os.getenv("SERVING_IMAGE_URI", "")); p.add_argument("--metrics-json"); p.add_argument("--git-sha", default=os.getenv("GIT_SHA", "")); p.add_argument("--region")
    sub.add_parser("monitor", add_help=False); sub.add_parser("local-pipeline", add_help=False); sub.add_parser("build-dataset", add_help=False)

    if argv and argv[0] in ("monitor", "local-pipeline", "build-dataset"):
        if argv[0] == "monitor":
            from .monitor import main as m
        elif argv[0] == "build-dataset":
            from .build_dataset import main as m
        else:
            from .local_pipeline import main as m
        return m(argv[1:])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    if a.cmd == "validate-data":
        from .steps import step_validate
        rep = step_validate(a.data, a.out_dir, cfg, _golden(a))
        print(json.dumps({k: rep[k] for k in ("passed", "n_records", "failed", "warnings")}, indent=2))
        return 0 if rep["passed"] else 2
    if a.cmd == "split":
        from .steps import step_split
        print(json.dumps(step_split(a.data, a.out_dir, cfg, _golden(a)), indent=2))
        return 0
    if a.cmd == "train":
        from .train import main as train
        train(a.train, a.validation, a.model_dir, {k: getattr(a, k) for k in ("base_model_id", "method", "epochs", "learning_rate", "per_device_batch_size", "grad_accum_steps", "max_seq_len")}, a.dry_run, a.config)
        return 0
    if a.cmd == "eval-model":
        from .registry import make_registry
        from .steps import step_evaluate
        champion = None
        if a.registry != "none":
            try:
                champion = make_registry(a.registry, cfg["model_package_group"], a.registry_root, os.getenv("AWS_REGION")).champion_metrics()
            except Exception as e:  # first run: no group/champion yet
                print(f"no champion available ({type(e).__name__}); skipping champion comparison")
        res = step_evaluate(a.test, _golden(a), a.model_dir, a.out_dir, cfg, champion)
        print(json.dumps({"gate": {k: res["gate"][k] for k in ("passed", "reasons")}, "severity_match_rate": res["metrics"]["severity_match_rate"]}, indent=2))
        return 0
    if a.cmd == "register":
        from .registry import make_registry
        from .steps import step_register
        reg = make_registry(a.registry, cfg["model_package_group"], a.registry_root, a.region or os.getenv("AWS_REGION"))
        kw = {}
        if a.registry == "sagemaker":
            reg.ensure_group()
            kw = {"inference_image": a.inference_image, "metrics_s3_uri": a.metrics_s3_uri}
        pid = step_register(reg, a.model_uri, a.evaluation, cfg["training"], {"git_sha": a.git_sha}, **kw)
        print(json.dumps({"registered": pid}))
        return 0 if pid else 3
    if a.cmd == "register-adapter":
        import boto3
        from .register_adapter import AdapterError, register_adapter
        from .registry import SageMakerRegistry
        region = a.region or os.getenv("AWS_REGION")
        metrics = json.loads(open(a.metrics_json, encoding="utf-8").read()) if a.metrics_json else {}
        try:
            res = register_adapter(a.adapter, a.s3_prefix, a.inference_image, SageMakerRegistry(cfg["model_package_group"], region), boto3.client("s3", region_name=region), metrics, a.git_sha)
        except AdapterError as e:
            print(f"REGISTER FAILED: {e}", file=sys.stderr)
            return 3
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
