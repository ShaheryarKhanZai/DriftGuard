# mlops

Continuous training for the DriftGuard interpreter model. Full explanation: `../docs/MLOPS.md`.

```bash
pip install -r requirements.txt            # core, enough for tests and the local pipeline
pip install -r requirements-pipeline.txt   # + SageMaker SDK (pipeline definition)
pip install -r requirements-train.txt      # + torch, transformers, peft (training / batch prediction)

python -m pytest                                                        # tests
python -m driftguard_mlops.make_sample_data --out /tmp/d.jsonl --n 500  # synthetic data, SMOKE TESTS ONLY
python -m driftguard_mlops.local_pipeline --data /tmp/d.jsonl           # whole flow without AWS
```

| Module | Job |
|---|---|
| `contracts.py` | Input, output and training-record schemas (kept in sync with the backend by a test) |
| `data_validation.py` | Gate on the training data |
| `splits.py` | Deterministic split, golden-set exclusion |
| `train.py` | LoRA / QLoRA fine-tuning (plain transformers + peft) |
| `predict.py`, `evaluate.py`, `gates.py` | Batch prediction, metrics, release decision |
| `registry.py` | Local and SageMaker model registry |
| `sagemaker_pipeline.py` | Pipeline definition and start/wait helpers |
| `deploy.py` | Canary rollout with rollback and smoke test |
| `monitor.py`, `build_dataset.py` | Triggers and dataset assembly |
| `serving/` | Inference container (`/ping`, `/invocations`) |
| `config/pipeline.yaml` | Thresholds and hyperparameters |
| `golden/golden_cases.jsonl` | Cases every model must pass |
