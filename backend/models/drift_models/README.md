# drift_models: Phase 1 drift detection scripts

Copy all six files into `backend/models/drift_models/` (`_drift_core.py` is required by the others).

    tabular_drift.py  text_drift.py  vision_drift.py  timeseries_drift.py  audio_drift.py  _drift_core.py

Each module exposes `detect_drift(reference_path: str, production_path: str) -> dict`, per INTEGRATION_GUIDE.md:
`overall`, `metrics`, `features[]`, `distributions[]`, `timeseries[]`, `charts[]`, `plots[]` (absolute PNG paths),
`warnings`, `metadata`. `overall.severity` is none|low|medium|high|critical. Invalid input raises
`ValueError` with a message that is safe to show the user. Output passes `json.dumps(allow_nan=False)`.

Required: numpy, pandas, scipy, scikit-learn, torch, matplotlib.
Optional: transformers (text), torchvision + Pillow (vision), tensorflow_hub (audio YAMNet), soundfile/librosa (audio),
vaderSentiment, langdetect, jsonschema, tqdm.

Environment variables
- `DRIFT_ENCODER`  auto (default: pretrained encoders, falling back with a warning) | light (offline stand-in encoders, for tests)
- `DRIFT_WORK_DIR` where plots/intermediates are written
- `DRIFT_MAX_SAMPLES` cap on samples used per dataset

Notes
- Encoder fallbacks (text MiniLM->hashing, vision ResNet18->pixel stats, audio YAMNet->log-mel) always add a warning
  and record the encoder in `metadata`. Time series uses descriptors only.
- `drift_score` is a classifier-based separability score, NOT a percentage of data that drifted.
- Concept drift is never claimed; it is listed as not evaluated. No LLM/interpreter code is included.
- Permutation counts are higher than in the Colab notebook (needed for Benjamini-Hochberg power), so per-type recall
  can be better than the notebook's reported numbers.
- Small samples (~100 images) lower detection power; a warning is emitted.
