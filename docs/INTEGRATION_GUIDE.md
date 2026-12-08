# Integration Guide (DriftGuard)

All modules are plain Python files. The app imports them by name at run time, so no restart
logic is needed beyond reloading uvicorn.

## 1. Flow and how each module is called

1. `POST /api/jobs` (multipart: `dataset_type`, `reference`, `production`) saves both uploads. Each of `reference` and `production` is either one `.zip` or one or more plain files (repeat the field). Mixing a ZIP with other files is rejected (400 `mixed_upload`).
2. ZIPs are unpacked with `safe_extract`; plain files are used as a folder as-is. `safe_extract` (blocks `..` paths, symlinks, encrypted ZIPs, zip bombs, size limits).
3. `validate.validate_<type>.validate(dir)` runs on each extracted folder.
4. Compatibility check: if both summaries have `columns`, they must share at least one.
5. `models.drift_models.<type>_drift.detect_drift(reference_path, production_path)`.
6. Plot files are copied to `generated/<job_id>/` and given a URL.
7. `models.llms.drift_interpreter.interpret_drift(input_data)` (optional, never fails the job).
8. The report is assembled. UI polls `GET /api/jobs/{id}` and reads `report`.

Dataset type ids: `tabular`, `text`, `vision`, `timeseries`, `audio`.

## 2. Validation scripts (included)

| Type | File |
|---|---|
| tabular | `backend/validate/validate_tabular.py` |
| text | `backend/validate/validate_text.py` |
| vision | `backend/validate/validate_vision.py` |
| timeseries | `backend/validate/validate_timeseries.py` |
| audio | `backend/validate/validate_audio.py` |

Function: `validate(dataset_dir: str) -> dict`. Input: path to an extracted folder.

Output:

```json
{
  "success": true,
  "modality": "tabular",
  "errors": [],
  "warnings": ["Very few rows (<30). Statistical drift tests may be unreliable."],
  "summary": {"files": 1, "total_rows": 60, "n_columns": 3, "columns": ["a", "b", "c"]}
}
```

Failure example: `{"success": false, "errors": ["Cannot read d.parquet: ArrowInvalid: ..."], "warnings": [], "summary": {}}`

`summary.columns` (list of names) enables the cross-dataset column check. Other keys are free-form.

## 3. Drift scripts (included)

All five scripts plus `_drift_core.py` are in `backend/models/drift_models/` (see the README there). The notes below
are the contract the app relies on. The included scripts follow it. If you replace one, keep to it.

Extra fields the included scripts return, and how the dashboard uses them:

- `overall.score_definition` (string): shown under "How the score is defined", and removed before the LLM call.
- `features[].drift_type`: used for the drift-type filter in the feature table.
- `metadata.drift_types_detected` (list of `{drift_type, drift_score, severity, top_feature, n_features_detected}`): shown as drift-type cards.
- `metadata.method` (string): shown under the overall status.
- `severity` may be `moderate` (treated like `medium`).
- Metrics with `null` values are hidden.

Original contract:

Files (create each one you need):

- `backend/models/drift_models/tabular_drift.py`
- `backend/models/drift_models/text_drift.py`
- `backend/models/drift_models/vision_drift.py`
- `backend/models/drift_models/timeseries_drift.py`
- `backend/models/drift_models/audio_drift.py`

```python
def detect_drift(reference_path: str, production_path: str) -> dict:
    """Return JSON-serializable drift detection results."""
```

Input: folders with the extracted reference and production data (already validated).
Must return a `dict` that survives `json.dumps` (convert numpy types first).
Raise an exception to fail the job; the message is shown to the user.

### Output contract

Every field is optional. Unknown fields are kept. Metric names are not fixed.

```json
{
  "overall": {"drift_detected": true, "severity": "high", "score": 0.42},
  "metrics": {"drifted_features": 3, "total_features": 10, "mean_psi": 0.21},
  "features": [
    {"name": "income", "drift_detected": true, "severity": "high", "score": 0.42,
     "metrics": {"psi": 0.42, "ks_statistic": 0.31, "p_value": 0.0001}}
  ],
  "distributions": [
    {"feature": "income", "labels": ["0-10k", "10-20k"], "reference": [0.4, 0.6], "production": [0.2, 0.8]}
  ],
  "timeseries": [
    {"name": "rolling_mean", "x": ["2024-01-01", "2024-01-02"],
     "series": {"reference": [1.0, 1.1], "production": [1.4, 1.6]}}
  ],
  "charts": [
    {"title": "Drift score by feature", "type": "bar", "x": ["a", "b"], "series": {"score": [0.1, 0.4]}}
  ],
  "plots": [
    {"title": "Embedding shift", "path": "/abs/path/plot.png", "description": "optional"}
  ],
  "warnings": ["Column 'x' had 12% missing values and was imputed."],
  "metadata": {"method": "PSI + KS", "n_reference": 5000, "n_production": 4800}
}
```

Field notes:

- `overall.severity`: one of `none`, `low`, `medium`, `high`, `critical` (others show grey).
- `overall` may be omitted; top-level `drift_detected`, `severity`, `score` are then used.
- `features[]`: `name`, `drift_detected`, `severity` appear first in the table. Every other scalar key and every key inside `metrics` becomes a sortable column. Nothing is hardcoded.
- `distributions[]`: bars for reference vs production. Use `labels` (or `bins`) plus `reference` and `production`, or a `series` dict with any number of named series.
- `timeseries[]`: line chart. `x` (or `timestamps`) plus `series` dict.
- `charts[]`: `type` is `bar` or `line`. Same `x` and `series` shape. Optional `x_label`, `y_label`.
- `plots[]`: `path` to a png/jpg/svg/webp/gif file. It is copied and served. Or pass `data_uri` (`data:image/png;base64,...`).
- Wrong types (for example `features` not a list) are ignored and a warning is added.

### Errors the user sees

| Code | Cause |
|---|---|
| `drift_script_missing` | File not found. Message names the expected path. |
| `drift_script_import_failed` | Import error, e.g. a missing pip package |
| `drift_script_invalid` | No callable `detect_drift` |
| `drift_invalid_input` | Your function raised `ValueError`. The message is shown as is, so make it user-readable. |
| `drift_script_failed` | Your function raised any other exception |
| `drift_invalid_response` | Not a dict, or not JSON-serializable |

## 4. LLM interpreter (you add this)

File: `backend/models/llms/drift_interpreter.py`

```python
def interpret_drift(input_data: dict) -> dict:
    """Return a structured interpretation of drift results."""
```

### Input

Numbers and metadata only. Plots, images, raw distributions, and time-series arrays are removed.
Features are capped at `MAX_LLM_FEATURES` (default 50). Long prose fields (such as `score_definition`) and null metrics are removed.

```json
{
  "dataset_type": "tabular",
  "datasets": {
    "reference": {"files": 1, "total_rows": 5000, "n_columns": 4, "columns": ["age", "income"]},
    "production": {"files": 1, "total_rows": 4800, "n_columns": 4, "columns": ["age", "income"]}
  },
  "overall": {"drift_detected": true, "severity": "high", "score": 0.42},
  "metrics": {"drifted_features": 3},
  "features": [{"name": "income", "drift_detected": true, "severity": "high", "metrics": {"psi": 0.42}}],
  "features_truncated": false,
  "total_features": 4,
  "warnings": [],
  "metadata": {}
}
```

### Output (required)

```json
{
  "overall_conclusion": "Significant distribution drift detected.",
  "drift_assessment": {"drift_detected": true, "severity": "high", "confidence": "high"},
  "findings": [],
  "possible_causes": [],
  "recommendations": [],
  "limitations": []
}
```

Required: `overall_conclusion` (string) and `drift_assessment` with `drift_detected` (bool),
`severity` (string), `confidence` (string). The four lists default to empty. Extra keys are kept.

### Failure handling

| Status in report | Meaning |
|---|---|
| `unavailable` | File not found. Report built without interpretation. |
| `failed` | Import error, missing function, or your function raised |
| `invalid_response` | Output did not match the contract |

In every failure case the UI shows the reason and **no interpretation text**.

## 5. API summary

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | Which scripts are installed, mock flag, limits |
| GET | `/api/dataset-types` | The five types |
| POST | `/api/jobs` | Returns `{job_id}` (202). 400 bad type or non-zip. 413 too large. |
| GET | `/api/jobs/{id}` | `status`, `progress`, `stages`, `validation`, `error`, `report` |
| GET | `/api/jobs/{id}/report` | Report only. 409 if not ready. |

`GET /api/health` is the quickest way to confirm your scripts are picked up.
