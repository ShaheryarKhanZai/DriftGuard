"""Shared drift-detection engine for the backend drift scripts (tabular / text / vision / timeseries / audio).

Generated from the Phase 1 notebook (sections 0.x): the domain-classifier two-sample test (held-out AUC, reference-vs-reference noise floor),
the statistics helpers (KS / PSI / Wasserstein / chi-square / JS / MMD / permutation tests with group-level permutations), the
Benjamini-Hochberg feature-level decisions, the severity rules and the user-facing plotting helpers - plus `to_contract`, which converts the
notebook's standardized record into the dict described in INTEGRATION_GUIDE.md section 3.

Required packages: numpy, pandas, scipy, scikit-learn, torch, matplotlib.  Optional: jsonschema (record self-validation), tqdm.
Nothing is installed at run time and nothing is downloaded unless a modality script asks for a pretrained encoder (see DRIFT_ENCODER).

Environment variables (all optional):
    DRIFT_ENCODER      auto (default) | light   - 'light' never loads/downloads a pretrained encoder (stand-ins are used and reported)
    DRIFT_WORK_DIR     scratch directory for caches and plots (default: <system temp>/drift_work)
    DRIFT_MAX_SAMPLES  cap on documents / images / clips per dataset (default depends on the modality)
"""
import os, sys, re, json, math, time, hashlib, random, importlib, importlib.util, warnings, zipfile, shutil, io, glob, string, platform, tempfile, threading
import datetime as dt
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field

import numpy as np, pandas as pd
import scipy.stats as st
import torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try: from tqdm.auto import tqdm
except Exception:
    def tqdm(it=None, **kw): return it
try: import jsonschema
except Exception: jsonschema = None

warnings.filterwarnings("ignore", category=UserWarning); warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="ks_2samp"); warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
FAST_DEMO = False
OFFLINE_STUB_ENCODERS = os.environ.get("DRIFT_ENCODER", "auto").strip().lower() == "light"
IN_COLAB = False
CLUSTER_PERMS = 1000                # group-level permutations; >= 1000 so Benjamini-Hochberg over ~20 tests can reach p < 0.05 (min adjusted p ~ m/(1+perms))
NOTEBOOK_VERSION = "1.0.0"
WORK_DIR = Path(os.environ.get("DRIFT_WORK_DIR") or (Path(tempfile.gettempdir()) / "drift_work"))
MODELS_DIR, OUT_DIR, CACHE_DIR, DATA_DIR = (WORK_DIR / n for n in ("models", "outputs", "cache", "data"))
for _d in (MODELS_DIR, OUT_DIR, CACHE_DIR, DATA_DIR): _d.mkdir(parents=True, exist_ok=True)

def optional_import(import_name, pip_name=None):
    """Import an optional dependency. Returns the module or None (never raises, never installs)."""
    try: return importlib.import_module(import_name)
    except Exception: return None

def _ensure(pkgs):
    """Backend variant of the notebook's installer: never installs, raises a clear ImportError instead."""
    missing = [pip for imp, pip in pkgs.items() if importlib.util.find_spec(imp) is None]
    if missing: raise ImportError("missing Python package(s): " + ", ".join(missing) + " (install them in the backend environment)")


# ====================================================================================================
# Engine copied from the notebook (sections 0.x)
# ====================================================================================================

def set_global_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCHEMA_VERSION = "1.0"

MODEL_VERSION = "1.0"

MODALITIES = ["text", "vision", "tabular", "timeseries", "audio"]

SEVERITY_ORDER = ["none", "low", "moderate", "high"]

ALPHA = 0.05                                   # significance level for every test

DRIFT_SCORE_THRESHOLDS = {"low": 0.10, "moderate": 0.30, "high": 0.60}      # on drift_score = max(0, 2*AUC-1)

FEATURE_SCORE_THRESHOLDS = {"low": 0.10, "moderate": 0.25, "high": 0.50}    # on per-feature scores in [0, 1]

MIN_SAMPLES = 30        # hard minimum per dataset (below this a held-out evaluation is meaningless)

LOW_POWER_N = 200       # warn below this

DRIFT_SCORE_DEFINITION = (
    "drift_score = max(0, 2*AUC - 1), where AUC is the held-out ROC AUC of a domain classifier that separates "
    "reference from production samples (MLP on modality features; warm-started from the saved detector head when the "
    "feature space is compatible, fitted on a group-aware training split of the pair and evaluated on the disjoint held-out split). "
    "0 = indistinguishable (chance), 1 = perfectly separable. It measures discriminability, not the percentage of drifted data. "
    "drift_detected requires one-sided Mann-Whitney p < 0.05 on held-out scores AND drift_score >= 0.10. "
    "Severity thresholds on drift_score: none (not detected), low [0.10,0.30), moderate [0.30,0.60), high >= 0.60 "
    "(equivalent to AUC 0.55 / 0.65 / 0.80)."
)

FEATURE_SCORE_DEFINITIONS = {
    "numeric": "two-sample Kolmogorov-Smirnov statistic (0..1)",
    "categorical": "total variation distance between category distributions (0..1)",
    "missingness": "absolute difference in missing-value rate (0..1)",
    "embedding": "sqrt(max(MMD^2,0)/2) with RBF kernel (median heuristic), 0..1",
}

FEATURE_SEVERITY_NOTE = ("feature severity: detected requires BH-adjusted p < 0.05 and score >= 0.10; "
                         "low [0.10,0.25), moderate [0.25,0.50), high >= 0.50")

LEVELS = ["none", "mild", "moderate", "severe"]

LEVEL_TO_SEVERITY = {"none": "none", "mild": "low", "moderate": "moderate", "severe": "high"}   # labels of how an experiment was BUILT

REF_COLOR, PROD_COLOR = "#1f77b4", "#d95f02"          # one convention for every plot: reference = blue, production = orange

DRIFT_TYPE_CATALOG = {
    "text": ["vocabulary_drift", "semantic_drift", "topic_drift", "sentiment_drift", "text_length_drift", "language_drift",
             "structural_drift", "embedding_drift"],
    "vision": ["brightness_drift", "contrast_drift", "color_drift", "resolution_drift", "blur_drift", "noise_drift",
               "background_drift", "object_appearance_drift", "class_distribution_drift", "embedding_drift"],
    "tabular": ["numerical_feature_drift", "categorical_feature_drift", "missing_value_drift", "new_category_drift", "outlier_drift",
                "correlation_drift", "covariate_drift", "schema_drift", "feature_interaction_drift"],
    "timeseries": ["mean_drift", "variance_drift", "trend_drift", "seasonality_drift", "frequency_drift", "autocorrelation_drift",
                   "spike_anomaly_drift", "temporal_pattern_drift"],
    "audio": ["volume_energy_drift", "frequency_drift", "spectral_drift", "background_noise_drift", "speech_rate_drift",
              "speaker_drift", "language_accent_drift", "audio_quality_drift", "embedding_drift"]}

CONCEPT_DRIFT_REASON = ("Concept drift (a change in the input->target relationship) is NOT evaluated: it needs labelled target outcomes "
                        "for both periods and a test of that relationship. This notebook measures input-side drift only.")

DEFAULT_TYPE_BY_FTYPE = {"numeric": "numerical_feature_drift", "categorical": "categorical_feature_drift",
                         "missingness": "missing_value_drift", "embedding": "embedding_drift"}

def severity_from_score(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]: return "high"
    if score >= thresholds["moderate"]: return "moderate"
    if score >= thresholds["low"]: return "low"
    return "none"

def to_jsonable(obj, path="$"):
    """Convert numpy/pandas/Path objects to JSON types. Non-finite floats become null and are reported."""
    issues = []
    def rec(o, p):
        if o is None or isinstance(o, (bool, str)): return o
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, int): return o
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, (float, np.floating)):
            f = float(o)
            if not math.isfinite(f):
                issues.append(p); return None
            return f
        if isinstance(o, np.ndarray): return rec(o.tolist(), p)
        if isinstance(o, dict): return {str(k): rec(v, f"{p}.{k}") for k, v in o.items()}
        if isinstance(o, (list, tuple, set)): return [rec(v, f"{p}[{i}]") for i, v in enumerate(o)]
        if isinstance(o, Path): return str(o)
        if isinstance(o, (dt.datetime, dt.date)): return o.isoformat()
        return str(o)
    return rec(obj, path), issues

_NUM_OR_NULL = {"type": ["number", "null"]}

_P_OR_NULL = {"type": ["number", "null"], "minimum": 0, "maximum": 1}

RECORD_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object", "additionalProperties": False,
    "required": ["schema_version", "experiment_id", "dataset_type", "reference_dataset", "production_dataset",
                 "drift_detected", "drift_score", "drift_score_definition", "drift_severity", "model_version",
                 "comparison_summary", "metrics", "feature_drift", "introduced_drift", "detected_drift", "ground_truth_severity",
                 "experiment_metadata", "visualizations", "warnings"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "experiment_id": {"type": "string", "minLength": 1},
        "dataset_type": {"enum": MODALITIES},
        "reference_dataset": {"type": "string", "minLength": 1},
        "production_dataset": {"type": "string", "minLength": 1},
        "drift_detected": {"type": "boolean"},
        "drift_score": {"type": "number", "minimum": 0, "maximum": 1},
        "drift_score_definition": {"type": "string", "minLength": 20},
        "drift_severity": {"enum": SEVERITY_ORDER},
        "model_version": {"type": "string"},
        "comparison_summary": {"type": "object", "required": ["reference_samples", "production_samples", "sample_unit"],
                               "properties": {"reference_samples": {"type": "integer", "minimum": 0},
                                              "production_samples": {"type": "integer", "minimum": 0},
                                              "sample_unit": {"type": "string"}}},
        "metrics": {"type": "object", "additionalProperties": _NUM_OR_NULL,
                    "required": ["domain_classifier_auc", "domain_classifier_accuracy", "domain_classifier_precision",
                                 "domain_classifier_recall", "domain_classifier_f1", "mmd_score"]},
        "feature_drift": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["drift_type", "feature", "feature_type", "drift_detected", "drift_score", "score_definition", "severity",
                         "p_value", "metrics"],
            "properties": {"drift_type": {"type": "string"}, "feature": {"type": "string"}, "feature_type": {"type": "string"},
                           "drift_detected": {"type": "boolean"},
                           "drift_score": {"type": "number", "minimum": 0, "maximum": 1},
                           "score_definition": {"type": "string"}, "severity": {"enum": SEVERITY_ORDER},
                           "p_value": _P_OR_NULL, "metrics": {"type": "object", "additionalProperties": _NUM_OR_NULL}}}},
        # ground truth of the CONTROLLED experiment (what was actually changed) - empty for user data / uncontrolled comparisons
        "introduced_drift": {"type": "array", "items": {
            "type": "object", "required": ["drift_type", "level", "augmentations", "level_values", "parameters"],
            "properties": {"drift_type": {"type": "string"}, "level": {"enum": LEVELS},
                           "augmentations": {"type": "array", "items": {"type": "string"}},
                           "level_values": {"type": "object"}, "parameters": {"type": "object"}}}},
        # what the detector found (aggregated from feature_drift, one row per detected drift type)
        "detected_drift": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["drift_type", "drift_score", "severity", "p_value", "top_feature", "n_features_detected"],
            "properties": {"drift_type": {"type": "string"}, "drift_score": {"type": "number", "minimum": 0, "maximum": 1},
                           "severity": {"enum": SEVERITY_ORDER}, "p_value": _P_OR_NULL, "top_feature": {"type": "string"},
                           "n_features_detected": {"type": "integer", "minimum": 1}}}},
        "ground_truth_severity": {"enum": SEVERITY_ORDER + ["unknown"]},
        "experiment_metadata": {"type": "object",
            "required": ["experiment_type", "drift_type", "drift_configuration", "random_seed", "ground_truth_known",
                         "drift_types_evaluated", "drift_types_not_evaluated", "drift_type_methods"],
            "properties": {"experiment_type": {"type": "string"}, "drift_type": {"type": "string"}, "drift_configuration": {"type": "object"},
                           "random_seed": {"type": "integer"}, "ground_truth_known": {"type": "boolean"},
                           "drift_types_evaluated": {"type": "array", "items": {"type": "string"}},
                           "drift_types_not_evaluated": {"type": "array", "items": {
                               "type": "object", "required": ["drift_type", "reason"]}},
                           "drift_type_methods": {"type": "object"}}},
        # user-facing figures are NEVER part of the record (kept only to preserve the schema-1.0 key list)
        "visualizations": {"type": "array", "maxItems": 0},
        "warnings": {"type": "array", "items": {"type": "string"}},
    },
}

_RECORD_VALIDATOR = jsonschema.Draft7Validator(RECORD_SCHEMA) if jsonschema is not None else None

def validate_record(rec: dict, expect_modality: str = None):
    """Schema + semantic validation of one standardized record. Raises ValueError listing every problem."""
    errs = [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in _RECORD_VALIDATOR.iter_errors(rec)] if _RECORD_VALIDATOR is not None else []
    if not errs:
        mod = rec["dataset_type"]; cat = set(DRIFT_TYPE_CATALOG[mod]); em = rec["experiment_metadata"]
        if expect_modality and mod != expect_modality:
            errs.append(f"dataset_type is {mod!r}, expected {expect_modality!r}")
        if rec["drift_detected"] != (rec["drift_severity"] != "none"):
            errs.append("drift_detected is inconsistent with drift_severity")
        if rec["drift_severity"] != "none" and severity_from_score(rec["drift_score"], DRIFT_SCORE_THRESHOLDS) != rec["drift_severity"]:
            errs.append("drift_severity does not match the documented thresholds for drift_score")
        ftypes = {f["drift_type"] for f in rec["feature_drift"]}
        bad = ftypes - cat
        if bad: errs.append(f"feature_drift has drift types outside the {mod} catalog: {sorted(bad)}")
        det = {f["drift_type"] for f in rec["feature_drift"] if f["drift_detected"]}
        if det != {d["drift_type"] for d in rec["detected_drift"]}: errs.append("detected_drift is inconsistent with feature_drift")
        if sorted(ftypes) != sorted(em["drift_types_evaluated"]): errs.append("drift_types_evaluated is inconsistent with feature_drift")
        ne = {d["drift_type"] for d in em["drift_types_not_evaluated"]}
        if ne & ftypes: errs.append("a drift type is listed both as evaluated and not evaluated")
        if bad_i := {d["drift_type"] for d in rec["introduced_drift"]} - cat: errs.append(f"introduced_drift has unknown types {sorted(bad_i)}")
        known, gts = em["ground_truth_known"], rec["ground_truth_severity"]
        if not known and (rec["introduced_drift"] or gts != "unknown"): errs.append("ground truth fields set although ground_truth_known is false")
        if known and (gts == "unknown" or (gts == "none") != (not rec["introduced_drift"])):
            errs.append("ground_truth_severity is inconsistent with introduced_drift")
        try: json.dumps(rec, allow_nan=False)
        except ValueError as e: errs.append(f"non-finite number: {e}")
    if errs:
        raise ValueError("Invalid drift record:\n  - " + "\n  - ".join(errs))
    return True

class DatasetValidationError(Exception):
    """Raised when user data cannot be compared. `.issues` lists every problem found."""
    def __init__(self, issues, context=""):
        self.issues = [issues] if isinstance(issues, str) else list(issues)
        self.context = context
        super().__init__(self.format())
    def format(self):
        head = "Dataset validation failed" + (f" ({self.context})" if self.context else "") + ":"
        return head + "\n" + "\n".join(f"  ✗ {i}" for i in self.issues)

class Validation:
    def __init__(self): self.errors, self.warnings = [], []
    def error(self, msg): self.errors.append(msg)
    def warn(self, msg): self.warnings.append(msg)
    def raise_if_errors(self, context=""):
        if self.errors: raise DatasetValidationError(self.errors, context)

def stable_hash(*parts, n=12) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:n]

def hash_int(b: bytes) -> int:
    return int(hashlib.sha1(b).hexdigest()[:12], 16)

def env_info():
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "pandas": pd.__version__, "device": str(DEVICE),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def _finite(x):
    x = np.asarray(x, dtype=float).ravel()
    return x[np.isfinite(x)]

def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float); n = len(p)
    if n == 0: return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[order] = np.clip(ranked, 0, 1)
    return out

def psi_from_probs(p, q, eps=1e-4):
    p = np.clip(np.asarray(p, float), eps, None); q = np.clip(np.asarray(q, float), eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((p - q) * np.log(p / q)))

def psi_numeric(ref, prod, n_bins=10):
    """Population Stability Index with reference-quantile bins."""
    r, p = _finite(ref), _finite(prod)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        c = float(r[0]); edges = np.array([c - 1e-9, c + 1e-9])
    inner = edges[1:-1] if len(edges) > 2 else edges
    nb = len(inner) + 1
    cr = np.bincount(np.searchsorted(inner, r, side="right"), minlength=nb) / len(r)
    cp = np.bincount(np.searchsorted(inner, p, side="right"), minlength=nb) / len(p)
    return psi_from_probs(cr, cp)

def js_divergence(p, q):
    """Jensen-Shannon divergence, base 2 (0..1)."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return float(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m)))

def _entry(name, ftype, score, pvalue, metrics, drift_type=None, definition=None, thresholds=None):
    """One feature-level result. pvalue=None marks a deterministic comparison (no hypothesis test)."""
    score = float(np.clip(score if np.isfinite(score) else 0.0, 0.0, 1.0))
    return {"drift_type": drift_type or DEFAULT_TYPE_BY_FTYPE[ftype], "feature": str(name), "feature_type": ftype,
            "drift_detected": False, "drift_score": score,
            "score_definition": definition or FEATURE_SCORE_DEFINITIONS[ftype], "severity": "none", "p_value": None,
            "metrics": {k: (float(v) if v is not None and np.isfinite(v) else None) for k, v in metrics.items()},
            "_p": None if pvalue is None else float(pvalue if np.isfinite(pvalue) else 1.0),
            "_thr": thresholds or FEATURE_SCORE_THRESHOLDS}

def two_proportion_p(k1, n1, k2, n2):
    """Two-sided z-test for equal proportions."""
    if n1 < 1 or n2 < 1: return 1.0
    pool = (k1 + k2) / (n1 + n2); se = math.sqrt(max(pool * (1 - pool) * (1 / n1 + 1 / n2), 1e-18))
    return float(2 * (1 - st.norm.cdf(abs((k2 / n2 - k1 / n1) / se))))

def permutation_test(stat_fn, n_a, n_b, seed, n_perm=200):
    """One-sided permutation test. stat_fn(idx_a, idx_b) -> scalar, indices address the pooled sample (a first, then b).
    Returns (observed, null_array, p_value)."""
    rng = np.random.default_rng(seed); n = n_a + n_b; idx = np.arange(n)
    obs = float(stat_fn(idx[:n_a], idx[n_a:])); null = np.empty(n_perm)
    for i in range(n_perm):
        q = rng.permutation(n); null[i] = stat_fn(q[:n_a], q[n_a:])
    return obs, null, float((1 + np.sum(null >= obs)) / (1 + n_perm))

def is_clustered(gr, gp, frac=0.9):
    """True when samples share group ids (e.g. windows cut from one series): window-level permutation tests would then be anti-conservative."""
    if gr is None or gp is None: return False
    return (len(np.unique(gr)) + len(np.unique(gp))) < frac * (len(gr) + len(gp))

def cluster_perm_p(stat_fn, gr, gp, seed, n_perm=200):
    """One-sided permutation test that reassigns WHOLE GROUPS between the two sides (group counts per side preserved).
    stat_fn(idx_a, idx_b) addresses the pooled sample (reference first). Returns (observed, null, p)."""
    g = np.concatenate([np.asarray(gr).astype(np.int64), np.asarray(gp).astype(np.int64) + (1 << 55)])   # same id in both files = different cluster
    n_a = len(gr); ug, inv = np.unique(g, return_inverse=True); ng_a = len(np.unique(gr))
    order = np.argsort(inv, kind="stable"); bounds = np.flatnonzero(np.r_[True, inv[order][1:] != inv[order][:-1], True]); members = [order[bounds[i]:bounds[i + 1]] for i in range(len(ug))]
    rng = np.random.default_rng(seed); obs = float(stat_fn(np.arange(n_a), np.arange(n_a, len(g)))); null = []
    for _ in range(n_perm):
        pg = rng.permutation(len(ug)); ia = np.concatenate([members[k] for k in pg[:ng_a]]); ib = np.concatenate([members[k] for k in pg[ng_a:]])
        if len(ia) >= 2 and len(ib) >= 2: null.append(stat_fn(ia, ib))
    null = np.asarray(null if null else [np.inf]); return obs, null, float((1 + np.sum(null >= obs)) / (1 + len(null)))

def _ks_fast(a, b):
    a, b = np.sort(a), np.sort(b); allv = np.concatenate([a, b]); return float(np.abs(np.searchsorted(a, allv, side="right") / len(a) - np.searchsorted(b, allv, side="right") / len(b)).max())

def numeric_feature_result(name, ref, prod, drift_type=None, groups=None):
    """groups=(ref_groups, prod_groups): when samples are clustered, the p-value comes from a group-level permutation of the KS statistic."""
    if groups is not None and is_clustered(*groups):
        ra, pa = np.asarray(ref, float), np.asarray(prod, float); mr, mp = np.isfinite(ra), np.isfinite(pa); e = numeric_feature_result(name, ra[mr], pa[mp], drift_type)
        if mr.sum() >= 5 and mp.sum() >= 5:
            v = np.concatenate([ra[mr], pa[mp]]); _, _, pv = cluster_perm_p(lambda i, j: _ks_fast(v[i], v[j]), np.asarray(groups[0])[mr], np.asarray(groups[1])[mp], hash_int(name.encode()) % 10000, n_perm=CLUSTER_PERMS)
            e["_p"] = pv; e["metrics"]["ks_pvalue_window_level_not_used"] = e["metrics"].get("ks_pvalue"); e["metrics"]["ks_pvalue"] = pv; e["metrics"]["n_groups_ref"] = float(len(np.unique(np.asarray(groups[0])[mr]))); e["metrics"]["n_groups_prod"] = float(len(np.unique(np.asarray(groups[1])[mp])))
        return e
    r, p = _finite(ref), _finite(prod)
    if len(r) < 5 or len(p) < 5:
        return _entry(name, "numeric", 0.0, 1.0, {"n_ref_valid": len(r), "n_prod_valid": len(p)}, drift_type)
    ks = st.ks_2samp(r, p)
    sd = np.std(r) if np.std(r) > 1e-12 else (np.std(p) if np.std(p) > 1e-12 else 1.0)
    w = st.wasserstein_distance(r, p)
    return _entry(name, "numeric", ks.statistic, ks.pvalue, {
        "ks_statistic": ks.statistic, "ks_pvalue": ks.pvalue, "psi": psi_numeric(r, p), "wasserstein_distance": w,
        "wasserstein_normalized": w / sd, "mean_ref": r.mean(), "mean_prod": p.mean(), "std_ref": np.std(r),
        "std_prod": np.std(p), "n_ref_valid": len(r), "n_prod_valid": len(p)}, drift_type)

def categorical_feature_result(name, ref, prod, rare_min=10, drift_type=None):
    r = pd.Series(ref).fillna("__missing__").astype(str); p = pd.Series(prod).fillna("__missing__").astype(str)
    cats = sorted(set(r.unique()) | set(p.unique()))
    cr = r.value_counts().reindex(cats, fill_value=0).values.astype(float)
    cp = p.value_counts().reindex(cats, fill_value=0).values.astype(float)
    pr, pp = cr / cr.sum(), cp / cp.sum()
    tvd = 0.5 * float(np.abs(pr - pp).sum())
    keep = (cr + cp) >= rare_min
    table = np.vstack([np.append(cr[keep], cr[~keep].sum()), np.append(cp[keep], cp[~keep].sum())])
    table = table[:, table.sum(0) > 0]
    pval, chi2 = 1.0, 0.0
    if table.shape[1] >= 2:
        try:
            chi2, pval, _, _ = st.chi2_contingency(table)
        except ValueError:
            pass
    return _entry(name, "categorical", tvd, pval, {
        "total_variation_distance": tvd, "js_divergence": js_divergence(cr, cp), "chi2_statistic": chi2,
        "chi2_pvalue": pval, "psi": psi_from_probs(pr, pp), "n_categories": len(cats),
        "new_category_mass_in_prod": float(pp[cr == 0].sum())}, drift_type)

def missingness_feature_result(name, ref_missing, prod_missing, drift_type=None):
    a, b = np.asarray(ref_missing, bool), np.asarray(prod_missing, bool)
    ra, rb = a.mean(), b.mean()
    pooled = (a.sum() + b.sum()) / (len(a) + len(b))
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / len(a) + 1 / len(b)), 1e-18))
    z = (rb - ra) / se
    return _entry(name, "missingness", abs(rb - ra), 2 * (1 - st.norm.cdf(abs(z))),
                  {"missing_rate_ref": ra, "missing_rate_prod": rb, "z_statistic": z}, drift_type)

def _sqdist(Z):
    s = (Z * Z).sum(1)
    return np.maximum(s[:, None] + s[None, :] - 2 * Z @ Z.T, 0.0)

def embedding_two_sample(X, Y, seed, max_n=800, n_perm=200, groups=None):
    """Unbiased RBF-MMD^2 (median heuristic) with permutation p-value + cosine-distance statistics."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    ix, iy = rng.choice(len(X), min(len(X), max_n), replace=False), rng.choice(len(Y), min(len(Y), max_n), replace=False)
    X, Y = X[ix], Y[iy]; clus = groups is not None and is_clustered(*groups)
    if clus: gx, gy = np.asarray(groups[0])[ix], np.asarray(groups[1])[iy]
    n, m = len(X), len(Y)
    Z = np.vstack([X, Y]); D2 = _sqdist(Z)
    iu = np.triu_indices(len(Z), 1)
    med = float(np.median(D2[iu])); med = med if med > 1e-12 else 1.0
    K = np.exp(-D2 / med)
    def mmd2(W):
        V = 1.0 - W; nn_, mm_ = W.sum(1), V.sum(1)
        KW = W @ K
        sxx = (KW * W).sum(1); syy = ((V @ K) * V).sum(1); sxy = (KW * V).sum(1)
        return (sxx - nn_) / (nn_ * (nn_ - 1)) + (syy - mm_) / (mm_ * (mm_ - 1)) - 2 * sxy / (nn_ * mm_)
    w0 = np.zeros((1, n + m)); w0[0, :n] = 1.0
    obs = float(mmd2(w0)[0])
    if clus:
        def stat(ia, ib):
            w = np.zeros((1, n + m)); w[0, ia] = 1.0; sel = np.zeros(n + m, bool); sel[ia] = sel[ib] = True; w[0, ~sel] = 0.0
            return float(mmd2(w)[0]) if len(ib) >= 2 else -np.inf
        # complement handled explicitly: V = 1 - W would count unselected rows, so every row is in ia or ib here
        _, null, pval = cluster_perm_p(lambda ia, ib: stat(ia, ib), gx, gy, seed + 11, n_perm=min(n_perm, CLUSTER_PERMS))
    else:
        perms = np.zeros((n_perm, n + m))
        for i in range(n_perm):
            perms[i, rng.permutation(n + m)[:n]] = 1.0
        null = mmd2(perms)
        pval = float((1 + np.sum(null >= obs)) / (1 + n_perm))
    # cosine statistics
    def unit(A): return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    xs, ys = unit(X[:500]), unit(Y[:500])
    cross = 1 - float((xs @ ys.T).mean())
    def within(A):
        S = A @ A.T; k = len(A)
        return 1 - float((S.sum() - np.trace(S)) / max(k * (k - 1), 1))
    wr, wp = within(xs), within(ys)
    cen = 1 - float((unit(X.mean(0, keepdims=True)) @ unit(Y.mean(0, keepdims=True)).T)[0, 0])
    return {"mmd_squared": obs, "mmd_pvalue": pval, "mmd_bandwidth_median_sqdist": med,
            "cosine_distance_cross_mean": cross, "cosine_distance_within_ref_mean": wr,
            "cosine_distance_within_prod_mean": wp, "cosine_distance_excess": cross - 0.5 * (wr + wp),
            "cosine_distance_centroids": cen}

def embedding_feature_results(name, Xr, Xp, seed, n_perm=200, n_pc=3, with_pcs=True, drift_type="embedding_drift", groups=None):
    """Returns (entries, two_sample_stats). One MMD entry + KS entries on the top reference principal components."""
    s = embedding_two_sample(Xr, Xp, seed, n_perm=n_perm, groups=groups)
    entries = [_entry(name, "embedding", math.sqrt(max(s["mmd_squared"], 0.0) / 2), s["mmd_pvalue"],
                      {k: s[k] for k in ("mmd_squared", "mmd_pvalue", "cosine_distance_excess", "cosine_distance_centroids")},
                      drift_type)]
    if with_pcs:
        k = int(min(n_pc, Xr.shape[1], len(Xr) - 1))
        if k >= 1:
            pca = PCA(n_components=k, random_state=seed).fit(Xr)
            Tr, Tp = pca.transform(Xr), pca.transform(Xp)
            for i in range(k):
                e = numeric_feature_result(f"{name}_pc{i + 1}", Tr[:, i], Tp[:, i], drift_type, groups=groups)
                e["metrics"]["explained_variance_ratio_ref"] = float(pca.explained_variance_ratio_[i])
                entries.append(e)
    return entries, s

def finalize_feature_results(feats):
    """Benjamini-Hochberg over every tested feature in the record, then detection + severity with the documented thresholds.
    Entries without a p-value (deterministic comparisons such as schema differences) are detected by score alone."""
    tested = [i for i, f in enumerate(feats) if f["_p"] is not None]
    adj = dict(zip(tested, benjamini_hochberg([feats[i]["_p"] for i in tested]))) if tested else {}
    for i, f in enumerate(feats):
        p, thr = f.pop("_p"), f.pop("_thr"); f["p_value"] = p
        if p is not None:
            f["metrics"]["pvalue_bh_adjusted"] = float(adj[i]); sig = adj[i] < ALPHA
        else:
            sig = True
        det = bool(sig and f["drift_score"] >= thr["low"])
        f["drift_detected"] = det
        f["severity"] = severity_from_score(f["drift_score"], thr) if det else "none"
    return feats

def summarize_detected_types(feats):
    """One row per drift type that has at least one detected feature-level result."""
    out = {}
    for f in feats:
        if not f["drift_detected"]: continue
        d = out.setdefault(f["drift_type"], {"drift_type": f["drift_type"], "drift_score": -1.0, "severity": "none", "p_value": None,
                                             "top_feature": "", "n_features_detected": 0})
        d["n_features_detected"] += 1
        if f["drift_score"] > d["drift_score"]:
            d.update(drift_score=f["drift_score"], severity=f["severity"], p_value=f["p_value"], top_feature=f["feature"])
    return sorted(out.values(), key=lambda d: -d["drift_score"])

@dataclass
class Prepared:
    """Modality-independent container produced by every `prepare_*` function."""
    dataset_id: str
    features: np.ndarray            # (n, d) float32 — what the domain classifier sees
    groups: np.ndarray              # (n,) int — samples sharing a group never straddle train/held-out
    unit: str                       # documents | images | rows | windows | clips
    raw: dict = field(default_factory=dict)       # modality-specific data for statistics
    warnings: list = field(default_factory=list)
    n_dropped: int = 0
    meta: dict = field(default_factory=dict)
    @property
    def n(self): return int(len(self.features))

def concat_prepared(items, dataset_id="pooled"):
    feats = np.vstack([p.features for p in items])
    groups = np.concatenate([p.groups.astype(np.int64) + (i << 50) for i, p in enumerate(items)])
    return Prepared(dataset_id, feats, groups, items[0].unit)

class FeatureCache:
    """In-memory (optionally on-disk) cache: key -> feature vector. Avoids recomputing embeddings."""
    def __init__(self, name):
        self.name, self.store, self.path = name, {}, CACHE_DIR / f"{name}.npz"
        self.hits = self.misses = 0
    def load(self):
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.store.update(dict(zip(z["keys"].tolist(), z["vals"])))
        return self
    def save(self):
        if self.store:
            keys = np.array(list(self.store.keys())); vals = np.stack(list(self.store.values()))
            np.savez_compressed(self.path, keys=keys, vals=vals)
    def extract(self, items, keys, encode_fn, batch_size, desc="features"):
        todo = [i for i, k in enumerate(keys) if k not in self.store]
        self.hits += len(keys) - len(todo); self.misses += len(todo)
        for s in tqdm(range(0, len(todo), batch_size), desc=desc, leave=False, disable=len(todo) <= batch_size):
            idx = todo[s:s + batch_size]
            embs = np.asarray(encode_fn([items[i] for i in idx]), dtype=np.float32)
            for i, e in zip(idx, embs): self.store[keys[i]] = e
        return np.stack([self.store[k] for k in keys]).astype(np.float32)

def safe_extract_zip(zip_path, dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            target = (dest / m).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise DatasetValidationError(f"unsafe path inside zip archive: {m}")
        z.extractall(dest)
    return dest

def split_domains(g_ref, g_prod, paired, test_frac, seed):
    """Group-aware train / held-out split for each domain. Returns (ref_tr, ref_te, prod_tr, prod_te) index arrays."""
    def gsplit(g, s):
        if len(np.unique(g)) < 4:
            raise DatasetValidationError(f"only {len(np.unique(g))} independent groups of samples (e.g. source files/series blocks); "
                                         "at least 4 are required for a leakage-free held-out evaluation.")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=s)
        return next(gss.split(np.zeros(len(g)), groups=g))
    r_tr, r_te = gsplit(g_ref, seed)
    if paired:
        te_groups = np.unique(g_ref[r_te]); mask = np.isin(g_prod, te_groups)
        p_te, p_tr = np.where(mask)[0], np.where(~mask)[0]
    else:
        p_tr, p_te = gsplit(g_prod, seed + 1)
    return r_tr, r_te, p_tr, p_te

HEAD_CONFIG = {"hidden": [128, 64], "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-2, "max_epochs": 60,
               "patience": 8, "batch_size": 256, "val_frac": 0.15, "fixed_epochs_without_val": 25}

def build_head(d, cfg):
    layers, prev = [], d
    for h in cfg["hidden"]:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg["dropout"])]; prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)

def fit_head(X, y, groups, cfg, seed, init_state=None, scaler=None):
    """Train a domain classifier (label 0 = reference, 1 = production). Class-weighted BCE handles imbalance.
    Early stopping uses an internal group-aware validation split taken from the *training* data only."""
    X = np.asarray(X, np.float32); y = np.asarray(y, np.float32)
    if scaler is None:
        mean = X.mean(0); std = X.std(0); std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    else:
        mean, std = scaler
    Xs = ((X - mean) / std).astype(np.float32)
    tr_idx, va_idx = np.arange(len(Xs)), None
    if len(np.unique(groups)) >= 10:
        tr, va = next(GroupShuffleSplit(1, test_size=cfg["val_frac"], random_state=seed).split(Xs, y, groups))
        if len(np.unique(y[tr])) == 2 and len(np.unique(y[va])) == 2 and len(va) >= 10:
            tr_idx, va_idx = tr, va
    torch.manual_seed(seed)
    model = build_head(Xs.shape[1], cfg).to(DEVICE)
    if init_state is not None:
        model.load_state_dict(init_state)
    npos = float(y[tr_idx].sum()); nneg = float(len(tr_idx) - npos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(nneg / max(npos, 1.0), dtype=torch.float32, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xt = torch.tensor(Xs[tr_idx], device=DEVICE); yt = torch.tensor(y[tr_idx], device=DEVICE)
    if va_idx is not None:
        Xv = torch.tensor(Xs[va_idx], device=DEVICE); yv = torch.tensor(y[va_idx], device=DEVICE)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    epochs = cfg["max_epochs"] if va_idx is not None else cfg["fixed_epochs_without_val"]
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt), generator=gen).to(DEVICE); tl = 0.0
        for i in range(0, len(Xt), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad(); loss = loss_fn(model(Xt[b]).squeeze(-1), yt[b]); loss.backward(); opt.step()
            tl += float(loss) * len(b)
        rec = {"epoch": ep + 1, "train_loss": tl / len(Xt)}
        if va_idx is not None:
            model.eval()
            with torch.no_grad(): vl = float(loss_fn(model(Xv).squeeze(-1), yv))
            rec["val_loss"] = vl
            if vl < best - 1e-4:
                best, bad = vl, 0; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]: hist.append(rec); break
        hist.append(rec)
    if best_state is not None: model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "mean": mean.astype(np.float32), "std": std, "history": hist,
            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "used_validation": va_idx is not None}

@torch.no_grad()
def head_predict(model, mean, std, X, bs=4096):
    Xs = torch.tensor(((np.asarray(X, np.float32) - mean) / std).astype(np.float32))
    out = []
    for i in range(0, len(Xs), bs):
        out.append(torch.sigmoid(model(Xs[i:i + bs].to(DEVICE)).squeeze(-1)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

def clf_metrics(y, p, thr=0.5, n_boot=200, seed=0, groups=None):
    y = np.asarray(y).astype(int); p = np.asarray(p, float); pred = (p >= thr).astype(int)
    auc = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed); aucs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: aucs.append(roc_auc_score(y[i], p[i]))
    lo, hi = (np.percentile(aucs, [2.5, 97.5]) if aucs else (auc, auc))
    pval = float(st.mannwhitneyu(p[y == 1], p[y == 0], alternative="greater").pvalue)
    if groups is not None and is_clustered(groups[y == 0], groups[y == 1]):     # clustered samples: permute the domain label of whole groups
        g = np.asarray(groups); ug, inv = np.unique(g, return_inverse=True); lab = np.array([y[inv == k][0] for k in range(len(ug))]); idx = [np.where(inv == k)[0] for k in range(len(ug))]
        rg = np.random.default_rng(seed + 3); null = []
        for _ in range(CLUSTER_PERMS):
            pl = rg.permutation(lab); yy = np.empty(len(y), int)
            for k, ix in enumerate(idx): yy[ix] = pl[k]
            if len(np.unique(yy)) == 2: null.append(roc_auc_score(yy, p))
        if null: pval = float((1 + np.sum(np.asarray(null) >= auc)) / (1 + len(null)))
    return {"auc": auc, "auc_ci95_low": float(lo), "auc_ci95_high": float(hi), "auc_pvalue": pval,
            "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0))}

SEV_COLORS = {"none": "#7f7f7f", "low": "#bcbd22", "moderate": "#ff7f0e", "high": "#d62728"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

FIG_SPECS = {}   # str(path) -> interactive chart spec (see _figspec.py); read by describe_plots

def save_fig(fig, path, show=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        try: from . import _figspec
        except ImportError: import _figspec
        spec = _figspec.figure_to_spec(fig)
        if spec: FIG_SPECS[str(Path(path).resolve())] = spec
    except Exception: pass
    fig.savefig(path, dpi=85, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)
    return str(path)

def hist_compare(ax, r, p, title, xlabel, bins=30, nr=None, npd=None):
    r, p = _finite(r), _finite(p)
    if len(r) == 0 or len(p) == 0:
        ax.text(.5, .5, "no data", ha="center"); ax.set_title(title); return
    lo, hi = np.percentile(np.concatenate([r, p]), [0.5, 99.5]); hi = hi if hi > lo else lo + 1.0
    bb = np.linspace(lo, hi, bins + 1)
    ax.hist(np.clip(r, lo, hi), bins=bb, alpha=.55, density=True, color=REF_COLOR, label=f"reference (n={len(r)})")
    ax.hist(np.clip(p, lo, hi), bins=bb, alpha=.55, density=True, color=PROD_COLOR, label=f"production (n={len(p)})")
    ax.set_title(title, fontsize=10); ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.legend(fontsize=8)

def bar_compare(ax, labels, rv, pv, title, ylabel, rot=0):
    x = np.arange(len(labels)); w = .4
    ax.bar(x - w / 2, rv, w, color=REF_COLOR, label="reference"); ax.bar(x + w / 2, pv, w, color=PROD_COLOR, label="production")
    ax.set_xticks(x); ax.set_xticklabels([str(l) for l in labels], rotation=rot, ha="right" if rot else "center", fontsize=8)
    ax.set_title(title, fontsize=10); ax.set_ylabel(ylabel); ax.legend(fontsize=8)

def type_scores(rec):
    """Per drift type: best score among its feature-level results, whether any was detected, and the worst severity."""
    out = {}
    for f in rec["feature_drift"]:
        d = out.setdefault(f["drift_type"], {"score": 0.0, "detected": False, "severity": "none"})
        if f["drift_score"] >= d["score"] and (f["drift_detected"] or not d["detected"]): d["score"] = f["drift_score"]
        if f["drift_detected"]:
            d["detected"] = True
            if SEVERITY_ORDER.index(f["severity"]) > SEVERITY_ORDER.index(d["severity"]): d["severity"] = f["severity"]
    return out

def plot_summary(rec, art, ref, prod, path, show=False, seed=0):
    """Generic overview: feature-space projection, held-out classifier scores, score per drift type."""
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True); rng = np.random.default_rng(seed)
    Xr, Xp = ref.features, prod.features
    sr = Xr[rng.choice(len(Xr), min(len(Xr), 600), replace=False)]; sp = Xp[rng.choice(len(Xp), min(len(Xp), 600), replace=False)]
    if sr.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=seed).fit(np.vstack([sr, sp])); a, b = pca.transform(sr), pca.transform(sp)
        ax[0].scatter(a[:, 0], a[:, 1], s=9, alpha=.5, c=REF_COLOR, label="reference"); ax[0].scatter(b[:, 0], b[:, 1], s=9, alpha=.5, c=PROD_COLOR, label="production")
        ax[0].set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% var)"); ax[0].set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}% var)"); ax[0].legend()
    ax[0].set_title("Feature-space projection (PCA fitted on both datasets)", fontsize=10)
    y, pr = np.asarray(art["y"]), np.asarray(art["p"]); bins = np.linspace(0, 1, 26)
    ax[1].hist(pr[y == 0], bins=bins, alpha=.55, density=True, color=REF_COLOR, label="reference (held-out)")
    ax[1].hist(pr[y == 1], bins=bins, alpha=.55, density=True, color=PROD_COLOR, label="production (held-out)")
    ax[1].set_title(f"Held-out domain-classifier scores  (AUC = {rec['metrics']['domain_classifier_auc']:.3f})", fontsize=10)
    ax[1].set_xlabel("classifier score P(production)"); ax[1].set_ylabel("density"); ax[1].legend(fontsize=8)
    ts = type_scores(rec); names = sorted(ts, key=lambda k: ts[k]["score"])
    ax[2].barh(names, [ts[k]["score"] for k in names], color=[SEV_COLORS[ts[k]["severity"]] if ts[k]["detected"] else "#d0d0d0" for k in names])
    ax[2].set_xlim(0, 1); ax[2].set_xlabel("best feature-level drift score (grey = not detected)"); ax[2].set_title("Drift types", fontsize=10)
    em = rec["experiment_metadata"]
    fig.suptitle(f"{rec['experiment_id']} | {rec['reference_dataset']}  (reference)  vs  {rec['production_dataset']}  (production) | "
                 f"detected={rec['drift_detected']}  severity={rec['drift_severity']}  score={rec['drift_score']:.2f}"
                 + (f" | built as: {rec['ground_truth_severity']}" if em.get("ground_truth_known") else ""), fontsize=10)
    return save_fig(fig, path, show)

def summarize_record(rec, top=4):
    m = rec["metrics"]; em = rec["experiment_metadata"]
    print(f"[{rec['dataset_type']}] {rec['reference_dataset']}  vs  {rec['production_dataset']}")
    print(f"  overall (domain classifier): detected={rec['drift_detected']} severity={rec['drift_severity']} drift_score={rec['drift_score']:.3f} "
          f"AUC={m['domain_classifier_auc']:.3f} (reference-vs-reference AUC={m.get('null_domain_classifier_auc')})")
    if em.get("ground_truth_known"):
        print(f"  ground truth: severity={rec['ground_truth_severity']} introduced={[d['drift_type'] for d in rec['introduced_drift']]}")
    print("  drift types DETECTED:", [(d["drift_type"], d["severity"], round(d["drift_score"], 2)) for d in rec["detected_drift"]] or "none")
    print("  evaluated but not detected:", sorted(set(em["drift_types_evaluated"]) - {d["drift_type"] for d in rec["detected_drift"]}))
    print("  not evaluated:", [d["drift_type"] for d in em["drift_types_not_evaluated"]])
    for w in rec["warnings"]: print("  ⚠", w)

class DriftDetector:
    """Frozen feature extractor + domain-classifier head.
    * `fit_head_on_pool` trains the head on labelled reference-vs-shifted-production samples (training stage).
    * `compare` runs the inference pipeline on any two prepared datasets and returns the standardized record."""
    def __init__(self, modality, encoder_info, feature_dim, embedding_feature_name, head_cfg=None,
                 preprocessing=None, schema_signature=None, version=MODEL_VERSION, embedding_drift_type="embedding_drift"):
        self.modality, self.encoder_info, self.feature_dim = modality, dict(encoder_info), int(feature_dim)
        self.embedding_feature_name = embedding_feature_name
        self.head_cfg = dict(head_cfg or HEAD_CONFIG); self.preprocessing = dict(preprocessing or {})
        self.schema_signature, self.version = schema_signature, version
        self.embedding_drift_type, self.last_artifacts = embedding_drift_type, None
        self.head_state, self.scaler, self.training_report = None, None, {}
        self.created_at = dt.datetime.now(dt.timezone.utc).isoformat()

    # ---- training stage ----
    def fit_head_on_pool(self, ref: Prepared, prod: Prepared, seed):
        X = np.vstack([ref.features, prod.features]); y = np.r_[np.zeros(ref.n), np.ones(prod.n)]
        g = np.concatenate([ref.groups.astype(np.int64), prod.groups.astype(np.int64) + (1 << 55)])
        res = fit_head(X, y, g, self.head_cfg, seed)
        self.head_state, self.scaler = res["state"], (res["mean"], res["std"])
        self._model = res["model"]
        return res["history"]

    def score_saved_head(self, X):
        """Probabilities from the saved head WITHOUT adaptation (zero-shot)."""
        model = build_head(self.feature_dim, self.head_cfg).to(DEVICE)
        model.load_state_dict(self.head_state); model.eval()
        return head_predict(model, *self.scaler, X)

    # ---- persistence ----
    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.head_state, "scaler_mean": torch.from_numpy(self.scaler[0]),
                    "scaler_std": torch.from_numpy(self.scaler[1])}, d / "domain_head.pt")
        cfg = self.metadata(); cfg["head_config"] = self.head_cfg
        (d / "detector_config.json").write_text(json.dumps(to_jsonable(cfg)[0], indent=2))
        return d

    @classmethod
    def load(cls, directory):
        d = Path(directory); cfg = json.loads((d / "detector_config.json").read_text())
        obj = cls(cfg["modality"], cfg["encoder"], cfg["feature_dim"], cfg["embedding_feature_name"], cfg["head_config"],
                  cfg["preprocessing"], cfg.get("schema_signature"), cfg["model_version"], cfg.get("embedding_drift_type", "embedding_drift"))
        blob = torch.load(d / "domain_head.pt", map_location="cpu", weights_only=True)
        obj.head_state = blob["state_dict"]; obj.scaler = (blob["scaler_mean"].numpy(), blob["scaler_std"].numpy())
        obj.training_report = cfg.get("training_report", {}); obj.created_at = cfg.get("created_at", obj.created_at)
        return obj

    def metadata(self):
        return {"modality": self.modality, "model_version": self.version, "created_at": self.created_at,
                "encoder": self.encoder_info, "feature_dim": self.feature_dim,
                "embedding_feature_name": self.embedding_feature_name, "embedding_drift_type": self.embedding_drift_type, "head_config": self.head_cfg,
                "preprocessing": self.preprocessing, "schema_signature": self.schema_signature,
                "training_report": self.training_report, "environment": env_info()}

    # ---- classifier two-sample test on one pair ----
    def _warm(self, d, schema_signature):
        ok = (self.head_state is not None and self.feature_dim == d and
              (self.schema_signature is None or schema_signature == self.schema_signature))
        return (self.head_state, self.scaler) if ok else (None, None)

    def _c2st(self, Xr, Xp, gr, gp, paired, seed, schema_signature, test_frac):
        r_tr, r_te, p_tr, p_te = split_domains(gr, gp, paired, test_frac, seed)
        if min(len(r_te), len(p_te)) < 10 or min(len(r_tr), len(p_tr)) < 10:
            raise DatasetValidationError(f"too few samples for a held-out evaluation (train ref/prod = {len(r_tr)}/{len(p_tr)}, "
                                         f"held-out ref/prod = {len(r_te)}/{len(p_te)}); provide more samples or fewer duplicates.")
        X = np.vstack([Xr[r_tr], Xp[p_tr]]); y = np.r_[np.zeros(len(r_tr)), np.ones(len(p_tr))]
        g = np.concatenate([gr[r_tr].astype(np.int64), (gp[p_tr].astype(np.int64) + (0 if paired else (1 << 55)))])
        init, scaler = self._warm(Xr.shape[1], schema_signature)
        fit = fit_head(X, y, g, self.head_cfg, seed, init_state=init, scaler=scaler)
        Xte = np.vstack([Xr[r_te], Xp[p_te]]); yte = np.r_[np.zeros(len(r_te)), np.ones(len(p_te))]
        pte = head_predict(fit["model"], fit["mean"], fit["std"], Xte)
        hg = None if paired else np.r_[gr[r_te].astype(np.int64), gp[p_te].astype(np.int64) + (1 << 55)]
        out = {"metrics": clf_metrics(yte, pte, seed=seed, groups=hg), "y": yte, "p": pte, "warm": init is not None,
               "epochs": len(fit["history"]), "n_train": (len(r_tr), len(p_tr)), "n_test": (len(r_te), len(p_te)),
               "zero_shot_auc": None}
        if init is not None:
            z = self.score_saved_head(Xte)
            out["zero_shot_auc"] = float(roc_auc_score(yte, z))
        return out

    def _null_run(self, Xr, gr, n_prod, seed, schema_signature, test_frac):
        """Reference-vs-reference noise floor: same pipeline on a random group-wise split of the reference."""
        n_pp = int(min(n_prod, len(Xr) // 2))
        if n_pp < MIN_SAMPLES or len(Xr) - n_pp < MIN_SAMPLES: return None
        rng = np.random.default_rng(seed + 777); ug = rng.permutation(np.unique(gr)); pick, cnt = set(), 0
        sizes = pd.Series(gr).value_counts()
        for u in ug:
            if cnt >= n_pp: break
            pick.add(u); cnt += int(sizes[u])
        mask = np.isin(gr, list(pick))
        if mask.sum() < MIN_SAMPLES or (~mask).sum() < MIN_SAMPLES: return None
        try:
            return self._c2st(Xr[~mask], Xr[mask], gr[~mask], gr[mask], False, seed + 5, schema_signature, test_frac)
        except DatasetValidationError:
            return None

    # ---- full comparison -> standardized record ----
    def compare(self, ref: Prepared, prod: Prepared, stats_fn=None, *, seed=SEED, paired=False, experiment_id=None,
                experiment_metadata=None, ground_truth=None, n_perm=200, test_frac=0.3, schema_signature=None,
                with_pcs=True, extra_warnings=None):
        """Inference pipeline. Returns ONLY numerical/structured findings (no figures). Arrays needed for user-facing plots are kept
        in `self.last_artifacts` (never serialised)."""
        t0 = time.time(); v = Validation()
        if schema_signature is None: schema_signature = ref.meta.get("schema_signature")
        if ref.features.ndim != 2 or ref.features.shape[1] != prod.features.shape[1]:
            v.error(f"feature dimensions differ: reference {ref.features.shape} vs production {prod.features.shape}")
        for role, p in (("reference", ref), ("production", prod)):
            if p.n < MIN_SAMPLES: v.error(f"{role} dataset has only {p.n} valid {p.unit}; at least {MIN_SAMPLES} are required.")
            elif not np.isfinite(p.features).all(): v.error(f"{role} features contain NaN/inf (feature extraction failed for some samples).")
        if paired and ref.n != prod.n: v.error("paired comparison requires the same number of samples in both datasets.")
        v.raise_if_errors("comparison inputs")
        warns = list(ref.warnings) + list(prod.warnings) + list(extra_warnings or [])
        for role, p in (("reference", ref), ("production", prod)):
            if p.n < LOW_POWER_N: warns.append(f"Low statistical power: {role} has only {p.n} {p.unit} (< {LOW_POWER_N}); small drifts may be missed.")
        ratio = max(ref.n, prod.n) / min(ref.n, prod.n)
        if ratio > 3:
            warns.append(f"Sample-count imbalance ({ratio:.1f}x): class-weighted loss is used and AUC is imbalance-robust, "
                         "but accuracy/precision/recall at threshold 0.5 reflect balanced class weighting.")
        main = self._c2st(ref.features, prod.features, ref.groups, prod.groups, paired, seed, schema_signature, test_frac)
        null = None if paired else self._null_run(ref.features, ref.groups, prod.n, seed, schema_signature, test_frac)
        if null is None: warns.append("Reference-vs-reference noise floor could not be computed (too few reference samples/groups).")
        cm = main["metrics"]; auc = cm["auc"]
        drift_score = float(np.clip(max(0.0, 2 * auc - 1), 0, 1))
        detected = bool(cm["auc_pvalue"] < ALPHA and drift_score >= DRIFT_SCORE_THRESHOLDS["low"])
        severity = severity_from_score(drift_score, DRIFT_SCORE_THRESHOLDS) if detected else "none"
        # ---- feature-level results, one or more per drift type ----
        edt = self.embedding_drift_type
        feats, extra_metrics, so = [], {}, {}
        emb_entries, ts = embedding_feature_results(self.embedding_feature_name, ref.features, prod.features, seed, n_perm=n_perm,
                                                    with_pcs=with_pcs, drift_type=edt, groups=None if paired else (ref.groups, prod.groups))
        feats += emb_entries
        feats.append(_entry("domain_classifier_heldout", "classifier", drift_score, cm["auc_pvalue"],
                            {"auc": auc, "auc_ci95_low": cm["auc_ci95_low"], "auc_ci95_high": cm["auc_ci95_high"]}, drift_type=edt,
                            definition="max(0, 2*AUC-1) of the held-out domain classifier (severity uses the top-level drift_score thresholds)",
                            thresholds=DRIFT_SCORE_THRESHOLDS))
        methods = {edt: f"RBF-MMD (permutation p-value) + cosine statistics + KS on top principal components of '{self.embedding_feature_name}', "
                        "and the held-out domain classifier"}
        not_eval = {}
        if stats_fn is not None:
            so = stats_fn(ref, prod, seed) or {}
            feats += so.get("features", []); extra_metrics = so.get("metrics", {}); warns += so.get("warnings", [])
            methods.update(so.get("methods", {})); not_eval = {d["drift_type"]: d["reason"] for d in so.get("not_evaluated", [])}
        feats = finalize_feature_results(feats)
        detected_types = summarize_detected_types(feats)
        evaluated = sorted({f["drift_type"] for f in feats})
        not_evaluated = [{"drift_type": t, "reason": not_eval.get(t, "no feature-level result was produced for this drift type")}
                         for t in DRIFT_TYPE_CATALOG[self.modality] if t not in evaluated]
        not_evaluated.append({"drift_type": "concept_drift", "reason": CONCEPT_DRIFT_REASON})
        if len(not_evaluated) > 1:
            warns.append("Drift types not evaluated for this comparison: " + ", ".join(d["drift_type"] for d in not_evaluated[:-1]) + " (reasons in experiment_metadata).")
        if null is not None and null["metrics"]["auc"] > 0.60:
            warns.append(f"Noise-floor AUC (reference vs reference) is {null['metrics']['auc']:.2f}: the reference is internally heterogeneous "
                         "or small; interpret drift_score with care.")
        if (ts["mmd_pvalue"] < 0.01 and not detected) or (detected and ts["mmd_pvalue"] > 0.2):
            warns.append("Domain classifier and MMD test disagree; inspect feature_drift before acting on the result.")
        if detected_types and not detected:
            warns.append("Feature-level tests flag " + ", ".join(d["drift_type"] for d in detected_types) +
                         " while the domain classifier does not (overall drift_detected=false): small or narrow shifts; review feature_drift.")
        if main["zero_shot_auc"] is None and self.head_state is not None:
            warns.append("Saved head weights could not be reused (feature space differs from training); a fresh head with the saved "
                         "architecture/hyper-parameters was fitted on this pair.")
        metrics = {
            "domain_classifier_auc": auc, "domain_classifier_auc_ci95_low": cm["auc_ci95_low"],
            "domain_classifier_auc_ci95_high": cm["auc_ci95_high"], "domain_classifier_auc_pvalue": cm["auc_pvalue"],
            "domain_classifier_accuracy": cm["accuracy"], "domain_classifier_balanced_accuracy": cm["balanced_accuracy"],
            "domain_classifier_precision": cm["precision"], "domain_classifier_recall": cm["recall"], "domain_classifier_f1": cm["f1"],
            "null_domain_classifier_auc": None if null is None else null["metrics"]["auc"],
            "saved_head_zero_shot_auc": main["zero_shot_auc"],
            "mmd_score": ts["mmd_squared"], "mmd_pvalue": ts["mmd_pvalue"],
            "cosine_distance_excess": ts["cosine_distance_excess"], "cosine_distance_centroids": ts["cosine_distance_centroids"],
        }
        metrics.update(extra_metrics)
        gt = {"introduced_drift": [], "ground_truth_severity": "unknown", "ground_truth_known": False, "expected_secondary_drift": []}
        gt.update(ground_truth or {})
        n_det = int(sum(f["drift_detected"] for f in feats))
        exp_id = experiment_id or f"{self.modality}-{stable_hash(ref.dataset_id, prod.dataset_id, seed, time.time())}"
        rec = {
            "schema_version": SCHEMA_VERSION, "experiment_id": exp_id, "dataset_type": self.modality,
            "reference_dataset": ref.dataset_id, "production_dataset": prod.dataset_id,
            "drift_detected": detected, "drift_score": drift_score, "drift_score_definition": DRIFT_SCORE_DEFINITION,
            "drift_severity": severity, "model_version": self.version,
            "comparison_summary": {
                "reference_samples": ref.n, "production_samples": prod.n, "sample_unit": ref.unit,
                "reference_samples_dropped_invalid": int(ref.n_dropped), "production_samples_dropped_invalid": int(prod.n_dropped),
                "classifier_train_samples_reference": int(main["n_train"][0]), "classifier_train_samples_production": int(main["n_train"][1]),
                "classifier_heldout_samples_reference": int(main["n_test"][0]), "classifier_heldout_samples_production": int(main["n_test"][1]),
                "n_features_tested": len(feats), "n_features_drifted": n_det, "n_drift_types_detected": len(detected_types)},
            "metrics": metrics, "feature_drift": feats,
            "introduced_drift": gt["introduced_drift"], "detected_drift": detected_types, "ground_truth_severity": gt["ground_truth_severity"],
            "experiment_metadata": {}, "visualizations": [], "warnings": warns}
        em = {"experiment_type": "user_comparison", "drift_type": "unknown", "drift_configuration": {}, "random_seed": int(seed)}
        em.update(experiment_metadata or {})
        em["random_seed"] = int(em["random_seed"])
        em.update({"ground_truth_known": bool(gt["ground_truth_known"]), "expected_secondary_drift": list(gt["expected_secondary_drift"]),
                   "drift_types_evaluated": evaluated, "drift_types_not_evaluated": not_evaluated, "drift_type_methods": methods})
        em["detector"] = {"name": f"{self.modality}_domain_classifier", "encoder": self.encoder_info.get("name"), "model_version": self.version}
        em["inference_details"] = {
            "warm_started_from_saved_head": bool(main["warm"]), "paired_comparison": bool(paired), "heldout_fraction": test_frac,
            "classifier_epochs_run": int(main["epochs"]), "severity_thresholds_drift_score": DRIFT_SCORE_THRESHOLDS,
            "severity_thresholds_feature_score": FEATURE_SCORE_THRESHOLDS, "feature_severity_note": FEATURE_SEVERITY_NOTE,
            "alpha": ALPHA, "mmd_permutations": n_perm, "runtime_seconds": round(time.time() - t0, 2)}
        rec["experiment_metadata"] = em
        self.last_artifacts = {"y": main["y"], "p": main["p"], "viz": so.get("viz", {})}
        clean, issues = to_jsonable(rec)
        if issues: clean["warnings"].append(f"Non-finite values were replaced by null at: {', '.join(issues[:5])}")
        validate_record(clean, self.modality)
        return clean

# ------------------------------------------------------------------------------------------------
# Backend adapters (hand-written): file discovery, plots, conversion to the integration-guide contract
# ------------------------------------------------------------------------------------------------
DRIFT_LOCK = threading.RLock()          # detectors keep per-call state; one comparison at a time per process
TABLE_EXTS = {".csv", ".tsv", ".parquet", ".json", ".jsonl", ".xlsx", ".xls"}
SEVERITY_TO_UI = {"none": "none", "low": "low", "moderate": "medium", "high": "high"}

def max_samples(default):
    try: return max(MIN_SAMPLES, int(os.environ.get("DRIFT_MAX_SAMPLES", default)))
    except ValueError: return default

def find_files(root, exts):
    root = Path(root)
    if root.is_file(): return [root] if root.suffix.lower() in exts else []
    if not root.exists(): raise DatasetValidationError(f"path does not exist: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts and not any(part.startswith(("__MACOSX", ".")) for part in p.relative_to(root).parts))

def read_any_table(path):
    p = Path(path); s = p.suffix.lower()
    if s == ".csv": return pd.read_csv(p)
    if s == ".tsv": return pd.read_csv(p, sep="\t")
    if s == ".parquet": return pd.read_parquet(p)
    if s == ".jsonl": return pd.read_json(p, lines=True)
    if s == ".json": return pd.read_json(p)
    if s in (".xlsx", ".xls"): return pd.read_excel(p)
    raise ValueError(f"unsupported table type {s!r}")

def read_tables(root, role):
    """Read every table file below `root` -> (list of (file, DataFrame), warnings). Unreadable files are reported, not silently skipped."""
    files = find_files(root, TABLE_EXTS)
    if not files: raise DatasetValidationError(f"{role}: no table files ({', '.join(sorted(TABLE_EXTS))}) found in {root}")
    out, bad = [], []
    for f in files:
        try:
            df = read_any_table(f)
            if len(df): out.append((f, df))
        except Exception as e: bad.append(f"{f.name}: {type(e).__name__}: {str(e)[:80]}")
    if not out: raise DatasetValidationError(f"{role}: none of the table files could be read ({'; '.join(bad[:3])})")
    return out, ([f"{role}: {len(bad)} unreadable files were skipped (e.g. {bad[:2]})"] if bad else [])

PLOT_DESCRIPTIONS = {"summary": "Overview: held-out domain-classifier score distribution, drift score by drift type and the detected drift types.",
                     "distributions": "Distributions of the most drifted features, reference (blue) vs production (orange).",
                     "structure": "Structure of the data: missing-value rates and correlation heatmaps, reference vs production.",
                     "embedding": "Two-dimensional projection of the embeddings, reference (blue) vs production (orange).",
                     "examples": "Random example samples from the reference and the production data.",
                     "windows": "Random example windows from the reference and the production series.",
                     "spectrum": "Mean spectrum / frequency content, reference vs production.",
                     "spectrum_timbre": "Mean spectral shape and a projection of clip-mean MFCCs (timbre), reference vs production.",
                     "topics": "Topic and vocabulary comparison, reference vs production.", "images": "Image montages and colour statistics, reference vs production."}
def describe_plots(paths):
    out = []
    for p in paths or []:
        stem = Path(p).stem; key = next((k for k in sorted(PLOT_DESCRIPTIONS, key=len, reverse=True) if stem.endswith("_" + k) or stem == k), None)
        rp = str(Path(p).resolve())
        out.append({"title": (key or stem).replace("_", " ").capitalize() + " (reference vs production)", "path": rp,
                    "description": PLOT_DESCRIPTIONS.get(key, "User-facing figure; reference = blue, production = orange."), "spec": FIG_SPECS.pop(rp, None)})
    return out

def hist_distribution(name, r, p, bins=20, drift_type=None):
    """Binned reference-vs-production proportions of a numeric feature (for the UI's distribution bars)."""
    r, p = np.asarray(r, float), np.asarray(p, float); r, p = r[np.isfinite(r)], p[np.isfinite(p)]
    if len(r) < 5 or len(p) < 5: return None
    lo, hi = np.percentile(np.r_[r, p], [0.5, 99.5]);
    if not hi > lo: return None
    edges = np.linspace(lo, hi, bins + 1); cr, cp = np.histogram(np.clip(r, lo, hi), edges)[0], np.histogram(np.clip(p, lo, hi), edges)[0]
    return {"feature": name, "drift_type": drift_type, "labels": [f"{edges[i]:.3g}" for i in range(bins)], "reference": (cr / cr.sum()).round(5).tolist(), "production": (cp / cp.sum()).round(5).tolist()}

def cat_distribution(name, r, p, top=10, drift_type=None):
    r, p = pd.Series(r).dropna().astype(str), pd.Series(p).dropna().astype(str)
    if len(r) < 5 or len(p) < 5: return None
    cats = list(pd.concat([r, p]).value_counts().index[:top])
    return {"feature": name, "drift_type": drift_type, "labels": cats, "reference": [round(float((r == c).mean()), 5) for c in cats], "production": [round(float((p == c).mean()), 5) for c in cats]}

def to_contract(rec, plots=None, distributions=None, extra_warnings=(), method="", limitations=(), extra_metadata=None, extra_charts=None, extra_fields=None):
    """Standardized notebook record -> dict of INTEGRATION_GUIDE.md section 3 (JSON-serializable, no NaN/Infinity).
    Plots go to `plots` (served to the user); they are not part of the numeric fields the LLM receives."""
    em, cs = rec["experiment_metadata"], rec["comparison_summary"]; rows = []
    for f in rec["feature_drift"]:
        row = {"name": f["feature"], "drift_detected": bool(f["drift_detected"]), "severity": SEVERITY_TO_UI.get(f["severity"], f["severity"]), "score": f["drift_score"]}
        for k, v in f.items():
            if k in ("feature", "drift_detected", "severity", "drift_score", "definition", "metrics"): continue
            if v is None or isinstance(v, (str, int, float, bool)): row[k] = v
        row["metrics"] = dict(f.get("metrics") or {}); rows.append(row)
    rows.sort(key=lambda r: (not r["drift_detected"], -(r["score"] or 0)))
    by_type = {}
    for r in rows: by_type[r.get("drift_type", "?")] = max(by_type.get(r.get("drift_type", "?"), 0.0), float(r["score"] or 0))
    order = sorted(by_type, key=lambda t: -by_type[t])
    metrics = dict(rec["metrics"]); metrics.update({"reference_samples": cs["reference_samples"], "production_samples": cs["production_samples"], "total_features": cs["n_features_tested"],
                                                    "drifted_features": cs["n_features_drifted"], "drift_types_detected": cs["n_drift_types_detected"]})
    out = {"overall": {"drift_detected": rec["drift_detected"], "severity": SEVERITY_TO_UI.get(rec["drift_severity"], rec["drift_severity"]), "score": rec["drift_score"],
                       "score_definition": rec["drift_score_definition"], "domain_classifier_auc": rec["metrics"].get("domain_classifier_auc")},
           "metrics": metrics, "features": rows,
           "charts": [{"title": "Drift score by drift type (max over its features)", "type": "bar", "x": order, "series": {"score": [round(by_type[t], 4) for t in order]}, "y_label": "score (0-1)"}],
           "plots": describe_plots(plots), "warnings": list(dict.fromkeys(list(rec["warnings"]) + [w for w in extra_warnings if w])),
           "metadata": {"method": method, "dataset_type": rec["dataset_type"], "n_reference": cs["reference_samples"], "n_production": cs["production_samples"], "sample_unit": cs["sample_unit"],
                        "drift_types_detected": rec["detected_drift"], "drift_types_evaluated": em["drift_types_evaluated"], "drift_types_not_evaluated": em["drift_types_not_evaluated"],
                        "drift_type_methods": em["drift_type_methods"], "detector": em["detector"], "inference_details": em["inference_details"],
                        "severity_thresholds_note": "overall severity from drift_score = max(0, 2*AUC-1): low >= 0.10, medium (moderate) >= 0.30, high >= 0.60; feature severities use 0.10 / 0.25 / 0.50",
                        "limitations": list(limitations) + ["drift_score is a discriminability score of a held-out domain classifier, NOT a percentage of drifted data.",
                                                            "Concept drift is not evaluated (it needs labelled outcomes)."],
                        "schema_version": rec["schema_version"], "experiment_id": rec["experiment_id"]}}
    if distributions: out["distributions"] = [d for d in distributions if d]
    if extra_charts: out["charts"] += list(extra_charts)
    if extra_fields: out.update(extra_fields)
    if extra_metadata: out["metadata"].update(extra_metadata)
    clean, issues = to_jsonable(out)
    if issues: clean["warnings"].append(f"Non-finite values were replaced by null at: {', '.join(issues[:5])}")
    json.dumps(clean, allow_nan=False)
    return clean

def new_plot_dir(tag):
    d = Path(tempfile.mkdtemp(prefix=f"drift_{tag}_", dir=str(WORK_DIR))); return d

def run_pair(detector, ref_p, prod_p, stats_fn, plot_fn, tag, comparison_meta, extra_warnings=(), seed=SEED, n_perm=500):
    """compare + plots -> (record, plot paths). Plot failures never fail the job (they become warnings)."""
    rec = detector.compare(ref_p, prod_p, stats_fn, seed=seed, n_perm=max(n_perm, 500), extra_warnings=list(extra_warnings), experiment_metadata=comparison_meta)
    paths, warn = [], []
    try: paths = plot_fn(ref_p, prod_p, rec, detector.last_artifacts, new_plot_dir(tag) / tag, False)
    except Exception as e: warn.append(f"Figures could not be generated: {type(e).__name__}: {str(e)[:100]}")
    return rec, paths, warn

def user_meta(modality, config):
    return {"experiment_type": "user_comparison", "drift_type": "unknown", "drift_configuration": config, "random_seed": SEED, "intended_drift_level": "unspecified",
            "comparison_methodology": f"User-supplied reference and production {modality} data; domain-classifier two-sample test + per-drift-type statistics."}
