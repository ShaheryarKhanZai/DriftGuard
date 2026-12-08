"""tabular_drift.py - tabular data drift detection (9 drift types)

Drop-in module for backend/models/drift_models/ (see INTEGRATION_GUIDE.md section 3).

    detect_drift(reference_path: str, production_path: str) -> dict

`reference_path` / `production_path` are the extracted, already validated folders. The result follows the output contract of the guide:
overall / metrics / features / distributions / charts / plots / warnings / metadata (JSON-serializable, no NaN/Infinity). Failures raise an
exception whose message is meant for the user (unreadable data, too few samples, incompatible datasets, missing packages).

The detection code is copied from the Phase 1 notebook (tabular section); the engine is in `_drift_core.py` (place it in the same folder).
Methodology: a domain classifier is trained on reference-vs-production samples and evaluated on HELD-OUT groups (AUC), compared with a
reference-vs-reference noise floor; drift_score = max(0, 2*AUC-1) (a discriminability score, not a percentage of drifted data); per-drift-type
statistical tests (permutations of whole groups where samples are clustered) complement - never replace - the classifier. Concept drift is not
evaluated. Figures are returned as files in `plots` and are never part of the numbers the LLM receives.
"""
import os, sys
try:
    from . import _drift_core as _core
except ImportError:                                   # loaded by file path instead of as part of a package
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _drift_core as _core
globals().update({k: v for k, v in vars(_core).items() if not k.startswith("__")})
import socket


# ----------------------------------------------------------------------------------------------------
# Placeholders that detect_drift() sets before use
# ----------------------------------------------------------------------------------------------------
TAB_ENCODER = None

# ----------------------------------------------------------------------------------------------------
# Definitions copied from the notebook
# ----------------------------------------------------------------------------------------------------

TAB_PERMS = 500

TAB_CFG = {"model": "MLP domain classifier (128-64) on reference-fitted encoded rows", "max_categories": 30, "rare_min_count": 5, "clip_abs_z": 10.0,
           "id_like_unique_ratio": 0.5, "id_like_min_unique": 50, "numeric_string_threshold": 0.95, "max_interaction_columns": 20, "n_bins": 8,
           "max_feature_entries_per_type": 40, "max_rows": 20000,
           "missing_indicators": "one 0/1 missing-indicator column for every encoded column (fixed feature layout)"}

def infer_schema(df, numeric_cols=None, categorical_cols=None, ignore_cols=(), target_col=None):
    """Column kinds: numeric | categorical | excluded (with reason). Overrides win over inference."""
    num, cat, excl, notes = [], [], {}, []
    for c in df.columns:
        s = df[c]; nn = s.dropna()
        if c in ignore_cols: excl[c] = "ignored by user"; continue
        if target_col is not None and c == target_col: excl[c] = "target column (excluded from feature drift)"; continue
        if len(nn) == 0: excl[c] = "all values missing"; continue
        if numeric_cols and c in numeric_cols: num.append(c); continue
        if categorical_cols and c in categorical_cols: cat.append(c); continue
        if pd.api.types.is_datetime64_any_dtype(s): excl[c] = "datetime column (use the time-series section)"; continue
        if pd.api.types.is_bool_dtype(s): cat.append(c); continue
        if pd.api.types.is_numeric_dtype(s): num.append(c); continue
        if s.dtype == object and pd.to_numeric(nn, errors="coerce").notna().mean() >= TAB_CFG["numeric_string_threshold"]:
            num.append(c); notes.append(f"column {c!r} holds numeric strings and was converted to numeric"); continue
        if pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s):
            u = nn.nunique()
            if u > TAB_CFG["id_like_min_unique"] and u / len(nn) > TAB_CFG["id_like_unique_ratio"]: excl[c] = f"identifier-like ({u} unique values in {len(nn)} rows)"
            else: cat.append(c)
            continue
        excl[c] = f"unsupported dtype {s.dtype}"
    return {"numeric": num, "categorical": cat, "excluded": excl, "notes": notes}

def coerce_df(df, schema):
    d = df.copy()
    for c in schema["numeric"]: d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    for c in schema["categorical"]: d[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    return d

class TabDataset:
    """Feature table (+ optional labels). group_ids = hash of the row content (identical rows stay on one side of every split)."""
    def __init__(self, df, labels=None, group_ids=None, name="", source="", warnings=None, n_dropped=0, schema=None, **schema_opts):
        df = df.reset_index(drop=True); self.schema = schema or infer_schema(df, **schema_opts); self.df = coerce_df(df, self.schema)
        self.labels = None if labels is None else np.asarray(labels)
        cols = self.schema["numeric"] + self.schema["categorical"]
        self.group_ids = (pd.util.hash_pandas_object(self.df[cols].astype(str), index=False).values.astype(np.int64) if group_ids is None else np.asarray(group_ids, dtype=np.int64))
        self.name, self.source, self.warnings, self.n_dropped = name, source, list(warnings or []), n_dropped
    def __len__(self): return len(self.df)
    @property
    def columns(self): return self.schema["numeric"] + self.schema["categorical"]
    def subset(self, idx):
        idx = np.asarray(idx, dtype=int)
        return TabDataset(self.df.iloc[idx], None if self.labels is None else self.labels[idx], self.group_ids[idx], self.name, self.source, schema=self.schema)
    def with_df(self, df, schema=None):
        return TabDataset(df, self.labels, self.group_ids, self.name, self.source, schema=schema)

class TabEncoder:
    """Fitted on the REFERENCE only; applied identically to reference and production."""
    def fit(self, df, numeric, categorical, indicator_cols):
        self.numeric, self.categorical, self.indicator_cols = list(numeric), list(categorical), list(indicator_cols); self.stats, self.cats = {}, {}
        for c in self.numeric:
            x = df[c].dropna().astype(float); mu = float(x.mean()) if len(x) else 0.0; sd = float(x.std(ddof=0)) if len(x) else 1.0
            self.stats[c] = (float(x.median()) if len(x) else 0.0, mu, sd if sd > 1e-9 else 1.0)
        for c in self.categorical:
            vc = df[c].dropna().astype(str).value_counts(); vc = vc[vc >= TAB_CFG["rare_min_count"]]
            self.cats[c] = list(vc.index[:TAB_CFG["max_categories"]])
        self.names = [f"{c}" for c in self.numeric] + [f"{c}={v}" for c in self.categorical for v in self.cats[c] + ["__other__"]] + [f"{c}__missing" for c in self.indicator_cols]
        return self
    def transform(self, df):
        cols = []
        for c in self.numeric:
            med, mu, sd = self.stats[c]; x = df[c].astype(float).fillna(med).values; cols.append(np.clip((x - mu) / sd, -TAB_CFG["clip_abs_z"], TAB_CFG["clip_abs_z"]))
        for c in self.categorical:
            v = df[c]; s = v.astype(object).where(v.notna(), None); vals = [None if x is None else str(x) for x in s]
            for k in self.cats[c]: cols.append(np.array([x == k for x in vals], float))
            cols.append(np.array([(x is not None) and (x not in set(self.cats[c])) for x in vals], float))
        for c in self.indicator_cols: cols.append(df[c].isna().values.astype(float))
        return np.stack(cols, 1).astype(np.float32)
    def signature(self):
        return stable_hash(json.dumps([self.numeric, self.categorical, self.indicator_cols, self.cats], sort_keys=True, default=str), n=16)

def discretize_columns(df, numeric, categorical, ref_n, n_bins=None, k_max=10):
    """Integer codes per column; bin edges / category lists come from the first ref_n rows (the reference)."""
    nb = n_bins or TAB_CFG["n_bins"]; codes, names = [], []
    for c in numeric:
        x = df[c].values.astype(float); r = x[:ref_n]; r = r[np.isfinite(r)]
        edges = np.unique(np.quantile(r, np.linspace(0, 1, nb + 1)[1:-1])) if len(r) else np.array([])
        cd = np.searchsorted(edges, np.nan_to_num(x, nan=0.0), side="right"); cd = np.where(np.isfinite(x), cd, nb + 1); codes.append(cd); names.append(c)
    for c in categorical:
        s = df[c]; top = list(s.iloc[:ref_n].dropna().astype(str).value_counts().index[:nb - 1]); m = {v: i for i, v in enumerate(top)}
        codes.append(np.array([nb + 1 if pd.isna(v) else m.get(str(v), nb - 1) for v in s])); names.append(c)
    return np.stack(codes, 1).astype(np.int64), names

def nmi_pairs(C, idx, pairs, K=12):
    """Normalised mutual information MI/sqrt(Hx*Hy) for each column pair over rows idx."""
    n = len(idx); X = C[idx]; out = np.zeros(len(pairs)); H = {}
    def ent(j):
        if j not in H:
            p = np.bincount(X[:, j], minlength=K) / n; p = p[p > 0]; H[j] = float(-(p * np.log(p)).sum())
        return H[j]
    for q, (a, b) in enumerate(pairs):
        j = np.bincount(X[:, a] * K + X[:, b], minlength=K * K).reshape(K, K) / n; px, py = j.sum(1), j.sum(0); nz = j > 0
        mi = float((j[nz] * np.log(j[nz] / (px[:, None] * py[None, :])[nz])).sum()); d = math.sqrt(ent(a) * ent(b)); out[q] = mi / d if d > 1e-9 else 0.0
    return out

def tab_schema_diff(ref_ds, prod_ds):
    rk = {**{c: "numeric" for c in ref_ds.schema["numeric"]}, **{c: "categorical" for c in ref_ds.schema["categorical"]}}
    pk = {**{c: "numeric" for c in prod_ds.schema["numeric"]}, **{c: "categorical" for c in prod_ds.schema["categorical"]}}
    return {"removed": [c for c in rk if c not in pk], "added": [c for c in pk if c not in rk], "type_changed": [c for c in rk if c in pk and rk[c] != pk[c]],
            "num": [c for c in ref_ds.schema["numeric"] if pk.get(c) == "numeric"], "cat": [c for c in ref_ds.schema["categorical"] if pk.get(c) == "categorical"],
            "n_ref_columns": len(rk), "n_prod_columns": len(pk), "n_union": len(set(rk) | set(pk)),
            "prod_excluded": {c: r for c, r in prod_ds.schema["excluded"].items() if c in rk}}

def _tab_prepared(enc, ds, dataset_id, diff, warns, comparable):
    return Prepared(dataset_id, enc.transform(ds.df), ds.group_ids, "rows", raw={"df": ds.df[comparable], "num": enc.numeric, "cat": enc.categorical, "diff": diff},
                    warnings=[f"[{dataset_id}] {w}" for w in ds.warnings] + warns, n_dropped=ds.n_dropped, meta={"schema_signature": enc.signature()})

def tab_prepare_pair(ref_ds, prod_ds, ref_name, prod_name):
    diff = tab_schema_diff(ref_ds, prod_ds); num, cat = diff["num"], diff["cat"]; warns = []
    if len(num) + len(cat) < 2:
        raise DatasetValidationError([f"fewer than 2 comparable columns (same name and same kind in both datasets): reference columns {ref_ds.columns[:12]}..., production columns {prod_ds.columns[:12]}...",
                                      "use column_map={'production_name': 'reference_name'} to align renamed columns, or ignore_cols/numeric_cols/categorical_cols to fix column kinds"])
    n_diff = len(diff["removed"]) + len(diff["added"]) + len(diff["type_changed"])
    if n_diff:
        warns.append(f"Schema differs ({len(diff['removed'])} removed, {len(diff['added'])} added, {len(diff['type_changed'])} type-changed columns): feature comparisons use the {len(num) + len(cat)} comparable columns; see schema_drift.")
    for c, r in diff["prod_excluded"].items(): warns.append(f"production column {c!r} is unusable ({r}).")
    if TAB_ENCODER is not None and set(num) == set(TAB_ENCODER.numeric) and set(cat) == set(TAB_ENCODER.categorical): enc = TAB_ENCODER           # saved preprocessing
    else:
        enc = TabEncoder().fit(ref_ds.df, num, cat, num + cat)
        if TAB_ENCODER is not None: warns.append("Columns differ from the training schema: an encoder was fitted on this reference and the saved head is not reused.")
    comparable = enc.numeric + enc.categorical
    return _tab_prepared(enc, ref_ds, ref_name, diff, warns, comparable), _tab_prepared(enc, prod_ds, prod_name, diff, [], comparable)

def _cap(entries, label, metrics):
    metrics[f"tabular_{label}_columns_evaluated"] = float(len(entries)); return sorted(entries, key=lambda e: -e["drift_score"])[:TAB_CFG["max_feature_entries_per_type"]]

def _halves(n, seed):
    perm = np.random.default_rng(seed).permutation(n); return perm[:n // 2], perm[n // 2:]

def _pair_entries(kind, names, obs, null, pairs, extra, drift_type, defin, top=5):
    out = []
    for k in np.argsort(-obs)[:top]:
        a, b = pairs[k]; pv = float((1 + np.sum(null[:, k] >= obs[k])) / (1 + len(null)))
        out.append(_entry(f"{kind}:{names[a]}~{names[b]}", kind + "_pair", obs[k], pv, extra(k), drift_type, defin))
    return out

def tab_stats(ref, prod, seed):
    """One detector per tabular drift type. Returns feature-level results + numeric metrics + arrays for user-facing plots."""
    R, P = ref.raw["df"], prod.raw["df"]; num, cat, diff = ref.raw["num"], ref.raw["cat"], ref.raw["diff"]; feats, metrics, warns, not_eval, viz = [], {}, [], [], {}
    methods = {"numerical_feature_drift": "per numeric column: KS test, PSI (reference-quantile bins), Wasserstein distance on observed values; score = KS statistic",
               "categorical_feature_drift": "per categorical column: chi-square test (rare categories pooled), JS divergence, PSI; score = total-variation distance",
               "missing_value_drift": "per column: two-proportion z-test on the missing rate; score = absolute difference of rates",
               "new_category_drift": "per categorical column: share of production values with a category unseen in the reference minus the same rate in a held-out half of the reference; one-sided Fisher exact test",
               "outlier_drift": "per numeric column and per row: share of values outside Tukey fences (1.5 IQR) fitted on half of the reference, compared with the other half (two-proportion z-test); score = absolute rate difference",
               "correlation_drift": "pooled-rank (Spearman-type) correlation matrices; score = max |change| minus the permutation-null median, max-statistic permutation test; top pairs reported with permutation p-values",
               "feature_interaction_drift": "pairwise normalised mutual information on reference-quantile-discretised columns (equal-size subsamples); score = max |change in NMI| minus the permutation-null median, max-statistic permutation test",
               "schema_drift": "deterministic: (removed + added + type-changed columns) / union of columns; any difference is flagged (low), >=0.10 moderate, >=0.25 high",
               "covariate_drift": "RBF-MMD (permutation p-value), cosine statistics, KS on principal components of the encoded rows, and the held-out domain classifier"}
    col_scores = {}
    # numerical
    if num:
        es = [numeric_feature_result(f"num:{c}", R[c], P[c]) for c in num]; col_scores.update({c: e["drift_score"] for c, e in zip(num, es)}); feats += _cap(es, "numerical", metrics)
    else: not_eval.append({"drift_type": "numerical_feature_drift", "reason": "no comparable numeric columns"})
    # categorical
    es = []
    for c in cat:
        r, p = R[c].dropna(), P[c].dropna()
        if len(r) >= 5 and len(p) >= 5: e = categorical_feature_result(f"cat:{c}", r, p); es.append(e); col_scores[c] = e["drift_score"]
    if es: feats += _cap(es, "categorical", metrics)
    else: not_eval.append({"drift_type": "categorical_feature_drift", "reason": "no comparable categorical columns with enough observed values"})
    # missing values
    es = [missingness_feature_result(f"missing:{c}", R[c].isna().values, P[c].isna().values) for c in num + cat]
    if es:
        feats += _cap(es, "missing", metrics); viz["missing"] = {c: (float(R[c].isna().mean()), float(P[c].isna().mean())) for c in num + cat}
        metrics.update(tabular_missing_rate_mean_ref=float(np.mean([R[c].isna().mean() for c in num + cat])), tabular_missing_rate_mean_prod=float(np.mean([P[c].isna().mean() for c in num + cat])))
    # new categories
    es = []
    for c in cat:
        r, p = R[c].dropna().astype(str).values, P[c].dropna().astype(str).values
        if len(r) < 10 or len(p) < 10: continue
        a, b = _halves(len(r), seed); known_a = set(r[a]); k_b = int(sum(v not in known_a for v in r[b])); known = set(r); k_p = int(sum(v not in known for v in p))
        rate_b, rate_p = k_b / len(b), k_p / len(p); pv = float(st.fisher_exact([[k_p, len(p) - k_p], [k_b, len(b) - k_b]], alternative="greater").pvalue)
        es.append(_entry(f"newcat:{c}", "new_category", max(0.0, rate_p - rate_b), pv, {"new_category_rate_prod": rate_p, "baseline_rate_reference_holdout": rate_b,
                         "n_new_categories": float(len(set(p) - known))}, "new_category_drift", "max(0, share of production values with unseen category - baseline share in a held-out half of the reference)"))
    if es: feats += _cap(es, "new_category", metrics)
    else: not_eval.append({"drift_type": "new_category_drift", "reason": "no categorical columns"})
    # outliers
    if num:
        es, ra, rb = [], [], []; a, b = _halves(len(R), seed + 1); flag_b, flag_p = np.zeros(len(b), bool), np.zeros(len(P), bool)
        for c in num:
            x = R[c].values.astype(float); xa = x[a][np.isfinite(x[a])]
            if len(xa) < 10: continue
            q1, q3 = np.percentile(xa, [25, 75]); lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            fb = np.isfinite(x[b]) & ((x[b] < lo) | (x[b] > hi)); xp = P[c].values.astype(float); fp = np.isfinite(xp) & ((xp < lo) | (xp > hi)); flag_b |= fb; flag_p |= fp
            nb, npd = int(np.isfinite(x[b]).sum()), int(np.isfinite(xp).sum())
            if nb < 10 or npd < 10: continue
            es.append(_entry(f"outlier:{c}", "outlier_rate", abs(fp.sum() / npd - fb.sum() / nb), two_proportion_p(int(fb.sum()), nb, int(fp.sum()), npd),
                             {"outlier_rate_ref_heldout": fb.sum() / nb, "outlier_rate_prod": fp.sum() / npd, "fence_low": float(lo), "fence_high": float(hi)}, "outlier_drift",
                             "absolute difference of the share of values outside the reference Tukey fences"))
        es = _cap(es, "outlier", metrics)
        es.append(_entry("outlier:any_numeric_column_per_row", "outlier_rate", abs(flag_p.mean() - flag_b.mean()), two_proportion_p(int(flag_b.sum()), len(flag_b), int(flag_p.sum()), len(flag_p)),
                         {"row_outlier_rate_ref_heldout": float(flag_b.mean()), "row_outlier_rate_prod": float(flag_p.mean())}, "outlier_drift", "absolute difference of the share of rows with at least one outlying numeric value"))
        feats += es; metrics.update(tabular_row_outlier_rate_ref=float(flag_b.mean()), tabular_row_outlier_rate_prod=float(flag_p.mean()))
    else: not_eval.append({"drift_type": "outlier_drift", "reason": "no comparable numeric columns"})
    # correlation
    ncorr = num[:30]
    if len(ncorr) >= 2:
        Z = pd.concat([R[ncorr], P[ncorr]], ignore_index=True).astype(float); Z = Z.fillna(Z.median()).fillna(0.0); Rk = np.apply_along_axis(st.rankdata, 0, Z.values)
        na, nb_ = len(R), len(P); iu = np.triu_indices(len(ncorr), 1); pairs = list(zip(*iu))
        corr = lambda idx: np.nan_to_num(np.corrcoef(Rk[idx].T))[iu]
        ca, cb = corr(np.arange(na)), corr(np.arange(na, na + nb_)); obs = np.abs(ca - cb); rng = np.random.default_rng(seed + 2); null = np.empty((TAB_PERMS, len(obs)))
        for i in range(TAB_PERMS): q = rng.permutation(na + nb_); null[i] = np.abs(corr(q[:na]) - corr(q[na:]))
        nmax = null.max(1); pm = float((1 + np.sum(nmax >= obs.max())) / (1 + TAB_PERMS))
        feats.append(_entry("corr:matrix_max_abs_change", "correlation", max(0.0, obs.max() - float(np.median(nmax))), pm, {"max_abs_change": float(obs.max()), "mean_abs_change": float(obs.mean()), "null_max_median": float(np.median(nmax)), "n_pairs": float(len(obs))},
                            "correlation_drift", "max |change of pooled-rank correlation| over column pairs minus the permutation-null median; max-statistic permutation p-value"))
        feats += _pair_entries("corr", ncorr, obs, null, pairs, lambda k: {"correlation_ref": float(ca[k]), "correlation_prod": float(cb[k]), "delta": float(cb[k] - ca[k]),
                               "fisher_z_pvalue": float(2 * (1 - st.norm.cdf(abs(np.arctanh(np.clip(ca[k], -.999, .999)) - np.arctanh(np.clip(cb[k], -.999, .999))) / math.sqrt(1 / max(na - 3, 1) + 1 / max(nb_ - 3, 1)))))},
                               "correlation_drift", "absolute change of the pooled-rank correlation of this pair; permutation p-value")
        metrics.update(tabular_correlation_max_abs_change=float(obs.max()), tabular_correlation_mean_abs_change=float(obs.mean()))
        sh = ncorr[:15]; viz["corr"] = (R[sh].astype(float).corr(method="spearman").fillna(0).values, P[sh].astype(float).corr(method="spearman").fillna(0).values, sh)
    else: not_eval.append({"drift_type": "correlation_drift", "reason": "fewer than 2 comparable numeric columns"})
    # feature interactions (normalised mutual information)
    icols = (num + cat)[:TAB_CFG["max_interaction_columns"]]; m = int(min(len(R), len(P), 600))
    if len(icols) >= 2 and m >= MIN_SAMPLES:
        if len(num + cat) > len(icols): warns.append(f"feature_interaction_drift uses the first {len(icols)} of {len(num + cat)} columns.")
        rng = np.random.default_rng(seed + 3); Rs, Ps = R.iloc[np.sort(rng.choice(len(R), m, replace=False))], P.iloc[np.sort(rng.choice(len(P), m, replace=False))]
        D = pd.concat([Rs, Ps], ignore_index=True); inum, icat = [c for c in icols if c in num], [c for c in icols if c in cat]
        C, names = discretize_columns(D, inum, icat, m); pairs = [(a, b) for a in range(len(names)) for b in range(a + 1, len(names))]
        na_, nb2 = nmi_pairs(C, np.arange(m), pairs), nmi_pairs(C, np.arange(m, 2 * m), pairs); obs = np.abs(na_ - nb2); null = np.empty((TAB_PERMS, len(obs)))
        for i in range(TAB_PERMS): q = rng.permutation(2 * m); null[i] = np.abs(nmi_pairs(C, q[:m], pairs) - nmi_pairs(C, q[m:], pairs))
        nmax = null.max(1); pm = float((1 + np.sum(nmax >= obs.max())) / (1 + TAB_PERMS))
        feats.append(_entry("interaction:matrix_max_abs_change_nmi", "interaction", max(0.0, obs.max() - float(np.median(nmax))), pm, {"max_abs_change": float(obs.max()), "mean_abs_change": float(obs.mean()),
                            "null_max_median": float(np.median(nmax)), "n_pairs": float(len(obs)), "rows_per_dataset": float(m)}, "feature_interaction_drift",
                            "max |change of normalised mutual information| over column pairs minus the permutation-null median; max-statistic permutation p-value"))
        feats += _pair_entries("interaction", names, obs, null, pairs, lambda k: {"nmi_ref": float(na_[k]), "nmi_prod": float(nb2[k]), "delta": float(nb2[k] - na_[k])}, "feature_interaction_drift",
                               "absolute change of the normalised mutual information of this column pair; permutation p-value")
        metrics.update(tabular_interaction_max_abs_change_nmi=float(obs.max()), tabular_interaction_mean_abs_change_nmi=float(obs.mean()))
    else: not_eval.append({"drift_type": "feature_interaction_drift", "reason": "fewer than 2 comparable columns or fewer than 30 rows"})
    # schema drift (deterministic)
    ndiff = len(diff["removed"]) + len(diff["added"]) + len(diff["type_changed"])
    thr = {"low": 1e-9, "moderate": .10, "high": .25}
    feats.append(_entry("schema:columns", "schema", ndiff / max(diff["n_union"], 1), None, {"n_columns_ref": float(diff["n_ref_columns"]), "n_columns_prod": float(diff["n_prod_columns"]), "n_removed": float(len(diff["removed"])),
                        "n_added": float(len(diff["added"])), "n_type_changed": float(len(diff["type_changed"])), "n_comparable": float(len(num) + len(cat))}, "schema_drift",
                        "(removed + added + type-changed columns) / union of columns; deterministic comparison", thr))
    for kind, cols in (("removed", diff["removed"]), ("added", diff["added"]), ("type_changed", diff["type_changed"])):
        for c in cols[:12]: feats.append(_entry(f"schema:{kind}:{c}", "schema", 1.0, None, {kind: 1.0}, "schema_drift", f"1 if the column was {kind.replace('_', '-')} (deterministic)", thr))
    metrics.update(schema_columns_removed=float(len(diff["removed"])), schema_columns_added=float(len(diff["added"])), schema_columns_type_changed=float(len(diff["type_changed"])))
    viz.update(R=R, P=P, num=num, cat=cat, col_scores=col_scores)
    return {"features": feats, "metrics": metrics, "warnings": warns, "not_evaluated": not_eval, "methods": methods, "viz": viz}

def plot_tabular(ref, prod, rec, art, prefix, show=False):
    """User-facing figures: feature distributions, categorical frequencies, missing-value rates, correlation heatmaps."""
    paths = [plot_summary(rec, art, ref, prod, f"{prefix}_summary.png", show)]; v = art.get("viz") or {}
    if not v: return paths
    R, P, cs = v["R"], v["P"], v["col_scores"]; nums = sorted(v["num"], key=lambda c: -cs.get(c, 0))[:6]; cats = sorted(v["cat"], key=lambda c: -cs.get(c, 0))[:3]
    if nums or cats:
        fig, axes = plt.subplots(3, 3, figsize=(17, 12), constrained_layout=True); ax = axes.ravel()
        for i in range(9): ax[i].axis("off")
        for i, c in enumerate(nums): ax[i].axis("on"); hist_compare(ax[i], R[c].values.astype(float), P[c].values.astype(float), f"{c}  (KS={cs[c]:.2f})", c)
        for i, c in enumerate(cats):
            a = ax[6 + i]; a.axis("on"); r, p = R[c].dropna().astype(str), P[c].dropna().astype(str); top = list(pd.concat([r, p]).value_counts().index[:8])
            bar_compare(a, top, [(r == t).mean() for t in top], [(p == t).mean() for t in top], f"{c}  (TVD={cs[c]:.2f})", "share of rows", rot=40)
        fig.suptitle(f"Tabular drift - feature distributions (most drifted columns first): {rec['reference_dataset']} (reference) vs {rec['production_dataset']} (production)", fontsize=11)
        paths.append(save_fig(fig, f"{prefix}_distributions.png", show))
    fig, ax = plt.subplots(1, 4, figsize=(22, 5), constrained_layout=True, gridspec_kw={"width_ratios": [1.2, 1, 1, 1]})
    mis = v.get("missing", {}); top = sorted(mis, key=lambda c: -abs(mis[c][0] - mis[c][1]))[:10]
    if top: bar_compare(ax[0], top, [mis[c][0] for c in top], [mis[c][1] for c in top], "Missing-value rate by column", "share of rows missing", rot=40)
    else: ax[0].axis("off")
    if "corr" in v:
        Cr, Cp, nm = v["corr"]; dmax = max(float(np.abs(Cp - Cr).max()), .05)
        for a, M, ttl, lim in ((ax[1], Cr, "Reference correlation (Spearman)", 1), (ax[2], Cp, "Production correlation (Spearman)", 1), (ax[3], Cp - Cr, "Difference (production - reference)", dmax)):
            im = a.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim); a.set_xticks(range(len(nm))); a.set_xticklabels(nm, rotation=70, ha="right", fontsize=7); a.set_yticks(range(len(nm))); a.set_yticklabels(nm, fontsize=7)
            a.set_title(ttl, fontsize=10); a.grid(False); fig.colorbar(im, ax=a, shrink=.8)
    else:
        for a in ax[1:]: a.axis("off")
    paths.append(save_fig(fig, f"{prefix}_structure.png", show)); return paths

def load_tabular_dataset(source, name=None, column_map=None, ignore_cols=(), numeric_cols=None, categorical_cols=None, target_col=None, max_rows=None, role="dataset", seed=SEED):
    """Load + validate one table. Raises DatasetValidationError listing every problem."""
    if isinstance(source, TabDataset): return source
    v = Validation(); df, src = None, "in-memory"; max_rows = max_rows or TAB_CFG["max_rows"]
    if isinstance(source, pd.DataFrame): df = source.copy()
    elif isinstance(source, (str, Path)):
        p = Path(source); src = str(p)
        if not p.exists(): v.error(f"{role}: path does not exist: {p}")
        elif p.is_dir(): v.error(f"{role}: {p} is a directory; provide a file")
        else:
            try:
                suf = p.suffix.lower()
                df = (pd.read_csv(p) if suf == ".csv" else pd.read_csv(p, sep="\t") if suf == ".tsv" else pd.read_parquet(p) if suf == ".parquet" else
                      pd.read_json(p, lines=True) if suf == ".jsonl" else pd.read_json(p) if suf == ".json" else pd.read_excel(p) if suf in (".xlsx", ".xls") else None)
                if df is None: v.error(f"{role}: unsupported file type {suf!r}; use .csv .tsv .parquet .json .jsonl .xlsx")
            except Exception as e: v.error(f"{role}: cannot parse {p.name}: {type(e).__name__}: {str(e)[:120]}")
    else: v.error(f"{role}: unsupported source type {type(source).__name__}")
    v.raise_if_errors(role)
    if df.shape[0] == 0 or df.shape[1] == 0: raise DatasetValidationError(f"{role}: the table is empty", role)
    if df.columns.duplicated().any(): v.error(f"{role}: duplicate column names {sorted(set(df.columns[df.columns.duplicated()]))[:5]}")
    df.columns = [str(c) for c in df.columns]
    if column_map:
        miss = [c for c in column_map if c not in df.columns]
        if miss: v.error(f"{role}: column_map refers to columns that do not exist: {miss}; available: {list(df.columns)[:15]}")
        else: df = df.rename(columns=column_map)
    for k, cols in (("ignore_cols", ignore_cols or []), ("numeric_cols", numeric_cols or []), ("categorical_cols", categorical_cols or [])):
        bad = [c for c in cols if c not in df.columns]
        if bad: v.error(f"{role}: {k} refers to unknown columns {bad}")
    if target_col is not None and target_col not in df.columns: v.error(f"{role}: target_col {target_col!r} not found")
    v.raise_if_errors(role)
    n0 = len(df); df = df.dropna(how="all"); n_empty = n0 - len(df)
    if n_empty: v.warn(f"{role}: dropped {n_empty} completely empty rows")
    if len(df) < MIN_SAMPLES: v.error(f"{role}: only {len(df)} usable rows; at least {MIN_SAMPLES} are required")
    v.raise_if_errors(role)
    if len(df) > max_rows:
        df = df.iloc[np.sort(np.random.default_rng(seed).choice(len(df), max_rows, replace=False))]; v.warn(f"{role}: randomly subsampled {max_rows} of {n0} rows (max_rows)")
    ds = TabDataset(df, None, None, name or role, src, v.warnings, n_dropped=n_empty, ignore_cols=tuple(ignore_cols or ()), numeric_cols=numeric_cols, categorical_cols=categorical_cols, target_col=target_col)
    for c, r in ds.schema["excluded"].items():
        if r != "ignored by user" and not r.startswith("target"): ds.warnings.append(f"{role}: column {c!r} excluded - {r}")
    ds.warnings += [f"{role}: {x}" for x in ds.schema["notes"]]
    hi = [c for c in ds.columns if ds.df[c].isna().mean() > .5]
    if hi: ds.warnings.append(f"{role}: columns with more than 50% missing values: {hi[:6]}")
    if not ds.columns: raise DatasetValidationError(f"{role}: no usable feature columns (excluded: {ds.schema['excluded']})", role)
    return ds

def validate_tab_pair(ref, prod):
    v = Validation(); ov = len(set(ref.group_ids) & set(prod.group_ids)); frac = ov / max(min(len(ref), len(prod)), 1)
    if frac > 0.5: v.error(f"{100 * frac:.0f}% of the smaller dataset's rows also appear in the other dataset; compare disjoint samples (identical rows cannot drift).")
    elif frac > 0.02: v.warn(f"{ov} identical rows ({100 * frac:.1f}%) appear in both datasets; this lowers the measured drift.")
    v.raise_if_errors("pair"); return v.warnings

# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


LIMITATIONS = ["Columns are matched by name and kind; a differing schema is reported as schema_drift and the comparison uses the common columns.",
               "Correlation and feature-interaction drift are marginal-preserving changes that are hard for a classifier on a few hundred rows; the dedicated permutation tests cover them.",
               "Multiple files in a folder are concatenated before comparison."]

def _load_side(path, role, warns):
    tabs, w = read_tables(path, role); warns += w
    if len(tabs) > 1 and any(set(d.columns) != set(tabs[0][1].columns) for _, d in tabs[1:]):
        warns.append(f"{role}: the files do not share the same columns; they were concatenated (missing values where a column is absent).")
    return pd.concat([d for _, d in tabs], ignore_index=True, sort=False), len(tabs)

def _detect(reference_path, production_path):
    warns, issues, ds, nfiles = [], [], {}, {}
    for role, path in (("reference", reference_path), ("production", production_path)):
        try:
            df, nfiles[role] = _load_side(path, role, warns)
            ds[role] = load_tabular_dataset(df, name=role, max_rows=max_samples(TAB_CFG["max_rows"]), role=role)
        except DatasetValidationError as e: issues += e.issues
    if issues: raise DatasetValidationError(issues, "tabular inputs")
    pw = validate_tab_pair(ds["reference"], ds["production"])
    ref_p, prod_p = tab_prepare_pair(ds["reference"], ds["production"], "reference", "production")
    dim = ref_p.features.shape[1]
    det = DriftDetector("tabular", {"name": "reference_fitted_tabular_encoder", "kind": "numeric_standardise+categorical_onehot+missing_indicators", "frozen": True, "dim": dim},
                        dim, "encoded_rows", schema_signature=ref_p.meta.get("schema_signature"), embedding_drift_type="covariate_drift", preprocessing=dict(TAB_CFG))
    rec, plots, pwarn = run_pair(det, ref_p, prod_p, tab_stats, plot_tabular, "tabular", user_meta("tabular", {"files_reference": nfiles["reference"], "files_production": nfiles["production"],
                                 "columns_reference": len(ds["reference"].columns), "columns_production": len(ds["production"].columns)}), warns + pw, n_perm=TAB_PERMS)
    v = det.last_artifacts.get("viz") or {}; dist = []
    if v:
        R, P, cs = v["R"], v["P"], v["col_scores"]
        for c in sorted(v["num"], key=lambda c: -cs.get(c, 0))[:6]: dist.append(hist_distribution(c, R[c], P[c], drift_type="numerical_feature_drift"))
        for c in sorted(v["cat"], key=lambda c: -cs.get(c, 0))[:4]: dist.append(cat_distribution(c, R[c], P[c], drift_type="categorical_feature_drift"))
    return to_contract(rec, plots, dist, pwarn, method="MLP domain classifier on reference-fitted encoded rows + KS/PSI/Wasserstein, chi-square/JS/TVD, missing-rate, new-category, outlier, "
                       "correlation and interaction permutation tests, schema comparison, MMD", limitations=LIMITATIONS)

def detect_drift(reference_path: str, production_path: str) -> dict:
    """Compare a reference and a production dataset. Returns the integration-guide dict; raises ValueError with a user-readable message on invalid input."""
    with DRIFT_LOCK:
        set_global_seed(SEED)
        try: return _detect(str(reference_path), str(production_path))
        except DatasetValidationError as e: raise ValueError(str(e)) from None
