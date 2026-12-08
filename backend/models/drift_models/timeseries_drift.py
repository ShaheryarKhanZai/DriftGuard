"""timeseries_drift.py - time-series drift detection (8 drift types)

Drop-in module for backend/models/drift_models/ (see INTEGRATION_GUIDE.md section 3).

    detect_drift(reference_path: str, production_path: str) -> dict

`reference_path` / `production_path` are the extracted, already validated folders. The result follows the output contract of the guide:
overall / metrics / features / distributions / charts / plots / warnings / metadata (JSON-serializable, no NaN/Infinity). Failures raise an
exception whose message is meant for the user (unreadable data, too few samples, incompatible datasets, missing packages).

The detection code is copied from the Phase 1 notebook (timeseries section); the engine is in `_drift_core.py` (place it in the same folder).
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
TS_ENCODER = None

# ----------------------------------------------------------------------------------------------------
# Definitions copied from the notebook
# ----------------------------------------------------------------------------------------------------

from scipy.ndimage import median_filter, uniform_filter1d

TS_PERMS = 500

TS_CFG = {"window": 128, "windows_per_series": 4, "n_series": {"A": 700 if FAST_DEMO else 1600, "B": 160 if FAST_DEMO else 300}, "min_cycles_per_window": 1.5, "fft_pad": 4,
          "seasonal_band_bins": 6, "acf_lags_curve": 20, "acf_lags_entries": [1, 2, 5, 10], "spike_z": 5.0, "shuffle_segment": 16, "gru_hidden": 32,
          "ae_epochs": 6 if FAST_DEMO else 14, "ae_batch": 128, "ae_lr": 2e-3, "group_block_windows": 8, "max_windows": 6000,
          "descriptor_names": ["mean", "log_std_detrended", "trend_rise", "seasonal_strength", "log_dominant_period", "spectral_centroid", "acf_lag1", "acf_lag2",
                               "acf_lag5", "acf_lag10", "spike_fraction", "permutation_entropy_3", "turning_point_rate", "skewness"]}

_TP = "temporal_pattern_drift"

class TSDataset:
    """Windows (n, L). group_ids = series id (windows from one series never straddle a split)."""
    def __init__(self, X, group_ids, name="", source="", warnings=None, n_dropped=0, meta=None):
        self.X = np.asarray(X, dtype=np.float32); self.group_ids = np.asarray(group_ids, dtype=np.int64)
        self.name, self.source, self.warnings, self.n_dropped, self.meta = name, source, list(warnings or []), n_dropped, dict(meta or {})
        self.labels = None
    def __len__(self): return len(self.X)
    @property
    def L(self): return self.X.shape[1]
    def subset(self, idx): idx = np.asarray(idx, dtype=int); return TSDataset(self.X[idx], self.group_ids[idx], self.name, self.source, meta=self.meta)
    def with_X(self, X): return TSDataset(X, self.group_ids, self.name, self.source, meta=self.meta)

def ts_descriptors(X, with_shape=False):
    X = np.asarray(X, dtype=np.float64); n, L = X.shape; t = np.arange(L) - (L - 1) / 2; m = X.mean(1); Xc = X - m[:, None]
    slope = (Xc @ t) / (t @ t); resid = Xc - slope[:, None] * t[None, :]; sd = resid.std(1) + 1e-9
    nfft = TS_CFG["fft_pad"] * L; P = np.abs(np.fft.rfft(resid * np.hanning(L), n=nfft, axis=1)) ** 2; fr = np.arange(P.shape[1]) / nfft
    kmin = int(TS_CFG["min_cycles_per_window"] * TS_CFG["fft_pad"]); Pm = P.copy(); Pm[:, :kmin] = 0; kp = Pm.argmax(1); tot = P.sum(1) + 1e-12
    B = TS_CFG["seasonal_band_bins"]; ix = np.clip(kp[:, None] + np.arange(-B, B + 1)[None, :], 0, P.shape[1] - 1)
    seas = np.take_along_axis(P, ix, 1).sum(1) / tot; fdom = np.maximum(fr[kp], 1e-3); cent = (P * fr).sum(1) / tot
    den = (resid ** 2).sum(1) + 1e-12; K = TS_CFG["acf_lags_curve"]; acf = np.stack([(resid[:, k:] * resid[:, :-k]).sum(1) / den for k in range(1, K + 1)], 1)
    r5 = resid - median_filter(resid, size=(1, 5), mode="nearest"); mad = np.median(np.abs(r5), 1) * 1.4826 + 1e-9
    spk = (np.abs(r5) / mad[:, None]) > TS_CFG["spike_z"]; spike_cnt = spk.sum(1)
    a, b, c = X[:, :-2], X[:, 1:-1], X[:, 2:]; code = (a < b) * 4 + (b < c) * 2 + (a < c) * 1
    pc = np.stack([(code == k).mean(1) for k in range(8)], 1); pe = -(np.where(pc > 0, pc * np.log(np.where(pc > 0, pc, 1)), 0)).sum(1) / math.log(6)
    tp = (((b > a) & (b > c)) | ((b < a) & (b < c))).mean(1); sk = np.nan_to_num(st.skew(resid, axis=1))
    d = {"mean": m, "log_std_detrended": np.log(sd), "trend_rise": slope * L, "seasonal_strength": seas, "log_dominant_period": -np.log(fdom), "spectral_centroid": cent,
         "acf": acf, "spike_count": spike_cnt, "spike_any": (spike_cnt > 0).astype(float), "spike_fraction": spike_cnt / L, "permutation_entropy_3": pe, "turning_point_rate": tp, "skewness": sk,
         "peak_bin": kp, "n_padded": nfft}
    for k in TS_CFG["acf_lags_entries"]: d[f"acf_lag{k}"] = acf[:, k - 1]
    if with_shape:
        z = Xc / (X.std(1)[:, None] + 1e-9); d["shape"] = z.reshape(n, L // 4, 4).mean(2)
        d["periodogram"] = P / tot[:, None]; d["freqs"] = fr
    return d

def ts_feature_matrix(X):
    d = ts_descriptors(X); return np.stack([d[k] for k in TS_CFG["descriptor_names"]], 1)

class TSEncoder:
    """features = [GRU-AE embedding of the reference-normalised window | reference-standardised descriptors]. `fit_norm` uses only the reference windows."""
    def __init__(self, ae=None): self.ae = ae; self.norm = None
    def fit_norm(self, Xref):
        F = ts_feature_matrix(Xref); self.norm = {"mu": float(Xref.mean()), "sd": float(Xref.std() + 1e-9), "f_mu": F.mean(0), "f_sd": F.std(0) + 1e-6}; return self
    def _emb(self, X):
        z = np.clip((X - self.norm["mu"]) / self.norm["sd"], -10, 10).astype(np.float32); self.ae.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(z), 512): out.append(self.ae.encode(torch.from_numpy(z[i:i + 512]).to(DEVICE)).cpu().numpy())
        return np.concatenate(out)
    def transform(self, X):
        F = np.clip((ts_feature_matrix(X) - self.norm["f_mu"]) / self.norm["f_sd"], -10, 10)
        return np.concatenate([self._emb(np.asarray(X, dtype=np.float32)), F], 1).astype(np.float32)
    @property
    def dim(self): return TS_CFG["gru_hidden"] + len(TS_CFG["descriptor_names"])
    def signature(self, L): return f"ts_gru{TS_CFG['gru_hidden']}+desc{len(TS_CFG['descriptor_names'])}|L={L}"

def ts_prepare_pair(ref_ds, prod_ds, ref_name, prod_name):
    if ref_ds.L != prod_ds.L: raise DatasetValidationError(f"window lengths differ: reference {ref_ds.L} vs production {prod_ds.L}")
    if TS_ENCODER is None or ref_ds.L != TS_CFG["window"]: raise DatasetValidationError(f"the saved encoder expects windows of {TS_CFG['window']} samples, got {ref_ds.L}; re-window the data with window={TS_CFG['window']}")
    enc = TSEncoder(TS_ENCODER.ae).fit_norm(ref_ds.X); warns = []
    if abs(prod_ds.X.mean() - ref_ds.X.mean()) > 8 * ref_ds.X.std(): warns.append("Production level is more than 8 reference standard deviations away; features are clipped at +-10 sd.")
    mk = lambda ds, nm, w: Prepared(nm, enc.transform(ds.X), ds.group_ids, "windows", raw={"X": ds.X}, warnings=[f"[{nm}] {x}" for x in ds.warnings] + w, n_dropped=ds.n_dropped, meta={"schema_signature": enc.signature(ds.L)})
    return mk(ref_ds, ref_name, warns), mk(prod_ds, prod_name, [])

def ts_stats(ref, prod, seed):
    R, P = ref.raw["X"], prod.raw["X"]; dr, dp = ts_descriptors(R, True), ts_descriptors(P, True); feats, metrics, not_eval = [], {}, []; G = (ref.groups, prod.groups)
    num = lambda nm, key, t: feats.append(numeric_feature_result(nm, dr[key], dp[key], t, groups=G))
    num("window_mean", "mean", "mean_drift"); num("window_log_std_detrended", "log_std_detrended", "variance_drift"); num("window_trend_rise", "trend_rise", "trend_drift")
    num("seasonal_strength", "seasonal_strength", "seasonality_drift"); num("log_dominant_period", "log_dominant_period", "frequency_drift"); num("spectral_centroid", "spectral_centroid", "frequency_drift")
    for k in TS_CFG["acf_lags_entries"]: num(f"acf_lag{k}", f"acf_lag{k}", "autocorrelation_drift")
    nr, npd = len(R), len(P); A = np.vstack([dr["acf"], dp["acf"]])
    def acf_stat(ia, ib): return float(np.abs(A[ia].mean(0) - A[ib].mean(0)).max())
    obs, null, pv = cluster_perm_p(acf_stat, *G, seed + 5, n_perm=CLUSTER_PERMS)
    feats.append(_entry("acf_curve_max_abs_change", "acf", max(0.0, obs - float(np.median(null))), pv, {"max_abs_change": obs, "null_median": float(np.median(null))}, "autocorrelation_drift",
                        "max over lags 1-20 of |change in the mean ACF| minus the permutation-null median; permutation p-value"))
    A_any, A_cnt = np.r_[dr["spike_any"], dp["spike_any"]], np.r_[dr["spike_count"], dp["spike_count"]].astype(float)
    kr, kp = int(dr["spike_any"].sum()), int(dp["spike_any"].sum())
    feats.append(_entry("spike_any_window_rate", "spike", abs(kp / npd - kr / nr), cluster_perm_p(lambda i, j: abs(A_any[j].mean() - A_any[i].mean()), *G, seed + 7, CLUSTER_PERMS)[2], {"rate_ref": kr / nr, "rate_prod": kp / npd}, "spike_anomaly_drift", "absolute difference of the share of windows with at least one robust-z spike"))
    cr, cp = int(dr["spike_count"].sum()), int(dp["spike_count"].sum())
    feats.append(_entry("spike_point_rate", "spike", abs(cp / (npd * P.shape[1]) - cr / (nr * R.shape[1])) * 20, cluster_perm_p(lambda i, j: abs(A_cnt[j].mean() - A_cnt[i].mean()), *G, seed + 8, CLUSTER_PERMS)[2],
                        {"rate_ref": cr / (nr * R.shape[1]), "rate_prod": cp / (npd * P.shape[1])}, "spike_anomaly_drift", "20 x absolute difference of the spike share per point (capped at 1); two-proportion test"))
    num("permutation_entropy_3", "permutation_entropy_3", _TP); num("turning_point_rate", "turning_point_rate", _TP)
    rng = np.random.default_rng(seed + 6); ia, ib = rng.choice(nr, min(nr, 300), replace=False), rng.choice(npd, min(npd, 300), replace=False)
    es, _ = embedding_feature_results("zscored_window_shape", dr["shape"][ia], dp["shape"][ib], seed, n_perm=TS_PERMS, with_pcs=False, drift_type=_TP, groups=(ref.groups[ia], prod.groups[ib])); feats += es
    methods = {"mean_drift": "window mean: KS, PSI, Wasserstein", "variance_drift": "log std of the linearly detrended window: KS, PSI, Wasserstein", "trend_drift": "OLS rise over the window: KS, PSI, Wasserstein",
               "seasonality_drift": "share of periodogram power around the dominant peak: KS, PSI, Wasserstein", "frequency_drift": "log dominant period and spectral centroid (4x zero-padded periodogram): KS, PSI, Wasserstein",
               "autocorrelation_drift": "ACF lags 1/2/5/10 (KS) + permutation test on the maximum change of the mean ACF curve (lags 1-20)",
               "spike_anomaly_drift": "windows with a robust-z > 5 spike (residual of a 5-point median filter / MAD): two-proportion tests on window and point rates",
               _TP: "joint encoder representation (MMD + held-out domain classifier), permutation entropy, turning-point rate, MMD on z-normalised window shapes"}
    for t in ("mean", "log_std_detrended", "trend_rise", "seasonal_strength", "log_dominant_period", "acf_lag1", "spike_fraction", "permutation_entropy_3"):
        metrics[f"ts_{t}_mean_ref"], metrics[f"ts_{t}_mean_prod"] = float(np.mean(dr[t])), float(np.mean(dp[t]))
    return {"features": feats, "metrics": metrics, "warnings": ["Windows cut from the same series are correlated: p-values of the statistical tests come from permutations of whole series/blocks (not windows); effective sample size = number of series/blocks."],
            "not_evaluated": not_eval, "methods": methods, "viz": {"dr": dr, "dp": dp, "R": R, "P": P}}

def plot_timeseries(ref, prod, rec, art, prefix, show=False):
    """User-facing figures: example windows, descriptor distributions, spectra / ACF, spike rates."""
    paths = [plot_summary(rec, art, ref, prod, f"{prefix}_summary.png", show)]; v = art.get("viz") or {}
    if not v: return paths
    R, P, dr, dp = v["R"], v["P"], v["dr"], v["dp"]; rng = np.random.default_rng(0)
    fig, ax = plt.subplots(2, 1, figsize=(15, 6.5), constrained_layout=True, sharex=True)
    for a, X, c, nm in ((ax[0], R, REF_COLOR, "reference"), (ax[1], P, PROD_COLOR, "production")):
        for i in rng.choice(len(X), min(6, len(X)), replace=False): a.plot(X[i], color=c, alpha=.7, lw=1)
        a.set_title(f"Example windows - {nm}", fontsize=10); a.set_ylabel("value")
    ax[1].set_xlabel("sample index within window"); fig.suptitle(f"Time series - random example windows: {rec['reference_dataset']} (reference) vs {rec['production_dataset']} (production)", fontsize=11); paths.append(save_fig(fig, f"{prefix}_windows.png", show))
    keys = [("mean", "window mean"), ("log_std_detrended", "log std (detrended)"), ("trend_rise", "trend rise"), ("seasonal_strength", "seasonal strength"), ("log_dominant_period", "log dominant period"), ("acf_lag1", "ACF lag 1")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8), constrained_layout=True); ax = axes.ravel()
    for i, (k, lab) in enumerate(keys): hist_compare(ax[i], dr[k], dp[k], lab, lab)
    bar_compare(ax[6], ["any-spike windows", "spike points x20"], [dr["spike_any"].mean(), dr["spike_fraction"].mean() * 20], [dp["spike_any"].mean(), dp["spike_fraction"].mean() * 20], "Spike rates", "rate")
    ax[7].plot(range(1, 21), dr["acf"].mean(0), color=REF_COLOR, label="reference"); ax[7].plot(range(1, 21), dp["acf"].mean(0), color=PROD_COLOR, label="production"); ax[7].set_title("Mean autocorrelation by lag", fontsize=10); ax[7].set_xlabel("lag"); ax[7].legend()
    fig.suptitle("Time series - window descriptor distributions (reference vs production)", fontsize=11); paths.append(save_fig(fig, f"{prefix}_distributions.png", show))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True); fr = dr["freqs"]; keep = fr <= .25
    for Pm, c, nm in ((dr["periodogram"], REF_COLOR, "reference"), (dp["periodogram"], PROD_COLOR, "production")): ax[0].plot(fr[keep], Pm.mean(0)[keep], color=c, label=nm)
    ax[0].set_xlabel("frequency (cycles per sample)"); ax[0].set_ylabel("mean normalised power"); ax[0].set_title("Mean periodogram of detrended windows", fontsize=10); ax[0].legend()
    for d, c, nm in ((dr, REF_COLOR, "reference"), (dp, PROD_COLOR, "production")): ax[1].hist(1 / np.exp(-d["log_dominant_period"]), bins=30, alpha=.55, color=c, density=True, label=nm)
    ax[1].set_xlabel("dominant frequency (cycles per sample)"); ax[1].set_title("Dominant frequency per window", fontsize=10); ax[1].legend(); paths.append(save_fig(fig, f"{prefix}_spectrum.png", show)); return paths

def _read_table(source, role, v):
    if isinstance(source, pd.DataFrame): return source.copy(), "in-memory"
    if not isinstance(source, (str, Path)): v.error(f"{role}: unsupported source type {type(source).__name__}"); return None, ""
    p = Path(source)
    if not p.exists(): v.error(f"{role}: path does not exist: {p}"); return None, str(p)
    if p.is_dir(): v.error(f"{role}: {p} is a directory; provide a file"); return None, str(p)
    try:
        s = p.suffix.lower(); df = (pd.read_csv(p) if s == ".csv" else pd.read_csv(p, sep="\t") if s == ".tsv" else pd.read_parquet(p) if s == ".parquet" else pd.read_json(p, lines=True) if s == ".jsonl" else
                                   pd.read_json(p) if s == ".json" else pd.read_excel(p) if s in (".xlsx", ".xls") else None)
        if df is None: v.error(f"{role}: unsupported file type {s!r}; use .csv .tsv .parquet .json .jsonl .xlsx")
        return df, str(p)
    except Exception as e: v.error(f"{role}: cannot parse {p.name}: {type(e).__name__}: {str(e)[:120]}"); return None, str(p)

def load_ts_dataset(source, name=None, layout="long", value_col=None, time_col=None, series_col=None, window=None, stride=None, role="dataset"):
    """Load + validate one series file -> TSDataset of windows. Raises DatasetValidationError listing every problem."""
    if isinstance(source, TSDataset): return source
    v = Validation(); window = int(window or TS_CFG["window"]); stride = int(stride or window); df, src = _read_table(source, role, v); v.raise_if_errors(role)
    if df.shape[0] == 0: raise DatasetValidationError(f"{role}: the table is empty", role)
    df = df.copy(); df.columns = [str(c) for c in df.columns]; warns, dropped, dts = [], 0, None; blk = TS_CFG["group_block_windows"]
    if layout == "wide":
        X = df.select_dtypes(include=[np.number]).values.astype(float)
        if X.shape[1] < 16: v.error(f"{role}: wide layout needs numeric columns that are the samples of a window; found {X.shape[1]}")
        v.raise_if_errors(role); wins, grp = X, np.arange(len(X)) // blk
    elif layout == "long":
        if value_col is None: v.error(f"{role}: value_col is required (columns: {list(df.columns)[:15]})")
        elif value_col not in df.columns: v.error(f"{role}: value_col {value_col!r} not found; columns: {list(df.columns)[:15]}")
        for k, c in (("time_col", time_col), ("series_col", series_col)):
            if c is not None and c not in df.columns: v.error(f"{role}: {k} {c!r} not found; columns: {list(df.columns)[:15]}")
        v.raise_if_errors(role); vals = pd.to_numeric(df[value_col], errors="coerce"); bad = vals.isna().sum() - df[value_col].isna().sum()
        if bad / len(df) > .1: v.error(f"{role}: {bad} of {len(df)} values in {value_col!r} are not numeric")
        v.raise_if_errors(role); df["_v"] = vals.replace([np.inf, -np.inf], np.nan); wins, grp = [], []; sid = df[series_col].astype(str) if series_col else pd.Series("series", index=df.index)
        for key, g in df.groupby(sid, sort=False):
            if time_col:
                tt = pd.to_numeric(g[time_col], errors="coerce") if pd.api.types.is_numeric_dtype(g[time_col]) else pd.to_datetime(g[time_col], errors="coerce")
                if tt.isna().any(): v.error(f"{role}: series {key!r}: {int(tt.isna().sum())} unparseable timestamps in {time_col!r}"); continue
                if tt.duplicated().any(): v.error(f"{role}: series {key!r}: duplicated timestamps"); continue
                g = g.assign(_t=tt).sort_values("_t"); step = np.diff(tt.sort_values().values).astype("timedelta64[s]").astype(float) if np.issubdtype(tt.dtype, np.datetime64) else np.diff(np.sort(tt.values.astype(float)))
                if len(step): dts = float(np.median(step)) if dts is None else dts
            x = g["_v"].values.astype(float)
            for s0 in range(0, len(x) - window + 1, stride):
                w = x[s0:s0 + window]; miss = np.isnan(w).mean()
                if miss > .1 or np.nanstd(w) < 1e-12 if miss <= .1 else True: dropped += 1; continue
                if miss > 0: w = pd.Series(w).interpolate(limit_direction="both").values
                wins.append(w); grp.append(hash_int(str(key).encode()) % (10 ** 9) + (len(wins) // blk))
        v.raise_if_errors(role); wins = np.asarray(wins, dtype=float); grp = np.asarray(grp, dtype=np.int64)
    else: raise DatasetValidationError(f"{role}: layout must be 'long' or 'wide'", role)
    if dropped: warns.append(f"{role}: dropped {dropped} windows (more than 10% missing values or constant)")
    if len(wins) < MIN_SAMPLES: raise DatasetValidationError(f"{role}: only {len(wins)} usable windows of {window if layout == 'long' else wins.shape[1] if len(wins) else window} samples; at least {MIN_SAMPLES} are required (about {MIN_SAMPLES * window} samples per file)", role)
    if len(wins) > TS_CFG["max_windows"]: sel = np.sort(np.random.default_rng(0).choice(len(wins), TS_CFG["max_windows"], replace=False)); wins, grp = wins[sel], grp[sel]; warns.append(f"{role}: subsampled {TS_CFG['max_windows']} windows")
    if np.unique(grp).size < 4: grp = np.arange(len(wins)) // max(1, len(wins) // 8)
    return TSDataset(wins, grp, name or role, src, warns, dropped, meta={"sampling_interval": dts})

# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


from types import SimpleNamespace
# Backend variant of the notebook's encoder: descriptors only. (The notebook's GRU auto-encoder is trained on reference windows; reusing those
# training windows as the comparison reference would let the classifier separate "seen" from "unseen" windows, so it is not used here.)
TSEncoder._emb = lambda self, X: np.zeros((len(X), 0), np.float32)
TSEncoder.dim = property(lambda self: len(TS_CFG["descriptor_names"]))
TSEncoder.signature = lambda self, L: f"ts_descriptors{len(TS_CFG['descriptor_names'])}|L={L}"

LIMITATIONS = ["Univariate windows of equal length; every numeric column present in both datasets is analysed (each file/column is one series, at most 10 columns).",
               "Windows cut from the same series are correlated: p-values come from permutations of whole series/blocks.",
               "Equal sampling is assumed and checked when a time column exists; no timestamps are modelled otherwise."]
_TIME_HINTS = ["timestamp", "time", "datetime", "date", "ds", "t"]
_ID_HINTS = ["series", "series_id", "id", "sensor", "sensor_id", "device", "device_id", "entity", "item_id", "unique_id", "machine"]

def _series_frame(root, role, warns):
    tabs, w = read_tables(root, role); warns += w; rows, cols_used, tcol = [], [], None
    for f, df in tabs:
        tc = next((c for c in df.columns if str(c).lower() in _TIME_HINTS), None)
        if tc is not None:
            ok = pd.api.types.is_numeric_dtype(df[tc]) or pd.to_datetime(df[tc], errors="coerce").notna().mean() > .9
            if not ok: tc = None
        vals = [c for c in df.columns if c != tc and pd.api.types.is_numeric_dtype(df[c]) and not str(c).lower().startswith("unnamed") and df[c].nunique(dropna=True) > 2 and not df[c].is_monotonic_increasing]
        if not vals: warns.append(f"{role}: {f.name} has no numeric value column; skipped."); continue
        idc = next((c for c in df.columns if str(c).lower() in _ID_HINTS and c != tc and c not in vals), None)         # long format with a series id column
        for c in vals[:10]:
            sid = f"{f.stem}:{c}" + (":" + df[idc].astype(str) if idc is not None else "")
            part = pd.DataFrame({"series": sid, "value": df[c].values}); part["timestamp"] = df[tc].values if tc is not None else np.arange(len(df)); rows.append(part)
        cols_used += [str(c) for c in vals[:10]]; tcol = tcol or tc
    if not rows: raise DatasetValidationError(f"{role}: no numeric series found (need numeric value columns; a time column named one of {_TIME_HINTS[:5]} is optional)")
    return pd.concat(rows, ignore_index=True), sorted(set(cols_used)), tcol is not None

def _choose_window(frames):
    for L in (128, 96, 64, 48, 32):
        if all(sum(len(g) // L for _, g in fr.groupby("series")) >= 2 * MIN_SAMPLES for fr in frames): return L
    raise DatasetValidationError("the series are too short for window-based drift detection: at least 60 non-overlapping windows of 32 samples (about 1,900 samples) are needed in EACH dataset; "
                                 f"got {[len(f) for f in frames]} samples")

def _detect(reference_path, production_path):
    warns, fr, used, has_t = [], {}, {}, {}
    for role, path in (("reference", reference_path), ("production", production_path)): fr[role], used[role], has_t[role] = _series_frame(path, role, warns)
    common = set(used["reference"]) & set(used["production"])
    if not common: raise DatasetValidationError(f"reference and production have no value column in common (reference: {used['reference'][:6]}, production: {used['production'][:6]}); rename the columns to match")
    for role in fr:
        fr[role] = fr[role][fr[role]["series"].map(lambda s: s.split(":")[1] in common)]
        if used[role] and set(c for c in used[role]) - common: warns.append(f"{role}: columns not present in both datasets were ignored: {sorted(set(used[role]) - common)[:5]}")
    L = _choose_window([fr["reference"], fr["production"]]); TS_CFG["window"] = L
    if L < 128: warns.append(f"Windows of {L} samples were used because the series are short.")
    global TS_ENCODER; TS_ENCODER = SimpleNamespace(ae=None)
    ds = {}; issues = []
    for role in fr:
        try: ds[role] = load_ts_dataset(fr[role], role, "long", "value", "timestamp" if has_t[role] else None, "series", L, L, role)
        except DatasetValidationError as e: issues += e.issues
    if issues: raise DatasetValidationError(issues, "time-series inputs")
    a, b = ds["reference"], ds["production"]; sa, sb = a.meta.get("sampling_interval"), b.meta.get("sampling_interval")
    if sa and sb and abs(sa - sb) / max(sa, sb) > .1:
        raise DatasetValidationError(f"sampling intervals differ (reference {sa:g}, production {sb:g}); frequency and autocorrelation statistics are not comparable. Resample one dataset first.")
    ref_p, prod_p = ts_prepare_pair(a, b, "reference", "production"); dim = ref_p.features.shape[1]
    det = DriftDetector("timeseries", {"name": "window_descriptors", "kind": f"{dim} interpretable window descriptors", "frozen": True, "dim": dim}, dim, "encoded_windows",
                        schema_signature=ref_p.meta.get("schema_signature"), embedding_drift_type="temporal_pattern_drift", preprocessing={**TS_CFG, "normalisation": "fitted on the reference"})
    rec, plots, pwarn = run_pair(det, ref_p, prod_p, ts_stats, plot_timeseries, "timeseries", user_meta("timeseries", {"window": L, "columns": sorted(common)}), warns, n_perm=TS_PERMS)
    v = det.last_artifacts.get("viz") or {}; dist, extra = [], []
    if v:
        for k, lab in (("mean", "window mean"), ("log_std_detrended", "log std (detrended)"), ("trend_rise", "trend rise per window"), ("seasonal_strength", "seasonal strength"), ("acf_lag1", "autocorrelation lag 1")):
            dist.append(hist_distribution(lab, v["dr"][k], v["dp"][k]))
        extra.append({"name": "mean autocorrelation by lag", "x": list(range(1, TS_CFG["acf_lags_curve"] + 1)), "series": {"reference": v["dr"]["acf"].mean(0).round(5).tolist(), "production": v["dp"]["acf"].mean(0).round(5).tolist()}})
    return to_contract(rec, plots, dist, pwarn, method="MLP domain classifier on reference-standardised window descriptors + mean, variance, trend, seasonality, frequency, autocorrelation, spike and temporal-pattern tests",
                       limitations=LIMITATIONS, extra_metadata={"window_length": L, "columns": sorted(common)}, extra_fields={"timeseries": extra} if extra else None)

def detect_drift(reference_path: str, production_path: str) -> dict:
    """Compare a reference and a production dataset. Returns the integration-guide dict; raises ValueError with a user-readable message on invalid input."""
    with DRIFT_LOCK:
        set_global_seed(SEED)
        try: return _detect(str(reference_path), str(production_path))
        except DatasetValidationError as e: raise ValueError(str(e)) from None
