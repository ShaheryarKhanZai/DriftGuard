"""audio_drift.py - audio data drift detection (9 drift types, language/accent reported as not evaluated)

Drop-in module for backend/models/drift_models/ (see INTEGRATION_GUIDE.md section 3).

    detect_drift(reference_path: str, production_path: str) -> dict

`reference_path` / `production_path` are the extracted, already validated folders. The result follows the output contract of the guide:
overall / metrics / features / distributions / charts / plots / warnings / metadata (JSON-serializable, no NaN/Infinity). Failures raise an
exception whose message is meant for the user (unreadable data, too few samples, incompatible datasets, missing packages).

The detection code is copied from the Phase 1 notebook (audio section); the engine is in `_drift_core.py` (place it in the same folder).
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
AUDIO_EMBEDDER = None

# ----------------------------------------------------------------------------------------------------
# Definitions copied from the notebook
# ----------------------------------------------------------------------------------------------------

import scipy.signal as sps

from scipy.fft import dct

AUDIO_PERMS = 500

SR, CLIP_SEC = 16000, 1.5; CLIP_N = int(SR * CLIP_SEC)

SR, CLIP_SEC = 16000, 1.5; CLIP_N = int(SR * CLIP_SEC)

AUDIO_CFG = {"sample_rate": SR, "clip_seconds": CLIP_SEC, "frame": 512, "hop": 256, "n_mels": 32, "n_mfcc": 13, "f0_range_hz": [70, 400], "f0_voicing_threshold": 0.35, "mod_band_hz": [1.5, 8.0],
             "n_speakers": {"A": 70 if FAST_DEMO else 130, "B": 24 if FAST_DEMO else 40}, "clips_per_group": {"A": 8 if FAST_DEMO else 10, "B": 8}, "max_clips": 1500, "min_clip_rms": 1e-4, "group_block_clips": 8,
             "desc_names": ["clip_rms_db", "dyn_range_db", "peak_db", "centroid_hz", "rolloff85_hz", "rolloff95_hz", "bandwidth_hz", "flatness", "hf_ratio", "noise_floor_rel_db", "snr_est_db", "noise_flatness",
                            "dominant_freq_hz", "f0_median_hz", "mod_rate_hz", "clipping_frac", "dc_ratio"] + [f"mfcc{i}" for i in range(1, 13)]}

class AudioDataset:
    """Clips (n, CLIP_N) float32 in [-1, 1]. group_ids = speaker / file / source id."""
    def __init__(self, X, group_ids, name="", source="", warnings=None, n_dropped=0, meta=None):
        self.X = np.asarray(X, dtype=np.float32); self.group_ids = np.asarray(group_ids, dtype=np.int64)
        self.name, self.source, self.warnings, self.n_dropped, self.meta = name, source, list(warnings or []), n_dropped, dict(meta or {}); self.labels = None
    def __len__(self): return len(self.X)
    def subset(self, idx): idx = np.asarray(idx, dtype=int); return AudioDataset(self.X[idx], self.group_ids[idx], self.name, self.source, meta=self.meta)
    def with_X(self, X): return AudioDataset(np.clip(X, -1, 1), self.group_ids, self.name, self.source, meta=self.meta)

def _mel_fb(n_mels, n_fft, sr):
    mel = lambda f: 2595 * np.log10(1 + f / 700); inv = lambda m: 700 * (10 ** (m / 2595) - 1); pts = inv(np.linspace(mel(50), mel(sr / 2), n_mels + 2)); fr = np.arange(n_fft // 2 + 1) * sr / n_fft; fb = np.zeros((n_mels, len(fr)))
    for i in range(n_mels):
        l, c, r = pts[i:i + 3]; fb[i] = np.maximum(0, np.minimum((fr - l) / (c - l), (r - fr) / (r - c)))
    return fb

_MEL = _mel_fb(AUDIO_CFG["n_mels"], AUDIO_CFG["frame"], SR); _FREQS = np.arange(AUDIO_CFG["frame"] // 2 + 1) * SR / AUDIO_CFG["frame"]

_MEL = _mel_fb(AUDIO_CFG["n_mels"], AUDIO_CFG["frame"], SR); _FREQS = np.arange(AUDIO_CFG["frame"] // 2 + 1) * SR / AUDIO_CFG["frame"]

def audio_descriptors(X, chunk=48):
    X = np.asarray(X, dtype=np.float64); n, T = X.shape; fl, hp = AUDIO_CFG["frame"], AUDIO_CFG["hop"]; nfr = 1 + (T - fl) // hp; idx = np.arange(fl)[None, :] + hp * np.arange(nfr)[:, None]; win = np.hanning(fl); res = {}
    def put(k, v): res.setdefault(k, []).append(v)
    lo, hi = int(SR / AUDIO_CFG["f0_range_hz"][1]), int(SR / AUDIO_CFG["f0_range_hz"][0]); k50 = int(np.searchsorted(_FREQS, 50)); k4 = int(np.searchsorted(_FREQS, 4000))
    for s in range(0, n, chunk):
        x = X[s:s + chunk]; m = len(x); fr = x[:, idx]; S = np.abs(np.fft.rfft(fr * win, axis=-1)) ** 2 + 1e-12; tot = S.sum(-1); rms_f = np.sqrt((fr ** 2).mean(-1)); fdb = 20 * np.log10(rms_f + 1e-8)
        thr = np.median(fdb, 1, keepdims=True); act = (fdb >= thr).astype(float); wa = act / act.sum(1, keepdims=True)
        put("clip_rms_db", 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-8)); put("peak_db", 20 * np.log10(np.abs(x).max(1) + 1e-8)); put("dyn_range_db", np.percentile(fdb, 95, 1) - np.percentile(fdb, 10, 1))
        cen = (S * _FREQS).sum(-1) / tot; put("centroid_hz", (cen * wa).sum(1)); put("bandwidth_hz", (np.sqrt((S * (_FREQS[None, None] - cen[..., None]) ** 2).sum(-1) / tot) * wa).sum(1))
        cs = np.cumsum(S, -1)
        for p in (85, 95): put(f"rolloff{p}_hz", (_FREQS[np.argmax(cs >= (p / 100) * tot[..., None], -1)] * wa).sum(1))
        flat = np.exp(np.log(S).mean(-1)) / S.mean(-1); put("flatness", (flat * wa).sum(1)); put("hf_ratio", (S[..., k4:].sum(-1) / tot * wa).sum(1))
        p20 = np.percentile(fdb, 20, 1, keepdims=True); wq = (fdb <= p20).astype(float); wq /= wq.sum(1, keepdims=True); put("noise_flatness", (flat * wq).sum(1))
        put("noise_floor_rel_db", np.percentile(fdb, 5, 1) - fdb.max(1)); top = fdb >= np.percentile(fdb, 70, 1, keepdims=True); bot = fdb <= np.percentile(fdb, 10, 1, keepdims=True)
        put("snr_est_db", (fdb * top).sum(1) / top.sum(1) - (fdb * bot).sum(1) / bot.sum(1)); put("dominant_freq_hz", _FREQS[k50 + S.mean(1)[:, k50:].argmax(1)])
        ac = np.fft.irfft(S, axis=-1); ac = ac[..., :hi + 1] / (ac[..., :1] + 1e-12); seg = ac[..., lo:hi + 1]; best, lag = seg.max(-1), seg.argmax(-1) + lo; f0 = SR / lag; ok = (best > AUDIO_CFG["f0_voicing_threshold"]) & (act > 0)
        f0m = np.array([np.median(f0[i][ok[i]]) if ok[i].sum() >= 3 else np.nan for i in range(m)]); put("f0_median_hz", f0m)
        ef = np.sqrt((x[:, :(T // 128) * 128].reshape(m, -1, 128) ** 2).mean(-1)); ef = ef - ef.mean(1, keepdims=True); E = np.abs(np.fft.rfft(ef * np.hanning(ef.shape[1]), n=1024, axis=1)) ** 2; ff = np.arange(E.shape[1]) * (SR / 128) / 1024
        band = (ff >= AUDIO_CFG["mod_band_hz"][0]) & (ff <= AUDIO_CFG["mod_band_hz"][1]); put("mod_rate_hz", ff[band][E[:, band].argmax(1)]); put("mod_strength", E[:, band].max(1) / (E[:, (ff >= .5) & (ff <= 12)].sum(1) + 1e-12))
        put("clipping_frac", (np.abs(x) >= .99 * np.abs(x).max(1, keepdims=True)).mean(1)); put("dc_ratio", np.abs(x.mean(1)) / (np.sqrt((x ** 2).mean(1)) + 1e-8))
        lm = np.log(S @ _MEL.T + 1e-10); lmm = lm.mean(1); put("logmel_mean", lmm); put("logmel_std", lm.std(1)); put("shape", lmm - lmm.mean(1, keepdims=True)); mf = dct(lm, type=2, norm="ortho", axis=-1)[..., :AUDIO_CFG["n_mfcc"]].mean(1); put("mfcc_mean", mf)
    d = {k: np.concatenate(v) for k, v in res.items()}
    for i in range(1, 13): d[f"mfcc{i}"] = d["mfcc_mean"][:, i]
    return d

class YAMNetEmbedder:
    kind = "yamnet"
    def __init__(self):
        import tensorflow_hub as hub; self.model = hub.load("https://tfhub.dev/google/yamnet/1"); self.dim = 1024
    def __call__(self, X, d=None):
        return np.stack([self.model(np.asarray(x, np.float32))[1].numpy().mean(0) for x in X]).astype(np.float32)

class LogMelStatsEmbedder:
    kind = "logmel_stats"; dim = 2 * AUDIO_CFG["n_mels"]
    def __call__(self, X, d=None):
        d = d or audio_descriptors(X); return np.concatenate([d["logmel_mean"], d["logmel_std"]], 1).astype(np.float32)

def make_audio_embedder(prefer_yamnet):
    if prefer_yamnet:
        try:
            e = YAMNetEmbedder(); e(np.zeros((1, CLIP_N), np.float32)); return e, None
        except Exception as ex: return LogMelStatsEmbedder(), f"YAMNet could not be loaded ({type(ex).__name__}: {str(ex)[:80]}); the deterministic log-mel statistics embedding is used instead."
    return LogMelStatsEmbedder(), None

class AudioEncoder:
    """features = [frozen embedding | reference-standardised acoustic descriptors]. `fit_norm` uses only the reference clips."""
    def __init__(self, embedder): self.embedder = embedder; self.norm = None
    @staticmethod
    def _dmat(d): return np.stack([d[k] for k in AUDIO_CFG["desc_names"]], 1)
    def fit_norm(self, d):
        F = self._dmat(d); mu = np.nanmean(F, 0); sd = np.nanstd(F, 0) + 1e-6; self.norm = {"mu": mu, "sd": sd}; return self
    def transform(self, X, d):
        F = self._dmat(d); F = np.where(np.isnan(F), self.norm["mu"][None, :], F); F = np.clip((F - self.norm["mu"]) / self.norm["sd"], -10, 10)
        return np.concatenate([self.embedder(X, d), F], 1).astype(np.float32)
    @property
    def dim(self): return self.embedder.dim + len(AUDIO_CFG["desc_names"])
    def signature(self): return f"audio_{self.embedder.kind}{self.embedder.dim}+desc{len(AUDIO_CFG['desc_names'])}|sr={SR}|clip={CLIP_SEC}"

def audio_prepare_pair(ref_ds, prod_ds, ref_name, prod_name):
    dr, dp = audio_descriptors(ref_ds.X), audio_descriptors(prod_ds.X); enc = AudioEncoder(AUDIO_EMBEDDER).fit_norm(dr)
    mk = lambda ds, d, nm: Prepared(nm, enc.transform(ds.X, d), ds.group_ids, "clips", raw={"X": ds.X, "d": d}, warnings=[f"[{nm}] {w}" for w in ds.warnings], n_dropped=ds.n_dropped, meta={"schema_signature": enc.signature()})
    return mk(ref_ds, dr, ref_name), mk(prod_ds, dp, prod_name)

def audio_stats(ref, prod, seed):
    dr, dp = ref.raw["d"], prod.raw["d"]; G = (ref.groups, prod.groups); feats = []
    num = lambda nm, key, t: feats.append(numeric_feature_result(nm, dr[key], dp[key], t, groups=G))
    for k in ("clip_rms_db", "dyn_range_db", "peak_db"): num(k, k, "volume_energy_drift")
    for k in ("f0_median_hz", "dominant_freq_hz"): num(k, k, "frequency_drift")
    for k in ("centroid_hz", "rolloff85_hz", "bandwidth_hz", "flatness"): num(k, k, "spectral_drift")
    for k in ("noise_floor_rel_db", "snr_est_db", "noise_flatness"): num(k, k, "background_noise_drift")
    num("mod_rate_hz", "mod_rate_hz", "speech_rate_drift")
    for k in ("clipping_frac", "rolloff95_hz", "hf_ratio", "dc_ratio"): num(k, k, "audio_quality_drift")
    nr, npd = len(dr["shape"]), len(dp["shape"]); rng = np.random.default_rng(seed + 6); ia, ib = rng.choice(nr, min(nr, 300), replace=False), rng.choice(npd, min(npd, 300), replace=False)
    es, _ = embedding_feature_results("logmel_spectral_shape", dr["shape"][ia], dp["shape"][ib], seed, n_perm=AUDIO_PERMS, with_pcs=False, drift_type="spectral_drift", groups=(ref.groups[ia], prod.groups[ib])); feats += es
    mf = lambda d: d["mfcc_mean"][:, 1:13]; es, _ = embedding_feature_results("mfcc_timbre_clip_means", mf(dr)[ia], mf(dp)[ib], seed + 1, n_perm=AUDIO_PERMS, n_pc=2, with_pcs=True, drift_type="speaker_drift", groups=(ref.groups[ia], prod.groups[ib])); feats += es
    methods = {"volume_energy_drift": "clip RMS (dBFS), frame dynamic range, peak level: KS, PSI, Wasserstein (group-permutation p-values)", "frequency_drift": "median F0 (autocorrelation, 70-400 Hz, loudest voiced frames) and dominant spectral peak: KS, PSI, Wasserstein",
               "spectral_drift": "spectral centroid / 85% roll-off / bandwidth / flatness (KS...) + MMD on the level-free log-mel spectral shape", "background_noise_drift": "noise floor relative to peak, SNR estimate (loud vs quiet frames), flatness of the quietest frames",
               "speech_rate_drift": "peak of the 1.5-8 Hz modulation spectrum of the loudness envelope (syllable / event rate proxy)", "speaker_drift": "PROXY: MMD + principal components of the clip-mean MFCC 1-12 (vocal timbre); not speaker identification",
               "audio_quality_drift": "clipping fraction, 95% roll-off, high-frequency energy share, DC offset: KS, PSI, Wasserstein"}
    metrics = {}
    for k in ("clip_rms_db", "snr_est_db", "centroid_hz", "rolloff95_hz", "mod_rate_hz", "f0_median_hz", "clipping_frac", "noise_floor_rel_db"):
        metrics[f"audio_{k}_mean_ref"], metrics[f"audio_{k}_mean_prod"] = float(np.nanmean(dr[k])) if np.isfinite(dr[k]).any() else None, float(np.nanmean(dp[k])) if np.isfinite(dp[k]).any() else None
    metrics["audio_f0_detected_share_ref"], metrics["audio_f0_detected_share_prod"] = float(np.isfinite(dr["f0_median_hz"]).mean()), float(np.isfinite(dp["f0_median_hz"]).mean())
    warns = ["Clips of one file/speaker/source are correlated: statistical-test p-values come from permutations of whole groups (effective sample size = number of groups)."]
    if np.isfinite(dr["f0_median_hz"]).mean() < .3: warns.append("Little voiced/harmonic content was found in the reference clips: the F0, speech-rate and speaker detectors are not meaningful for non-speech audio.")
    return {"features": feats, "metrics": metrics, "warnings": warns, "not_evaluated": [{"drift_type": "language_accent_drift", "reason": "requires a language/accent-identification model, which is not bundled in this notebook; no proxy is used for it"}],
            "methods": methods, "viz": {"dr": dr, "dp": dp, "R": ref.raw["X"], "P": prod.raw["X"]}}

def plot_audio(ref, prod, rec, art, prefix, show=False):
    """User-facing figures: waveforms + spectrograms of example clips, descriptor distributions, mean spectra, timbre projection."""
    paths = [plot_summary(rec, art, ref, prod, f"{prefix}_summary.png", show)]; v = art.get("viz") or {}
    if not v: return paths
    R, P, dr, dp = v["R"], v["P"], v["dr"], v["dp"]; rng = np.random.default_rng(0); fin = lambda a: np.asarray(a)[np.isfinite(a)]
    fig, ax = plt.subplots(2, 2, figsize=(15, 7), constrained_layout=True, gridspec_kw={"height_ratios": [1, 1.6]})
    for j, (X, nm, c) in enumerate(((R, "reference", REF_COLOR), (P, "production", PROD_COLOR))):
        x = X[int(rng.integers(len(X)))]; ax[0, j].plot(np.arange(len(x)) / SR, x, color=c, lw=.6); ax[0, j].set_ylim(-1, 1); ax[0, j].set_title(f"Example clip waveform - {nm}", fontsize=10); ax[0, j].set_xlabel("time (s)"); ax[0, j].set_ylabel("amplitude")
        f, t, S = sps.spectrogram(x, SR, nperseg=512, noverlap=384); ax[1, j].pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-110, vmax=-30, cmap="magma"); ax[1, j].set_ylim(0, 8000); ax[1, j].set_title(f"Spectrogram (dB) - {nm}", fontsize=10); ax[1, j].set_xlabel("time (s)"); ax[1, j].set_ylabel("frequency (Hz)"); ax[1, j].grid(False)
    fig.suptitle(f"Audio - random example clips: {rec['reference_dataset']} (reference) vs {rec['production_dataset']} (production)", fontsize=11); paths.append(save_fig(fig, f"{prefix}_examples.png", show))
    keys = [("clip_rms_db", "clip RMS (dBFS)"), ("dyn_range_db", "dynamic range (dB)"), ("f0_median_hz", "median F0 (Hz)"), ("dominant_freq_hz", "dominant frequency (Hz)"), ("centroid_hz", "spectral centroid (Hz)"), ("rolloff95_hz", "95% roll-off (Hz)"),
            ("snr_est_db", "SNR estimate (dB)"), ("noise_floor_rel_db", "noise floor rel. to peak (dB)"), ("mod_rate_hz", "modulation rate (Hz)"), ("flatness", "spectral flatness"), ("clipping_frac", "clipping fraction"), ("hf_ratio", "energy share > 4 kHz")]
    fig, axes = plt.subplots(3, 4, figsize=(20, 11), constrained_layout=True)
    for a, (k, lab) in zip(axes.ravel(), keys): hist_compare(a, fin(dr[k]), fin(dp[k]), lab, lab)
    fig.suptitle("Audio - descriptor distributions (reference vs production)", fontsize=11); paths.append(save_fig(fig, f"{prefix}_distributions.png", show))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True); cf = np.sqrt(_MEL.sum(1) * 0 + 1) * 0; mel_hz = (_MEL * _FREQS).sum(1) / _MEL.sum(1)
    for d, c, nm in ((dr, REF_COLOR, "reference"), (dp, PROD_COLOR, "production")): m, s = d["shape"].mean(0), d["shape"].std(0); ax[0].plot(mel_hz, m, color=c, label=nm); ax[0].fill_between(mel_hz, m - s, m + s, color=c, alpha=.15)
    ax[0].set_xscale("log"); ax[0].set_xlabel("mel-band centre frequency (Hz)"); ax[0].set_ylabel("level relative to clip mean (log power)"); ax[0].set_title("Mean spectral shape (+-1 sd)", fontsize=10); ax[0].legend()
    M = np.vstack([dr["mfcc_mean"][:, 1:13], dp["mfcc_mean"][:, 1:13]]); pc = PCA(2, random_state=0).fit_transform((M - M.mean(0)) / (M.std(0) + 1e-9)); nr = len(dr["mfcc_mean"])
    ax[1].scatter(pc[:nr, 0], pc[:nr, 1], s=9, alpha=.55, c=REF_COLOR, label="reference"); ax[1].scatter(pc[nr:, 0], pc[nr:, 1], s=9, alpha=.55, c=PROD_COLOR, label="production"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].set_title("Timbre: clip-mean MFCC 1-12 (PCA)", fontsize=10); ax[1].legend()
    paths.append(save_fig(fig, f"{prefix}_spectrum_timbre.png", show)); return paths

AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}

def _read_audio(path):
    errs = []
    sf = optional_import("soundfile", "soundfile")
    if sf is not None:
        try: x, sr = sf.read(str(path), dtype="float32", always_2d=True); return x.mean(1), int(sr)
        except Exception as e: errs.append(f"soundfile: {str(e)[:60]}")
    if Path(path).suffix.lower() == ".wav":
        try:
            from scipy.io import wavfile
            sr, x = wavfile.read(str(path)); x = x.astype(np.float32) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1.0); return (x.mean(1) if x.ndim > 1 else x), int(sr)
        except Exception as e: errs.append(f"wavfile: {str(e)[:60]}")
    lb = optional_import("librosa", "librosa")
    if lb is not None:
        try: x, sr = lb.load(str(path), sr=None, mono=True); return x.astype(np.float32), int(sr)
        except Exception as e: errs.append(f"librosa: {str(e)[:60]}")
    raise ValueError("; ".join(errs) or "no audio reader available")

def _collect_audio_files(source, role, v):
    items = list(source) if isinstance(source, (list, tuple)) else [source]; files, ignored = [], 0
    for it in items:
        p = Path(it)
        if not p.exists(): v.error(f"{role}: path does not exist: {p}"); continue
        if p.is_dir(): found = sorted(q for q in p.rglob("*") if q.is_file()); files += [q for q in found if q.suffix.lower() in AUDIO_EXTS]; ignored += sum(q.suffix.lower() not in AUDIO_EXTS for q in found)
        elif p.suffix.lower() == ".zip":
            try:
                d = DATA_DIR / "audio_uploads" / f"{role}_{p.stem}"; safe_extract_zip(p, d); found = sorted(q for q in d.rglob("*") if q.is_file()); files += [q for q in found if q.suffix.lower() in AUDIO_EXTS]; ignored += sum(q.suffix.lower() not in AUDIO_EXTS for q in found)
            except Exception as e: v.error(f"{role}: cannot open zip {p.name}: {str(e)[:100]}")
        elif p.suffix.lower() in AUDIO_EXTS: files.append(p)
        else: v.error(f"{role}: unsupported file type {p.suffix!r} ({p.name}); use {sorted(AUDIO_EXTS)} or a folder / zip")
    return files, ignored

def load_audio_dataset(source, name=None, labels_csv=None, file_col="file", speaker_col="speaker", max_clips_per_file=20, max_clips=None, role="dataset", seed=SEED):
    """Load + validate audio -> AudioDataset of 1.5 s clips @ 16 kHz. Raises DatasetValidationError listing every problem."""
    if isinstance(source, AudioDataset): return source
    v = Validation(); files, ignored = _collect_audio_files(source, role, v); v.raise_if_errors(role)
    if not files: raise DatasetValidationError(f"{role}: no audio files ({sorted(AUDIO_EXTS)}) found in {source}" + (f" ({ignored} other files ignored)" if ignored else ""), role)
    spk = {}
    if labels_csv is not None:
        try:
            lab = pd.read_csv(labels_csv) if not isinstance(labels_csv, pd.DataFrame) else labels_csv
            for c in (file_col, speaker_col):
                if c not in lab.columns: v.error(f"{role}: labels file has no column {c!r}; columns: {list(lab.columns)[:10]}")
            v.raise_if_errors(role)
            for f_, s_ in zip(lab[file_col].astype(str), lab[speaker_col].astype(str)): spk[Path(f_).name] = s_; spk[Path(f_).stem] = s_
        except DatasetValidationError: raise
        except Exception as e: raise DatasetValidationError(f"{role}: cannot read labels_csv: {type(e).__name__}: {str(e)[:100]}", role)
    clips, grp, bad, warns, srs, short, silent, dropped = [], [], [], [], set(), 0, 0, 0; nomap = 0; rng = np.random.default_rng(seed)
    for f in files:
        try:
            x, sr = _read_audio(f)
            if len(x) == 0 or not np.isfinite(x).all(): raise ValueError("empty or non-finite samples")
        except Exception as e: bad.append(f"{f.name}: {str(e)[:70]}"); continue
        srs.add(sr)
        if sr != SR: g = math.gcd(SR, sr); x = sps.resample_poly(x, SR // g, sr // g).astype(np.float32)
        if np.abs(x).max() > 1.0: x = np.clip(x, -1, 1); warns.append(f"{role}: {f.name} exceeds full scale and was clipped to [-1, 1]")
        if len(x) < CLIP_N:
            if len(x) < .5 * CLIP_N: short += 1; continue
            x = np.pad(x, (0, CLIP_N - len(x)))
        starts = np.arange(0, len(x) - CLIP_N + 1, CLIP_N); starts = starts[np.unique(np.linspace(0, len(starts) - 1, min(len(starts), max_clips_per_file)).astype(int))]
        key = spk.get(f.name, spk.get(f.stem)) if spk else None; nomap += int(spk != {} and key is None); key = key or f.stem
        for s0 in starts:
            c = x[s0:s0 + CLIP_N]
            if np.sqrt(np.mean(c ** 2)) < AUDIO_CFG["min_clip_rms"]: silent += 1; continue
            clips.append(c); grp.append(hash_int(key.encode()) % (10 ** 9))
    if bad: warns.append(f"{role}: {len(bad)} unreadable files were skipped (e.g. {bad[:2]})"); dropped += len(bad)
    if short: warns.append(f"{role}: {short} files shorter than {CLIP_SEC / 2:.2f} s were skipped")
    if silent: warns.append(f"{role}: {silent} silent clips were dropped")
    if nomap: warns.append(f"{role}: {nomap} files are not in labels_csv; their file name is used as group")
    if ignored: warns.append(f"{role}: {ignored} non-audio files were ignored")
    if srs - {SR}: warns.append(f"{role}: sample rates {sorted(srs)} Hz were resampled to {SR} Hz" + (f"; content above {min(srs) // 2} Hz does not exist in the original recording (appears as bandwidth/spectral drift)" if min(srs) < SR else ""))
    if not clips: raise DatasetValidationError([f"{role}: no usable clips; unreadable files: {bad[:3]}" if bad else f"{role}: no usable clips (all files too short or silent)"], role)
    if len(clips) < MIN_SAMPLES: raise DatasetValidationError(f"{role}: only {len(clips)} usable clips of {CLIP_SEC} s; at least {MIN_SAMPLES} are required (provide more or longer files)", role)
    X, grp = np.asarray(clips, np.float32), np.asarray(grp, np.int64)
    if np.unique(grp).size < 4: grp = np.arange(len(X)) // AUDIO_CFG["group_block_clips"]; warns.append(f"{role}: fewer than 4 files/speakers; consecutive blocks of {AUDIO_CFG['group_block_clips']} clips are used as groups (provide more files or a speaker column for a stricter held-out evaluation)")
    mx = max_clips or AUDIO_CFG["max_clips"]
    if len(X) > mx: sel = np.sort(rng.choice(len(X), mx, replace=False)); X, grp = X[sel], grp[sel]; warns.append(f"{role}: subsampled {mx} clips")
    return AudioDataset(X, grp, name or role, str(source) if not isinstance(source, (list, tuple)) else "file list", warns, dropped, meta={"files": len(files), "sample_rates": sorted(srs)})

# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


LIMITATIONS = ["Audio is converted to mono 16 kHz and cut into 1.5 s clips (up to 20 per file); clips of one file or speaker are one group in the held-out evaluation.",
               "speech_rate_drift and speaker_drift are proxies (loudness-modulation rate; clip-mean MFCC timbre) and are only meaningful for speech-like material.",
               "language_accent_drift is not evaluated (no language/accent-identification model is bundled)."]

def _labels_csv(root):
    for f in find_files(root, {".csv"}):
        try:
            cols = set(pd.read_csv(f, nrows=2).columns)
            if {"file", "speaker"} <= cols: return str(f)
        except Exception: pass
    return None

def _init_audio():
    global AUDIO_EMBEDDER
    if AUDIO_EMBEDDER is None:
        old = socket.getdefaulttimeout(); socket.setdefaulttimeout(25)
        try: AUDIO_EMBEDDER, w = make_audio_embedder(not OFFLINE_STUB_ENCODERS)
        finally: socket.setdefaulttimeout(old)
        AUDIO_ENC_WARN[:] = [w] if w else ([] if AUDIO_EMBEDDER.kind == "yamnet" else ["DRIFT_ENCODER=light: the deterministic log-mel statistics embedding is used instead of YAMNet."])
    return AUDIO_EMBEDDER
AUDIO_ENC_WARN = []

def _detect(reference_path, production_path):
    warns, issues, ds = [], [], {}; _init_audio()
    for role, path in (("reference", reference_path), ("production", production_path)):
        try: ds[role] = load_audio_dataset(Path(path), role, _labels_csv(path), "file", "speaker", 20, max_samples(800), role, SEED)
        except DatasetValidationError as e: issues += e.issues
    if issues: raise DatasetValidationError(issues, "audio inputs")
    a, b = ds["reference"], ds["production"]
    if len(set(x.tobytes() for x in a.X[:, :200]) & set(x.tobytes() for x in b.X[:, :200])) > .5 * min(len(a), len(b)):
        raise DatasetValidationError("most clips are byte-identical in the reference and the production data; compare different recordings")
    ref_p, prod_p = audio_prepare_pair(a, b, "reference", "production"); dim = ref_p.features.shape[1]
    det = DriftDetector("audio", {"name": AUDIO_EMBEDDER.kind, "kind": f"{AUDIO_EMBEDDER.kind} ({AUDIO_EMBEDDER.dim}-d) + {len(AUDIO_CFG['desc_names'])} acoustic descriptors", "frozen": True, "dim": dim}, dim, "encoded_clips",
                        schema_signature=ref_p.meta.get("schema_signature"), embedding_drift_type="embedding_drift", preprocessing={**AUDIO_CFG, "embedder": AUDIO_EMBEDDER.kind})
    rec, plots, pwarn = run_pair(det, ref_p, prod_p, audio_stats, plot_audio, "audio", user_meta("audio", {"sample_rate": SR, "clip_seconds": CLIP_SEC, "embedder": AUDIO_EMBEDDER.kind}),
                                 warns + AUDIO_ENC_WARN, n_perm=AUDIO_PERMS)
    v = det.last_artifacts.get("viz") or {}; dist = []
    if v:
        for k, lab in (("clip_rms_db", "clip RMS level (dBFS)"), ("centroid_hz", "spectral centroid (Hz)"), ("f0_median_hz", "median fundamental frequency (Hz)"), ("snr_est_db", "SNR estimate (dB)"), ("mod_rate_hz", "modulation (speech-rate proxy) Hz")):
            dist.append(hist_distribution(lab, v["dr"][k], v["dp"][k]))
    return to_contract(rec, plots, dist, pwarn, method=f"MLP domain classifier on {AUDIO_EMBEDDER.kind} embeddings + acoustic descriptors; volume, frequency, spectral, background-noise, speech-rate, speaker-timbre, "
                       "audio-quality and embedding tests", limitations=LIMITATIONS, extra_metadata={"embedder": AUDIO_EMBEDDER.kind, "sample_rate": SR, "clip_seconds": CLIP_SEC})

def detect_drift(reference_path: str, production_path: str) -> dict:
    """Compare a reference and a production dataset. Returns the integration-guide dict; raises ValueError with a user-readable message on invalid input."""
    with DRIFT_LOCK:
        set_global_seed(SEED)
        try: return _detect(str(reference_path), str(production_path))
        except DatasetValidationError as e: raise ValueError(str(e)) from None
