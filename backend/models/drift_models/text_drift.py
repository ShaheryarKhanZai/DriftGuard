"""text_drift.py - text data drift detection (8 drift types)

Drop-in module for backend/models/drift_models/ (see INTEGRATION_GUIDE.md section 3).

    detect_drift(reference_path: str, production_path: str) -> dict

`reference_path` / `production_path` are the extracted, already validated folders. The result follows the output contract of the guide:
overall / metrics / features / distributions / charts / plots / warnings / metadata (JSON-serializable, no NaN/Infinity). Failures raise an
exception whose message is meant for the user (unreadable data, too few samples, incompatible datasets, missing packages).

The detection code is copied from the Phase 1 notebook (text section); the engine is in `_drift_core.py` (place it in the same folder).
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
TXT_CACHE = None
TXT_ENC = None

# ----------------------------------------------------------------------------------------------------
# Definitions copied from the notebook
# ----------------------------------------------------------------------------------------------------

from sklearn.feature_extraction.text import HashingVectorizer

import unicodedata

_VADER = optional_import("vaderSentiment.vaderSentiment", "vaderSentiment")

_SENT = _VADER.SentimentIntensityAnalyzer() if _VADER is not None else None

_LANGDETECT = optional_import("langdetect")

if _LANGDETECT is not None:
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0                      # deterministic language ID

_SENT_CACHE, _LANG_CACHE, _SCRIPT_CACHE = {}, {}, {}

def sentiment_scores(texts):
    """VADER compound score in [-1, 1] per document (cached)."""
    out = np.empty(len(texts))
    for i, t in enumerate(texts):
        if t not in _SENT_CACHE: _SENT_CACHE[t] = _SENT.polarity_scores(t)["compound"]
        out[i] = _SENT_CACHE[t]
    return out

def language_ids(texts):
    out = []
    for t in texts:
        if t not in _LANG_CACHE:
            try: _LANG_CACHE[t] = detect_langs(t)[0].lang
            except Exception: _LANG_CACHE[t] = "unknown"
        out.append(_LANG_CACHE[t])
    return np.array(out)

def dominant_scripts(texts):
    out = []
    for t in texts:
        if t not in _SCRIPT_CACHE:
            c = Counter()
            for ch in t:
                if ch.isalpha():
                    try: c[unicodedata.name(ch).split()[0]] += 1
                    except ValueError: c["UNKNOWN"] += 1
            _SCRIPT_CACHE[t] = c.most_common(1)[0][0] if c else "NONE"
        out.append(_SCRIPT_CACHE[t])
    return np.array(out)

TXT_CFG = {"encoder": "sentence-transformers/all-MiniLM-L6-v2", "max_length": 128, "batch_size": 64,
           "pooling": "mean", "normalize": "l2", "dedupe_exact_duplicates": True, "min_docs": MIN_SAMPLES}

class HFTextEncoder:
    def __init__(self, name, max_length, device):
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(name); self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device, self.max_length, self.dim = device, max_length, int(self.model.config.hidden_size)
        self.info = {"name": name, "kind": "pretrained_transformer_mean_pool", "max_length": max_length, "dim": self.dim, "frozen": True}
    @torch.no_grad()
    def encode_batch(self, texts):
        t = self.tok(list(texts), padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
        h = self.model(**t).last_hidden_state; m = t["attention_mask"].unsqueeze(-1).float()
        e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=1)
        return e.cpu().numpy()

class HashTextEncoder:
    """OFFLINE TESTING STAND-IN (not a language model): hashed char/word n-grams + fixed random projection."""
    def __init__(self, dim=384):
        self.dim = dim; self.cv = HashingVectorizer(n_features=2 ** 14, analyzer="char_wb", ngram_range=(2, 4), alternate_sign=False, norm="l2")
        self.wv = HashingVectorizer(n_features=2 ** 14, analyzer="word", alternate_sign=False, norm="l2")
        self.P = np.random.default_rng(0).normal(size=(2 ** 15, dim)).astype(np.float32) / math.sqrt(dim)
        self.info = {"name": "OFFLINE_STUB_hashing_ngram_projection", "kind": "stub_for_offline_testing", "dim": dim, "frozen": True}
    def encode_batch(self, texts):
        import scipy.sparse as sp
        X = sp.hstack([self.cv.transform(texts), self.wv.transform(texts)]).tocsr()
        E = X @ self.P; E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9); return np.asarray(E, np.float32)

class TextDataset:
    """Texts + optional labels. `group_ids` identify independent units (hash of the original text)."""
    def __init__(self, texts, labels=None, group_ids=None, name="", source="", warnings=None, n_dropped=0):
        self.texts = list(texts); self.labels = None if labels is None else np.asarray(labels)
        self.group_ids = (np.array([hash_int(t.encode("utf-8", "ignore")) for t in self.texts], dtype=np.int64)
                          if group_ids is None else np.asarray(group_ids, dtype=np.int64))
        self.name, self.source, self.warnings, self.n_dropped = name, source, list(warnings or []), n_dropped
    def __len__(self): return len(self.texts)
    def subset(self, idx):
        idx = np.asarray(idx, dtype=int)
        return TextDataset([self.texts[i] for i in idx], None if self.labels is None else self.labels[idx], self.group_ids[idx], self.name, self.source)

def text_prepare(ds, dataset_id):
    v = Validation()
    if len(ds) < MIN_SAMPLES: v.error(f"{dataset_id}: only {len(ds)} valid documents; at least {MIN_SAMPLES} are required.")
    v.raise_if_errors("text dataset")
    keys = [stable_hash(t, n=16) for t in ds.texts]
    feats = TXT_CACHE.extract(ds.texts, keys, TXT_ENC.encode_batch, TXT_CFG["batch_size"], desc=f"embedding {dataset_id}")
    warns = [f"[{dataset_id}] {w}" for w in ds.warnings]
    n_long = sum(len(t.split()) > TXT_CFG["max_length"] * 0.75 for t in ds.texts)
    if n_long > 0.2 * len(ds): warns.append(f"[{dataset_id}] {n_long} of {len(ds)} documents exceed ~{TXT_CFG['max_length']} tokens and are truncated by the encoder.")
    return Prepared(dataset_id, feats, ds.group_ids, "documents", raw={"texts": ds.texts}, warnings=warns, n_dropped=ds.n_dropped)

def prepare_text_pair(ref_ds, prod_ds, ref_name, prod_name):
    return text_prepare(ref_ds, ref_name), text_prepare(prod_ds, prod_name)

_tok = re.compile(r"(?u)\b\w+\b")

def _tokens(t): return _tok.findall(t.lower())

_sent_split = re.compile(r"(?<=[.!?])\s+|\n+"); _url = re.compile(r"https?://|www\.")

_sent_split = re.compile(r"(?<=[.!?])\s+|\n+"); _url = re.compile(r"https?://|www\.")

TXT_PERMS = 500

_STAT_TYPE = {"n_chars": "text_length_drift", "n_words": "text_length_drift", "non_ascii_ratio": "language_drift"}

_STAT_TYPE.update({k: "structural_drift" for k in ["n_sentences", "avg_sentence_words", "avg_word_length", "uppercase_ratio", "digit_ratio",
                                                   "punctuation_ratio", "n_lines", "url_count", "bullet_line_ratio", "ends_with_terminal_punct"]})

def text_scalar_stats(texts):
    out = {k: np.zeros(len(texts)) for k in _STAT_TYPE}; punct = set(string.punctuation)
    for i, t in enumerate(texts):
        L = max(len(t), 1); w = t.split(); letters = max(sum(c.isalpha() for c in t), 1)
        sents = [x for x in _sent_split.split(t) if x.strip()]; lines = [x for x in t.split("\n") if x.strip()]
        out["n_chars"][i] = len(t); out["n_words"][i] = len(w)
        out["non_ascii_ratio"][i] = sum(ord(c) > 127 for c in t) / L
        out["n_sentences"][i] = len(sents); out["avg_sentence_words"][i] = len(w) / max(len(sents), 1)
        out["avg_word_length"][i] = np.mean([len(x) for x in w]) if w else 0.0
        out["uppercase_ratio"][i] = sum(c.isupper() for c in t) / letters; out["digit_ratio"][i] = sum(c.isdigit() for c in t) / L
        out["punctuation_ratio"][i] = sum(c in punct for c in t) / L; out["n_lines"][i] = len(lines); out["url_count"][i] = len(_url.findall(t))
        out["bullet_line_ratio"][i] = sum(x.lstrip()[:1] in ("\u2022", "-", "*") for x in lines) / max(len(lines), 1)
        out["ends_with_terminal_punct"][i] = float(t.rstrip()[-1:] in ".!?") if t.strip() else 0.0
    return out

def text_stats(ref, prod, seed):
    """One detector per text drift type. Returns feature-level results + numeric metrics + arrays for user-facing plots."""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.decomposition import NMF
    tr, tp = ref.raw["texts"], prod.raw["texts"]; feats, metrics, warns, not_eval, viz = [], {}, [], [], {}
    methods = {
        "text_length_drift": "KS / PSI / Wasserstein on characters and words per document",
        "structural_drift": "KS / PSI / Wasserstein on sentence count & length, punctuation, casing, digit ratio, line breaks, URLs, bullet lines, terminal punctuation",
        "vocabulary_drift": "unigram Jensen-Shannon divergence (score = sqrt(max(JS - permutation-null mean, 0)), permutation p-value) and out-of-vocabulary rate vs a held-out half of the reference vocabulary (KS)",
        "semantic_drift": "nearest-neighbour novelty in embedding space: share of production embeddings whose best cosine similarity to the reference is below the 5th percentile of reference leave-one-out similarities (one-sided binomial test vs 5%); score = (rate-0.05)/0.95",
        "topic_drift": "TF-IDF + NMF topics fitted on the reference; dominant-topic distribution compared with chi-square / TVD / JS ('__none__' = no reference vocabulary overlap)"}
    # --- length / structure / language ratio (KS) ---
    sr, sp = text_scalar_stats(tr), text_scalar_stats(tp)
    for k in sr: feats.append(numeric_feature_result(f"text:{k}", sr[k], sp[k], _STAT_TYPE[k]))
    viz.update(n_words=(sr["n_words"], sp["n_words"]), n_sentences=(sr["n_sentences"], sp["n_sentences"]))
    # --- vocabulary drift ---
    try:
        cv = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", max_features=6000)
        X = cv.fit_transform(list(tr) + list(tp)).astype(np.float64).tocsr(); XT = X.T.tocsr()
        total = np.asarray(X.sum(0)).ravel(); n_a = len(tr); n = X.shape[0]
        def _js(ia, ib):
            ind = np.zeros(n); ind[ia] = 1.0; ca = XT @ ind
            return js_divergence(ca, total - ca)
        js, null, pval = permutation_test(_js, n_a, len(tp), seed, TXT_PERMS)
        score = math.sqrt(max(js - float(null.mean()), 0.0))
        feats.append(_entry("text:unigram_distribution", "embedding", score, pval, {"js_divergence": js, "js_permutation_null_mean": float(null.mean()),
                      "vocabulary_size_pooled": X.shape[1]}, "vocabulary_drift",
                      "sqrt(max(JS divergence (base 2) of unigram counts - permutation-null mean, 0)); permutation p-value"))
        ca = np.asarray(X[:n_a].sum(0)).ravel(); cb = np.asarray(X[n_a:].sum(0)).ravel()
        viz["vocab"] = {"words": cv.get_feature_names_out(), "ref": ca, "prod": cb}
        metrics.update(text_unigram_js_divergence=js, text_unigram_js_permutation_null_mean=float(null.mean()), text_unigram_js_excess=js - float(null.mean()))
    except ValueError as e:
        not_eval.append({"drift_type": "vocabulary_drift", "reason": f"unigram comparison failed ({str(e)[:80]})"})
    perm = np.random.default_rng(seed).permutation(len(tr)); half = len(tr) // 2
    A, B = [tr[i] for i in perm[:half]], [tr[i] for i in perm[half:]]
    vocab = set(w for t in A for w in _tokens(t))
    def oov(texts):
        r = np.zeros(len(texts))
        for i, t in enumerate(texts):
            tk = _tokens(t); r[i] = sum(w not in vocab for w in tk) / len(tk) if tk else 0.0
        return r
    oB, oP = oov(B), oov(tp)
    feats.append(numeric_feature_result("text:oov_rate_vs_reference_vocab", oB, oP, "vocabulary_drift"))
    metrics.update(text_oov_rate_ref_heldout_half=float(oB.mean()), text_oov_rate_prod=float(oP.mean()),
                   text_mean_words_ref=float(sr["n_words"].mean()), text_mean_words_prod=float(sp["n_words"].mean()))
    # --- semantic drift (embedding-space novelty) ---
    rng = np.random.default_rng(seed + 11); Xr, Xp = ref.features, prod.features
    Xr = Xr[rng.choice(len(Xr), min(len(Xr), 1500), replace=False)]; Xp = Xp[rng.choice(len(Xp), min(len(Xp), 1500), replace=False)]
    Xr = Xr / np.maximum(np.linalg.norm(Xr, axis=1, keepdims=True), 1e-12); Xp = Xp / np.maximum(np.linalg.norm(Xp, axis=1, keepdims=True), 1e-12)
    S = Xr @ Xr.T; np.fill_diagonal(S, -np.inf); nn_ref = S.max(1); nn_prod = (Xp @ Xr.T).max(1); thr = float(np.percentile(nn_ref, 5))
    k_nov = int((nn_prod < thr).sum()); rate = k_nov / len(nn_prod)
    feats.append(_entry("text:nearest_neighbour_novelty", "embedding", max(0.0, (rate - 0.05) / 0.95), st.binomtest(k_nov, len(nn_prod), 0.05, alternative="greater").pvalue,
                        {"novelty_rate": rate, "expected_rate_under_no_drift": 0.05, "similarity_threshold": thr, "nn_similarity_mean_ref": float(nn_ref.mean()),
                         "nn_similarity_mean_prod": float(nn_prod.mean()), "nn_similarity_ks": float(st.ks_2samp(nn_ref, nn_prod).statistic)},
                        "semantic_drift", "(share of production items with reference-nearest-neighbour similarity below the reference 5th percentile - 0.05)/0.95"))
    metrics.update(semantic_novelty_rate=rate, semantic_nn_similarity_mean_ref=float(nn_ref.mean()), semantic_nn_similarity_mean_prod=float(nn_prod.mean()))
    # --- topic drift ---
    try:
        tf = TfidfVectorizer(max_features=4000, stop_words="english", min_df=2, sublinear_tf=True); Tr = tf.fit_transform(tr)
        k = int(min(8, max(2, len(tr) // 25))); nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=300)
        Wr = nmf.fit_transform(Tr); Tp = tf.transform(tp); Wp = nmf.transform(Tp)
        lab = lambda W, T: np.where(np.asarray(T.getnnz(axis=1)).ravel() > 0, np.char.add("T", W.argmax(1).astype(str)), "__none__")
        dr, dp = lab(Wr, Tr), lab(Wp, Tp)
        e = categorical_feature_result("text:dominant_topic", dr, dp, drift_type="topic_drift")
        e["metrics"]["share_prod_without_reference_vocabulary"] = float((dp == "__none__").mean())
        e["metrics"]["topic_mixture_js"] = js_divergence(Wr.mean(0), Wp.mean(0)); feats.append(e)
        terms = tf.get_feature_names_out(); viz["topics"] = {"ref": dr, "prod": dp, "terms": {f"T{i}": list(terms[np.argsort(-nmf.components_[i])[:4]]) for i in range(k)}}
        metrics.update(topic_mixture_js=e["metrics"]["topic_mixture_js"], topic_n_topics=k)
    except ValueError as ex:
        not_eval.append({"drift_type": "topic_drift", "reason": f"topic model could not be fitted ({str(ex)[:80]})"})
    # --- sentiment drift ---
    if _SENT is not None:
        cr, cp = sentiment_scores(tr), sentiment_scores(tp)
        feats.append(numeric_feature_result("text:sentiment_compound", cr, cp, "sentiment_drift"))
        lab3 = lambda x: np.where(x >= 0.05, "positive", np.where(x <= -0.05, "negative", "neutral"))
        feats.append(categorical_feature_result("text:sentiment_label", lab3(cr), lab3(cp), drift_type="sentiment_drift"))
        viz["sentiment"] = (cr, cp); metrics.update(sentiment_mean_ref=float(cr.mean()), sentiment_mean_prod=float(cp.mean()))
        methods["sentiment_drift"] = "VADER lexicon compound score (KS / PSI / Wasserstein) and positive/neutral/negative label distribution (chi-square). Lexicon-based and English-oriented."
    else:
        not_eval.append({"drift_type": "sentiment_drift", "reason": "the 'vaderSentiment' package is not installed/available"})
    # --- language drift ---
    scr, scp = dominant_scripts(tr), dominant_scripts(tp)
    feats.append(categorical_feature_result("text:dominant_script", scr, scp, drift_type="language_drift")); viz["script"] = (scr, scp)
    if _LANGDETECT is not None:
        lr_, lp_ = language_ids(tr), language_ids(tp)
        feats.append(categorical_feature_result("text:language_id", lr_, lp_, drift_type="language_drift")); viz["language"] = (lr_, lp_)
        metrics.update(language_non_reference_majority_share_prod=float((lp_ != pd.Series(lr_).mode()[0]).mean()))
        methods["language_drift"] = "langdetect language-ID distribution (chi-square / TVD / JS), dominant Unicode script distribution, non-ASCII ratio (KS). Language ID is unreliable on very short texts."
    else:
        methods["language_drift"] = "dominant Unicode script distribution and non-ASCII ratio only (langdetect unavailable); cannot tell apart languages that share a script"
        warns.append("language ID package 'langdetect' unavailable: language_drift uses script/non-ASCII statistics only.")
    return {"features": feats, "metrics": metrics, "warnings": warns, "not_evaluated": not_eval, "methods": methods, "viz": viz}

def plot_text(ref, prod, rec, art, prefix, show=False):
    """User-facing figures (PNG, shown inline). Nothing here is written to the JSON."""
    paths = [plot_summary(rec, art, ref, prod, f"{prefix}_summary.png", show)]; viz = art.get("viz") or {}
    fig, ax = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True); ax = ax.ravel()
    if "vocab" in viz:
        w = viz["vocab"]; fr, fp = w["ref"] / max(w["ref"].sum(), 1) * 1e4, w["prod"] / max(w["prod"].sum(), 1) * 1e4
        lr = np.log2((fp + 1e-2) / (fr + 1e-2)) * ((w["ref"] + w["prod"]) >= 8); o = np.argsort(-np.abs(lr))[:12][::-1]; y = np.arange(len(o))
        ax[0].barh(y - .2, fr[o], .4, color=REF_COLOR, label="reference"); ax[0].barh(y + .2, fp[o], .4, color=PROD_COLOR, label="production")
        ax[0].set_yticks(y); ax[0].set_yticklabels(w["words"][o]); ax[0].set_xlabel("occurrences per 10,000 tokens"); ax[0].legend(fontsize=8)
    ax[0].set_title("Vocabulary: 12 words with the largest frequency shift", fontsize=10)
    hist_compare(ax[1], *viz["n_words"], "Text length", "words per document") if "n_words" in viz else ax[1].axis("off")
    if "sentiment" in viz: hist_compare(ax[2], *viz["sentiment"], "Sentiment (VADER compound)", "compound score")
    else: ax[2].text(.5, .5, "sentiment not evaluated\n(vaderSentiment unavailable)", ha="center"); ax[2].set_title("Sentiment", fontsize=10)
    key = "language" if "language" in viz else "script"
    if key in viz:
        a, b = viz[key]; cats = sorted(set(a) | set(b), key=lambda c: -((a == c).sum() + (b == c).sum()))[:8]
        bar_compare(ax[3], cats, [(a == c).mean() for c in cats], [(b == c).mean() for c in cats], f"{'Language ID' if key == 'language' else 'Dominant script'} distribution", "share of documents")
    if "n_sentences" in viz: hist_compare(ax[4], *viz["n_sentences"], "Structure: sentences per document", "sentences", bins=15)
    if "topics" in viz:
        t = viz["topics"]; cats = sorted(set(t["ref"]) | set(t["prod"]))
        bar_compare(ax[5], [f"{c}\n" + (t["terms"].get(c) or [""])[0] for c in cats], [(t["ref"] == c).mean() for c in cats], [(t["prod"] == c).mean() for c in cats],
                    "Dominant topic (NMF fitted on reference)", "share of documents")
    else: ax[5].axis("off")
    fig.suptitle(f"Text drift details: {rec['reference_dataset']} (reference) vs {rec['production_dataset']} (production)", fontsize=11)
    paths.append(save_fig(fig, f"{prefix}_details.png", show)); return paths

def _read_table(path, v, role):
    p = Path(path); suf = p.suffix.lower()
    try:
        if suf in (".csv",): return pd.read_csv(p)
        if suf in (".tsv",): return pd.read_csv(p, sep="\t")
        if suf == ".jsonl": return pd.read_json(p, lines=True)
        if suf == ".json": return pd.read_json(p)
        if suf == ".parquet": return pd.read_parquet(p)
    except Exception as e:
        v.error(f"{role}: cannot parse {p.name} as {suf[1:]}: {type(e).__name__}: {str(e)[:120]}")
    else:
        v.error(f"{role}: unsupported file type {suf!r}; use .csv .tsv .json .jsonl .parquet .txt")
    return None

def load_text_dataset(source, text_col=None, label_col=None, name=None, max_docs=5000, role="dataset", seed=SEED):
    """Load + validate one text dataset. Raises DatasetValidationError listing every problem."""
    if isinstance(source, TextDataset): return source
    v = Validation(); df = None; src = "in-memory"; labels = None
    if isinstance(source, pd.DataFrame): df = source
    elif isinstance(source, (list, tuple, np.ndarray)): df = pd.DataFrame({"text": list(source)}); text_col = "text"
    elif isinstance(source, (str, Path)):
        p = Path(source); src = str(p)
        if not p.exists(): v.error(f"{role}: path does not exist: {p}")
        elif p.is_dir(): v.error(f"{role}: {p} is a directory; provide a file")
        elif p.suffix.lower() == ".txt":
            df = pd.DataFrame({"text": p.read_text(errors="replace").splitlines()}); text_col = "text"
        else: df = _read_table(p, v, role)
    else: v.error(f"{role}: unsupported source type {type(source).__name__}")
    v.raise_if_errors(role)
    if df is None or df.shape[1] == 0 or len(df) == 0: raise DatasetValidationError(f"{role}: no rows found", role)
    if text_col is None:
        if df.shape[1] == 1: text_col = df.columns[0]
        else: v.error(f"{role}: several columns {list(df.columns)}; specify text_col=")
    elif text_col not in df.columns: v.error(f"{role}: text column {text_col!r} not found; available columns: {list(df.columns)}")
    if label_col is not None and label_col not in df.columns: v.error(f"{role}: label column {label_col!r} not found; available columns: {list(df.columns)}")
    v.raise_if_errors(role)
    col = df[text_col]; n0 = len(col)
    is_str = col.map(lambda x: isinstance(x, str)); n_nonstr = int((~is_str).sum())
    col = col[is_str].str.replace(r"[^\S\n]+", " ", regex=True).str.strip(); keep = col.str.len() > 0
    n_empty = int((~keep).sum()); idx = col.index[keep]
    if label_col is not None: labels = df.loc[idx, label_col].values
    texts = col[keep].tolist()
    if n_nonstr: v.warn(f"{role}: dropped {n_nonstr} non-text/missing values in column {text_col!r}")
    if n_empty: v.warn(f"{role}: dropped {n_empty} empty documents")
    if TXT_CFG["dedupe_exact_duplicates"]:
        seen, k2 = set(), []
        for i, t in enumerate(texts):
            if t not in seen: seen.add(t); k2.append(i)
        if len(k2) < len(texts):
            v.warn(f"{role}: removed {len(texts) - len(k2)} exact duplicate documents"); texts = [texts[i] for i in k2]
            labels = None if labels is None else labels[k2]
    if len(texts) / max(n0, 1) < 0.5: v.error(f"{role}: only {len(texts)} of {n0} rows are usable text (>50% invalid); check text_col={text_col!r}")
    if len(texts) < MIN_SAMPLES: v.error(f"{role}: only {len(texts)} usable documents; at least {MIN_SAMPLES} are required")
    v.raise_if_errors(role)
    if max_docs and len(texts) > max_docs:
        sel = np.sort(np.random.default_rng(seed).choice(len(texts), max_docs, replace=False))
        v.warn(f"{role}: randomly subsampled {max_docs} of {len(texts)} documents (max_docs)"); texts = [texts[i] for i in sel]; labels = None if labels is None else labels[sel]
    return TextDataset(texts, labels, None, name or role, src, v.warnings, n_dropped=n_nonstr + n_empty)

def validate_text_pair(ref, prod):
    v = Validation(); ov = len(set(ref.group_ids) & set(prod.group_ids)); frac = ov / max(min(len(ref), len(prod)), 1)
    if frac > 0.5: v.error(f"{100 * frac:.0f}% of the smaller dataset's documents appear in both datasets; compare disjoint samples (identical documents cannot drift).")
    elif frac > 0.02: v.warn(f"{ov} identical documents ({100 * frac:.1f}%) appear in both datasets; this lowers the measured drift.")
    v.raise_if_errors("pair"); return v.warnings

# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


LIMITATIONS = ["Documents are taken from table files (a text column is detected) and from .txt/.md files (one document per file; if there are fewer than 30 such files, every non-empty line is a document).",
               "Sentiment (VADER) and language (langdetect) drift are only evaluated when those packages are installed; otherwise they are listed under drift_types_not_evaluated.",
               "Topic drift uses NMF topics fitted on the reference; semantic/embedding drift depends on the encoder reported in metadata.detector.encoder."]
_TEXT_HINTS = ["text", "content", "review", "sentence", "document", "body", "comment", "message", "description", "abstract", "tweet", "post", "title"]

def _is_texty(s): return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)

def _pick_text_column(df):
    cols = {str(c).lower(): c for c in df.columns}
    for h in _TEXT_HINTS:
        c = cols.get(h)
        if c is not None and _is_texty(df[c]): return c
    best, score = None, 0.0
    for c in df.columns:
        if _is_texty(df[c]):
            m = df[c].dropna().astype(str).str.len().mean()
            if m == m and m >= 20 and m > score: best, score = c, m
    return best

def _collect_text(root, role, warns):
    docs = []
    for f, df in (read_tables(root, role)[0] if find_files(root, TABLE_EXTS) else []):
        c = _pick_text_column(df)
        if c is None: warns.append(f"{role}: {f.name} has no text column (looked for {_TEXT_HINTS[:6]}... or a string column with long values); file skipped."); continue
        docs += df[c].dropna().astype(str).tolist()
    txt = find_files(root, {".txt", ".md"}); per_file = []
    for f in txt:
        try: per_file.append(f.read_text(encoding="utf-8", errors="replace").strip())
        except Exception as e: warns.append(f"{role}: cannot read {f.name}: {type(e).__name__}")
    per_file = [t for t in per_file if t]
    if per_file and len(per_file) < MIN_SAMPLES:
        lines = [ln.strip() for t in per_file for ln in t.splitlines() if ln.strip()]
        if len(lines) >= MIN_SAMPLES: warns.append(f"{role}: only {len(per_file)} text files, so every non-empty line ({len(lines)}) was used as a document."); per_file = lines
    docs += per_file
    if not docs: raise DatasetValidationError(f"{role}: no documents found in {root} (expected a table with a text column, or .txt/.md files)")
    return pd.DataFrame({"text": docs})

def _init_text():
    global TXT_ENC, TXT_CACHE
    if TXT_ENC is None:
        old = socket.getdefaulttimeout(); socket.setdefaulttimeout(25)
        try:
            if OFFLINE_STUB_ENCODERS: raise ImportError("DRIFT_ENCODER=light")
            TXT_ENC, TXT_ENC_WARN[:] = HFTextEncoder(TXT_CFG["encoder"], TXT_CFG["max_length"], DEVICE), []
        except Exception as e:
            TXT_ENC, TXT_ENC_WARN[:] = HashTextEncoder(), [f"Pretrained encoder {TXT_CFG['encoder']} is not used ({'DRIFT_ENCODER=light' if OFFLINE_STUB_ENCODERS else type(e).__name__ + ': ' + str(e)[:70]}); a hashed character/word n-gram projection "
                                                         "stand-in was used. Embedding-based drift is then driven by surface form, not meaning (semantic_drift / embedding_drift are less reliable)."]
        finally: socket.setdefaulttimeout(old)
    TXT_CACHE = FeatureCache("text_" + stable_hash(TXT_ENC.info["name"], TXT_CFG["max_length"], n=8)); return TXT_ENC
TXT_ENC_WARN = []

def _detect(reference_path, production_path):
    warns, issues, ds = [], [], {}; _init_text()
    for role, path in (("reference", reference_path), ("production", production_path)):
        try: ds[role] = load_text_dataset(_collect_text(path, role, warns), None, None, role, max_samples(2000), role, SEED)
        except DatasetValidationError as e: issues += e.issues
    if issues: raise DatasetValidationError(issues, "text inputs")
    pw = validate_text_pair(ds["reference"], ds["production"])
    ref_p, prod_p = prepare_text_pair(ds["reference"], ds["production"], "reference", "production")
    det = DriftDetector("text", TXT_ENC.info, TXT_ENC.dim, "text_embedding", preprocessing=dict(TXT_CFG))
    rec, plots, pwarn = run_pair(det, ref_p, prod_p, text_stats, plot_text, "text", user_meta("text", {"max_docs": max_samples(2000), "encoder": TXT_ENC.info["name"]}), warns + TXT_ENC_WARN + pw, n_perm=TXT_PERMS)
    dist = []
    for nm, fn in (("characters per document", lambda t: len(t)), ("words per document", lambda t: len(t.split()))):
        dist.append(hist_distribution(nm, [fn(t) for t in ds["reference"].texts], [fn(t) for t in ds["production"].texts], drift_type="text_length_drift"))
    TXT_CACHE.store.clear()
    return to_contract(rec, plots, dist, pwarn, method=f"MLP domain classifier on {TXT_ENC.info['name']} sentence embeddings + vocabulary, topic (NMF), sentiment (VADER), length, language, structural and embedding tests",
                       limitations=LIMITATIONS, extra_metadata={"encoder": TXT_ENC.info})

def detect_drift(reference_path: str, production_path: str) -> dict:
    """Compare a reference and a production dataset. Returns the integration-guide dict; raises ValueError with a user-readable message on invalid input."""
    with DRIFT_LOCK:
        set_global_seed(SEED)
        try: return _detect(str(reference_path), str(production_path))
        except DatasetValidationError as e: raise ValueError(str(e)) from None
