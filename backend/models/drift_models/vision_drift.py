"""vision_drift.py - image data drift detection (10 drift types)

Drop-in module for backend/models/drift_models/ (see INTEGRATION_GUIDE.md section 3).

    detect_drift(reference_path: str, production_path: str) -> dict

`reference_path` / `production_path` are the extracted, already validated folders. The result follows the output contract of the guide:
overall / metrics / features / distributions / charts / plots / warnings / metadata (JSON-serializable, no NaN/Infinity). Failures raise an
exception whose message is meant for the user (unreadable data, too few samples, incompatible datasets, missing packages).

The detection code is copied from the Phase 1 notebook (vision section); the engine is in `_drift_core.py` (place it in the same folder).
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
VIS_CACHE = None
VIS_ENC = None

# ----------------------------------------------------------------------------------------------------
# Definitions copied from the notebook
# ----------------------------------------------------------------------------------------------------

from PIL import Image, ImageFilter

VIS_CFG = {"encoder": "torchvision resnet18 IMAGENET1K_V1 (frozen), layer4 feature map", "input_size": 128, "batch_size": 64, "stat_size": 64,
           "global_feature": "mean over the whole layer4 map (512-d)", "center_feature": "mean over the central half of the layer4 map (512-d)",
           "normalize_mean": [0.485, 0.456, 0.406], "normalize_std": [0.229, 0.224, 0.225], "min_image_side": 8, "dedupe_exact_duplicates": True}

def resize_batch(imgs, size):
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR)) for im in imgs])

class ResNet18Encoder:
    """Returns [global(512) | centre(512)] per image. Preprocessing: bilinear resize to input_size, ImageNet normalisation."""
    def __init__(self, size, device):
        _ensure({"torchvision": "torchvision"}); import torchvision
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
        self.body = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
        self.size, self.device, self.dim = size, device, 512
        self.mean = torch.tensor(VIS_CFG["normalize_mean"], device=device).view(1, 3, 1, 1); self.std = torch.tensor(VIS_CFG["normalize_std"], device=device).view(1, 3, 1, 1)
        self.info = {"name": "resnet18_imagenet1k_v1", "kind": "pretrained_cnn", "input_size": size, "dim": 512, "frozen": True}
    @torch.no_grad()
    def encode_batch(self, imgs):
        x = torch.from_numpy(resize_batch(imgs, self.size)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        f = self.body((x - self.mean) / self.std); h, w = f.shape[2:]
        glob = f.mean((2, 3)); cen = f[:, :, h // 4: h - h // 4, w // 4: w - w // 4].mean((2, 3))
        return torch.cat([glob, cen], 1).cpu().numpy()

class StubImageEncoder:
    """OFFLINE TESTING STAND-IN (not a CNN): block-mean pixels + edge energy + colour statistics, randomly projected to 512-d."""
    def __init__(self, size, dim=512):
        assert size % 32 == 0; self.size, self.dim = size, dim; r = np.random.default_rng(0); n_in = 16 * 16 * 3 + 16 * 16 + 30
        self.Pg = r.normal(size=(n_in, dim)).astype(np.float32) / math.sqrt(dim); self.Pc = r.normal(size=(n_in, dim)).astype(np.float32) / math.sqrt(dim)
        self.info = {"name": "OFFLINE_STUB_pixel_statistics_projection", "kind": "stub_for_offline_testing", "input_size": size, "dim": dim, "frozen": True}
    def _vec(self, x):
        B, H, W, _ = x.shape; k = H // 16; small = x.reshape(B, 16, k, 16, k, 3).mean((2, 4)); lum = small @ np.array([.299, .587, .114], np.float32)
        edge = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1])) + np.abs(np.diff(lum, axis=2, prepend=lum[:, :, :1]))
        hist = np.stack([np.stack([np.histogram(x[b, ..., c], bins=8, range=(0, 1))[0] / (H * W) for c in range(3)]).ravel() for b in range(B)])
        st_ = np.concatenate([small.mean((1, 2)), small.std((1, 2))], 1)
        return np.concatenate([small.reshape(B, -1), edge.reshape(B, -1), st_, hist], 1).astype(np.float32)
    def encode_batch(self, imgs):
        x = resize_batch(imgs, self.size).astype(np.float32) / 255.0; h = self.size
        return np.concatenate([self._vec(x) @ self.Pg, self._vec(x[:, h // 4: 3 * h // 4, h // 4: 3 * h // 4]) @ self.Pc], 1)

class ImageDataset:
    """List of uint8 RGB arrays at their NATIVE resolution (sizes may differ) + optional labels. group_ids = identity of the source image."""
    def __init__(self, images, labels=None, group_ids=None, name="", source="", warnings=None, n_dropped=0, class_names=None):
        self.images = list(images); self.labels = None if labels is None else np.asarray(labels)
        self.group_ids = (np.array([hash_int(im.tobytes()[:200000] + str(im.shape).encode()) for im in self.images], dtype=np.int64)
                          if group_ids is None else np.asarray(group_ids, dtype=np.int64))
        self.name, self.source, self.warnings, self.n_dropped, self.class_names = name, source, list(warnings or []), n_dropped, class_names
    def __len__(self): return len(self.images)
    def subset(self, idx):
        idx = np.asarray(idx, dtype=int)
        return ImageDataset([self.images[i] for i in idx], None if self.labels is None else self.labels[idx], self.group_ids[idx], self.name, self.source, class_names=self.class_names)

VIS_PERMS = 500

def _content_key(im): return stable_hash(hashlib.sha1(im.tobytes()).hexdigest(), im.shape, n=20)

def image_stats(images, S=64, chunk=400):
    """Per-image statistics at a common S x S size (bilinear, antialiased); native size is recorded BEFORE resizing."""
    parts, rgb_hist = [], np.zeros((3, 32))
    for s0 in range(0, len(images), chunk):
        imgs = images[s0:s0 + chunk]; n = len(imgs)
        X = np.stack([np.asarray(Image.fromarray(im).resize((S, S), Image.BILINEAR), dtype=np.float32) for im in imgs])
        lum = X @ np.array([.299, .587, .114], np.float32); R, G, B = X[..., 0], X[..., 1], X[..., 2]
        mx, mn = X.max(-1), X.min(-1); sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0).mean((1, 2))
        rg, yb = R - G, .5 * (R + G) - B
        colorful = np.sqrt(rg.std((1, 2)) ** 2 + yb.std((1, 2)) ** 2) + .3 * np.sqrt(rg.mean((1, 2)) ** 2 + yb.mean((1, 2)) ** 2)
        lap = 4 * lum[:, 1:-1, 1:-1] - lum[:, :-2, 1:-1] - lum[:, 2:, 1:-1] - lum[:, 1:-1, :-2] - lum[:, 1:-1, 2:]
        k = (lum[:, :-2, :-2] - 2 * lum[:, :-2, 1:-1] + lum[:, :-2, 2:] - 2 * lum[:, 1:-1, :-2] + 4 * lum[:, 1:-1, 1:-1] - 2 * lum[:, 1:-1, 2:]
             + lum[:, 2:, :-2] - 2 * lum[:, 2:, 1:-1] + lum[:, 2:, 2:])
        m = np.zeros((S, S), bool); b = S // 8; m[:b] = m[-b:] = True; m[:, :b] = m[:, -b:] = True; c0, c1 = S // 4, S - S // 4
        flat = lum.reshape(n, -1); q = np.clip((X // 64).astype(int), 0, 3); codes = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
        center_lum = lum[:, c0:c1, c0:c1].mean((1, 2)); border_lum = lum[:, m].mean(1)
        native = np.array([im.shape[:2] for im in imgs], float)
        parts.append({"brightness": lum.mean((1, 2)), "contrast": lum.std((1, 2)), "dyn_range": np.percentile(flat, 95, axis=1) - np.percentile(flat, 5, axis=1),
                      "mean_r": R.mean((1, 2)), "mean_g": G.mean((1, 2)), "mean_b": B.mean((1, 2)), "saturation": sat, "colorfulness": colorful,
                      "native_res": np.sqrt(native[:, 0] * native[:, 1]), "aspect": native[:, 1] / native[:, 0],
                      "lapvar_log": np.log1p(lap.var((1, 2))), "noise": np.sqrt(np.pi / 2) / (6 * (S - 2) * (S - 2)) * np.abs(k).sum((1, 2)),
                      "border_lum": border_lum, "border_r": R[:, m].mean(1), "border_g": G[:, m].mean(1), "border_b": B[:, m].mean(1), "border_texture": lum[:, m].std(1),
                      "center_lum": center_lum, "cb_contrast": np.abs(center_lum - border_lum),
                      "hist64": np.stack([np.bincount(codes[i].ravel(), minlength=64) for i in range(n)])})
        for c in range(3): rgb_hist[c] += np.histogram(X[..., c], bins=32, range=(0, 256))[0]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; out["rgb_hist"] = rgb_hist
    return out

def vision_prepare(ds, dataset_id):
    v = Validation()
    if len(ds) < MIN_SAMPLES: v.error(f"{dataset_id}: only {len(ds)} valid images; at least {MIN_SAMPLES} are required.")
    v.raise_if_errors("image dataset")
    keys = [_content_key(im) for im in ds.images]
    F = VIS_CACHE.extract(ds.images, keys, VIS_ENC.encode_batch, VIS_CFG["batch_size"], desc=f"ResNet18 {dataset_id}")
    sel = np.random.default_rng(hash_int(dataset_id.encode()) % 2 ** 31).choice(len(ds), min(8, len(ds)), replace=False)
    return Prepared(dataset_id, F[:, :512], ds.group_ids, "images",
                    raw={"stats": image_stats(ds.images, VIS_CFG["stat_size"]), "center": F[:, 512:], "labels": ds.labels,
                         "samples": [ds.images[i] for i in sel], "class_names": ds.class_names},
                    warnings=[f"[{dataset_id}] {w}" for w in ds.warnings], n_dropped=ds.n_dropped)

def prepare_vision_pair(ref_ds, prod_ds, ref_name, prod_name):
    return vision_prepare(ref_ds, ref_name), vision_prepare(prod_ds, prod_name)

_VIS_SPECS = [("brightness_drift", "mean_luminance", "brightness"), ("contrast_drift", "luminance_std", "contrast"), ("contrast_drift", "dynamic_range_p5_p95", "dyn_range"),
              ("color_drift", "mean_red", "mean_r"), ("color_drift", "mean_green", "mean_g"), ("color_drift", "mean_blue", "mean_b"),
              ("color_drift", "saturation", "saturation"), ("color_drift", "colorfulness", "colorfulness"),
              ("resolution_drift", "native_resolution_sqrt_area", "native_res"), ("resolution_drift", "aspect_ratio", "aspect"),
              ("blur_drift", "laplacian_variance_log", "lapvar_log"), ("noise_drift", "noise_sigma_immerkaer", "noise"),
              ("background_drift", "border_luminance", "border_lum"), ("background_drift", "border_red", "border_r"), ("background_drift", "border_green", "border_g"),
              ("background_drift", "border_blue", "border_b"), ("background_drift", "border_texture_std", "border_texture"),
              ("object_appearance_drift", "center_luminance", "center_lum"), ("object_appearance_drift", "center_border_contrast", "cb_contrast")]

def vision_stats(ref, prod, seed):
    """One detector per vision drift type. Returns feature-level results + numeric metrics + arrays for user-facing plots."""
    from sklearn.cluster import KMeans
    sr, sp = ref.raw["stats"], prod.raw["stats"]; feats, warns, not_eval = [], [], []
    methods = {"brightness_drift": "KS / PSI / Wasserstein on mean luminance per image", "contrast_drift": "KS on luminance std and 5-95% dynamic range",
               "color_drift": "KS on mean R/G/B, saturation, colourfulness; Jensen-Shannon on a 64-bin joint colour histogram with permutation p-value",
               "resolution_drift": "KS on NATIVE image size sqrt(w*h) and aspect ratio (before resizing to the model input)",
               "blur_drift": "KS on log variance of the Laplacian computed at a common 64x64 size (also reacts to resolution loss and noise)",
               "noise_drift": "KS on Immerkaer noise sigma at 64x64 (also reacts to blur)",
               "background_drift": "HEURISTIC: KS on luminance/RGB/texture of the outer 12.5% border frame; assumes a roughly centred object, no segmentation",
               "object_appearance_drift": "PROXY: RBF-MMD (permutation p) on ResNet features of the central region + KS on centre luminance and centre-vs-border contrast; no object detector"}
    for dtype, name, key in _VIS_SPECS: feats.append(numeric_feature_result(f"image:{name}", sr[key], sp[key], dtype))
    H = np.vstack([sr["hist64"], sp["hist64"]]).astype(np.float64); tot = H.sum(0); n_a = len(sr["hist64"])
    def _js(ia, ib):
        ind = np.zeros(len(H)); ind[ia] = 1.0; ca = H.T @ ind; return js_divergence(ca, tot - ca)
    js, null, pv = permutation_test(_js, n_a, len(H) - n_a, seed, VIS_PERMS)
    feats.append(_entry("image:joint_color_histogram_64", "embedding", math.sqrt(max(js - float(null.mean()), 0.0)), pv,
                        {"js_divergence": js, "js_permutation_null_mean": float(null.mean())}, "color_drift",
                        "sqrt(max(JS divergence of the 64-bin joint colour histogram - permutation-null mean, 0)); permutation p-value"))
    s = embedding_two_sample(ref.raw["center"], prod.raw["center"], seed + 3, n_perm=VIS_PERMS)
    feats.append(_entry("image:center_region_features", "embedding", math.sqrt(max(s["mmd_squared"], 0.0) / 2), s["mmd_pvalue"],
                        {k: s[k] for k in ("mmd_squared", "mmd_pvalue", "cosine_distance_excess", "cosine_distance_centroids")}, "object_appearance_drift",
                        "sqrt(max(MMD^2,0)/2) with RBF kernel on central-region ResNet features"))
    lr, lp = ref.raw["labels"], prod.raw["labels"]; viz = {}
    if lr is not None and lp is not None:
        feats.append(categorical_feature_result("image:class_label", lr, lp, drift_type="class_distribution_drift"))
        methods["class_distribution_drift"] = "chi-square / TVD / JS on the supplied class labels"; viz["class"] = (np.asarray(lr).astype(str), np.asarray(lp).astype(str), "class label")
    else:
        km = KMeans(n_clusters=int(min(8, max(2, ref.n // 20))), n_init=3, random_state=seed).fit(ref.features)
        cr, cp = km.labels_, km.predict(prod.features)
        feats.append(categorical_feature_result("image:cluster_distribution_PROXY", cr, cp, drift_type="class_distribution_drift"))
        methods["class_distribution_drift"] = "UNSUPERVISED PROXY (labels not provided for both datasets): distribution over k-means clusters of the reference embeddings"
        warns.append("class_distribution_drift uses an unsupervised cluster proxy because labels were not provided for both datasets.")
        viz["class"] = (cr.astype(str), cp.astype(str), "embedding cluster (proxy)")
    metrics = {}
    for nm, key in [("mean_luminance", "brightness"), ("luminance_std", "contrast"), ("saturation", "saturation"), ("laplacian_variance_log", "lapvar_log"),
                    ("noise_sigma", "noise"), ("native_resolution", "native_res"), ("border_luminance", "border_lum")]:
        metrics[f"image_{nm}_ref"] = float(sr[key].mean()); metrics[f"image_{nm}_prod"] = float(sp[key].mean())
    metrics.update(image_color_histogram_js=js, image_color_histogram_js_null_mean=float(null.mean()))
    viz.update(ref_stats=sr, prod_stats=sp, ref_samples=ref.raw["samples"], prod_samples=prod.raw["samples"])
    return {"features": feats, "metrics": metrics, "warnings": warns, "not_evaluated": not_eval, "methods": methods, "viz": viz}

def plot_vision(ref, prod, rec, art, prefix, show=False):
    """User-facing figures: sample images, brightness/contrast/colour/sharpness/noise/size/border distributions, class distribution, embedding projection."""
    paths = [plot_summary(rec, art, ref, prod, f"{prefix}_summary.png", show)]; viz = art.get("viz") or {}
    if not viz: return paths
    k = min(len(viz["ref_samples"]), len(viz["prod_samples"]), 8)
    fig, axes = plt.subplots(2, k, figsize=(1.7 * k, 4.2), constrained_layout=True, squeeze=False)
    for j in range(k):
        for r, key in enumerate(("ref_samples", "prod_samples")): axes[r, j].imshow(viz[key][j]); axes[r, j].axis("off")
    axes[0, 0].set_title("reference samples", loc="left", fontsize=9, color=REF_COLOR); axes[1, 0].set_title("production samples", loc="left", fontsize=9, color=PROD_COLOR)
    paths.append(save_fig(fig, f"{prefix}_samples.png", show))
    sr, sp = viz["ref_stats"], viz["prod_stats"]; fig, ax = plt.subplots(2, 4, figsize=(20, 8.5), constrained_layout=True); ax = ax.ravel()
    hist_compare(ax[0], sr["brightness"], sp["brightness"], "Brightness", "mean luminance (0-255)"); hist_compare(ax[1], sr["contrast"], sp["contrast"], "Contrast", "luminance std")
    edges = np.linspace(0, 256, 33); ctr = (edges[:-1] + edges[1:]) / 2
    for c, (col, nm) in enumerate(zip(("#d62728", "#2ca02c", "#1f77b4"), ("R", "G", "B"))):
        ax[2].plot(ctr, sr["rgb_hist"][c] / sr["rgb_hist"][c].sum(), color=col, lw=1.8, label=f"{nm} reference"); ax[2].plot(ctr, sp["rgb_hist"][c] / sp["rgb_hist"][c].sum(), color=col, lw=1.8, ls="--", label=f"{nm} production")
    ax[2].set_title("Colour histograms (solid = reference, dashed = production)", fontsize=10); ax[2].set_xlabel("pixel value"); ax[2].set_ylabel("share of pixels"); ax[2].legend(fontsize=7, ncol=2)
    hist_compare(ax[3], sr["lapvar_log"], sp["lapvar_log"], "Sharpness (blur)", "log(1 + Laplacian variance)"); hist_compare(ax[4], sr["noise"], sp["noise"], "Noise", "Immerkaer sigma estimate")
    hist_compare(ax[5], sr["native_res"], sp["native_res"], "Native resolution", "sqrt(width x height) in pixels", bins=15); hist_compare(ax[6], sr["border_lum"], sp["border_lum"], "Background (border frame)", "border mean luminance")
    if "class" in viz:
        a, b, ttl = viz["class"]; cats = sorted(set(a) | set(b))[:12]; bar_compare(ax[7], cats, [(a == c).mean() for c in cats], [(b == c).mean() for c in cats], f"Distribution of {ttl}", "share of images", rot=45)
    fig.suptitle(f"Vision drift details: {rec['reference_dataset']} (reference) vs {rec['production_dataset']} (production)", fontsize=11)
    paths.append(save_fig(fig, f"{prefix}_details.png", show)); return paths

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}

def load_image_dataset(source, labels_from_folders=False, labels_csv=None, file_col="file", label_col="label", name=None, max_images=3000, role="dataset", seed=SEED):
    """Load + validate one image dataset. Raises DatasetValidationError listing every problem."""
    if isinstance(source, ImageDataset): return source
    v = Validation(); arrays, paths, root, src = [], [], None, "in-memory"
    if isinstance(source, (list, tuple)):
        for i, a in enumerate(source):
            try: arrays.append(np.asarray(a.convert("RGB")) if hasattr(a, "convert") else np.asarray(a))
            except Exception as e: v.warn(f"{role}: item {i} not an image ({type(e).__name__})")
    elif isinstance(source, (str, Path)):
        p = Path(source); src = str(p)
        if not p.exists(): v.error(f"{role}: path does not exist: {p}")
        else:
            if p.is_file() and p.suffix.lower() == ".zip":
                try: p = safe_extract_zip(p, DATA_DIR / "image_uploads" / f"{role}_{p.stem}")
                except (zipfile.BadZipFile, DatasetValidationError) as e: v.error(f"{role}: cannot open zip: {e}")
            if p.is_dir():
                root = p; paths = sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMG_EXT and not any(part.startswith(".") for part in q.relative_to(p).parts))
                other = [q for q in p.rglob("*") if q.is_file() and q.suffix.lower() not in IMG_EXT and not q.name.startswith(".") and q.suffix.lower() not in (".csv", ".txt", ".json")]
                if other: v.warn(f"{role}: ignored {len(other)} files with unsupported extensions (e.g. {other[0].name}); supported: {sorted(IMG_EXT)}")
                if not paths: v.error(f"{role}: no image files with extensions {sorted(IMG_EXT)} found in {p}")
            elif p.is_file(): v.error(f"{role}: {p.name} is a single file; provide a folder, a .zip or a list of images")
    else: v.error(f"{role}: unsupported source type {type(source).__name__}")
    v.raise_if_errors(role)
    images, labels, bad, kept_paths = [], [], [], []
    for q in paths:
        try:
            with Image.open(q) as im: im.load(); arr = np.asarray(im.convert("RGB"))
            images.append(arr); kept_paths.append(q)
        except Exception as e: bad.append(f"{q.name} ({type(e).__name__})")
    images += arrays; n_total = len(paths) + len(arrays)
    if bad: v.warn(f"{role}: dropped {len(bad)} unreadable/corrupt files, e.g. {', '.join(bad[:3])}")
    tiny = [i for i, a in enumerate(images) if min(a.shape[:2]) < VIS_CFG["min_image_side"]]
    if tiny: v.warn(f"{role}: dropped {len(tiny)} images smaller than {VIS_CFG['min_image_side']} px")
    keep = [i for i in range(len(images)) if i not in set(tiny)]
    if n_total and len(keep) / n_total < 0.5: v.error(f"{role}: only {len(keep)} of {n_total} files are usable images (>50% corrupt/too small)")
    lab = None
    if labels_from_folders or labels_csv is not None:
        if labels_from_folders:
            if root is None or not kept_paths: v.error(f"{role}: labels_from_folders needs a folder or zip source")
            else:
                par = [q.parent.relative_to(root).parts for q in kept_paths]
                if any(len(x) == 0 for x in par): v.error(f"{role}: labels_from_folders=True but some images are not inside class sub-folders")
                else: lab = np.array(["/".join(x) for x in par] + [None] * len(arrays), dtype=object)
        else:
            try:
                df = pd.read_csv(labels_csv)
                if file_col not in df.columns or label_col not in df.columns: v.error(f"{role}: labels csv needs columns {file_col!r} and {label_col!r}; found {list(df.columns)}")
                else:
                    mp = dict(zip(df[file_col].astype(str).map(lambda x: Path(x).name), df[label_col])); miss = [q.name for q in kept_paths if q.name not in mp]
                    if miss: v.error(f"{role}: {len(miss)} images have no label in the csv (e.g. {', '.join(miss[:3])})")
                    else: lab = np.array([mp[q.name] for q in kept_paths] + [None] * len(arrays), dtype=object)
            except Exception as e: v.error(f"{role}: cannot read labels csv: {type(e).__name__}: {str(e)[:100]}")
    v.raise_if_errors(role)
    images = [images[i] for i in keep]; lab = None if lab is None else lab[keep]
    ds = ImageDataset(images, lab, None, name or role, src, v.warnings, n_dropped=n_total - len(images))
    if VIS_CFG["dedupe_exact_duplicates"]:
        first = np.sort(np.unique(ds.group_ids, return_index=True)[1])
        if len(first) < len(ds): v.warn(f"{role}: removed {len(ds) - len(first)} exact duplicate images"); ds = ds.subset(first); ds.warnings = v.warnings; ds.n_dropped = n_total - len(ds)
    if len(ds) < MIN_SAMPLES: v.error(f"{role}: only {len(ds)} usable images; at least {MIN_SAMPLES} are required")
    v.raise_if_errors(role)
    if max_images and len(ds) > max_images:
        v.warn(f"{role}: randomly subsampled {max_images} of {len(ds)} images (max_images)"); ds = ds.subset(np.sort(np.random.default_rng(seed).choice(len(ds), max_images, replace=False))); ds.warnings = v.warnings
    ds.name = name or role; return ds

def validate_image_pair(ref, prod):
    v = Validation(); ov = len(set(ref.group_ids) & set(prod.group_ids)); frac = ov / max(min(len(ref), len(prod)), 1)
    if frac > 0.5: v.error(f"{100 * frac:.0f}% of the smaller dataset's images appear in both datasets; compare disjoint samples (identical images cannot drift).")
    elif frac > 0.02: v.warn(f"{ov} identical images ({100 * frac:.1f}%) appear in both datasets; this lowers the measured drift.")
    if ref.labels is not None and prod.labels is not None:
        a, b = set(map(str, ref.labels)), set(map(str, prod.labels))
        if a != b: v.warn(f"class label sets differ (only in reference: {sorted(a - b)[:5]}, only in production: {sorted(b - a)[:5]}).")
    elif (ref.labels is None) != (prod.labels is None): v.warn("only one dataset has labels; class_distribution_drift will use the unsupervised cluster proxy.")
    mr, mp = np.median([min(a.shape[:2]) for a in ref.images]), np.median([min(a.shape[:2]) for a in prod.images])
    if max(mr, mp) / max(min(mr, mp), 1) > 1.5: v.warn(f"median image side differs ({mr:.0f}px vs {mp:.0f}px): resolution drift is likely; all images are resized identically for the model.")
    v.raise_if_errors("pair"); return v.warnings

# ----------------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------------


LIMITATIONS = ["Images are compared at the encoder's input size; resolution drift is measured on the original image sizes.",
               "class_distribution_drift needs class labels: it is evaluated only when both datasets are organised in class sub-folders; otherwise it is listed as not evaluated.",
               "Object-appearance drift is measured on the centre crop embedding (a proxy for the main object), background drift on the border region."]

def _has_class_folders(root):
    root = Path(root)
    if not root.is_dir(): return False
    subs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "__")) and any(q.suffix.lower() in IMG_EXT for q in d.rglob("*"))]
    return len(subs) >= 2 and not any(q.suffix.lower() in IMG_EXT for q in root.iterdir() if q.is_file())

def _init_vision():
    global VIS_ENC, VIS_CACHE
    if VIS_ENC is None:
        old = socket.getdefaulttimeout(); socket.setdefaulttimeout(25)
        try:
            if OFFLINE_STUB_ENCODERS: raise ImportError("DRIFT_ENCODER=light")
            VIS_ENC, VIS_ENC_WARN[:] = ResNet18Encoder(VIS_CFG["input_size"], DEVICE), []
        except Exception as e:
            VIS_ENC, VIS_ENC_WARN[:] = StubImageEncoder(VIS_CFG["input_size"]), [f"Pretrained ResNet18 is not used ({'DRIFT_ENCODER=light' if OFFLINE_STUB_ENCODERS else type(e).__name__ + ': ' + str(e)[:70]}); a pixel-statistics projection stand-in was used. "
                                                                                "Embedding-based drift is then driven by low-level colour/edge statistics, not learned features."]
        finally: socket.setdefaulttimeout(old)
    VIS_CACHE = FeatureCache("vision_" + stable_hash(VIS_ENC.info["name"], VIS_CFG["input_size"], n=8)); return VIS_ENC
VIS_ENC_WARN = []

def _detect(reference_path, production_path):
    warns, issues, ds = [], [], {}; _init_vision()
    labelled = _has_class_folders(reference_path) and _has_class_folders(production_path)
    if not labelled and (_has_class_folders(reference_path) or _has_class_folders(production_path)):
        warns.append("Only one of the two datasets is organised in class sub-folders, so class labels were not used (class_distribution_drift not evaluated).")
    for role, path in (("reference", reference_path), ("production", production_path)):
        try: ds[role] = load_image_dataset(path, labels_from_folders=labelled, name=role, max_images=max_samples(1000), role=role, seed=SEED)
        except DatasetValidationError as e: issues += e.issues
    if issues: raise DatasetValidationError(issues, "image inputs")
    pw = validate_image_pair(ds["reference"], ds["production"])
    ref_p, prod_p = prepare_vision_pair(ds["reference"], ds["production"], "reference", "production")
    det = DriftDetector("vision", VIS_ENC.info, 512, "image_embedding", preprocessing=dict(VIS_CFG))
    rec, plots, pwarn = run_pair(det, ref_p, prod_p, vision_stats, plot_vision, "vision", user_meta("vision", {"max_images": max_samples(1000), "class_labels_from_folders": labelled, "encoder": VIS_ENC.info["name"]}),
                                 warns + VIS_ENC_WARN + pw, n_perm=VIS_PERMS)
    dist = []
    sr, sp = ref_p.raw.get("stats") or {}, prod_p.raw.get("stats") or {}
    for k in list(sr)[:8]:
        a, b = np.asarray(sr[k]), np.asarray(sp.get(k, [])) if k in sp else np.array([])
        if a.ndim == 1 and b.ndim == 1 and len(a) > 5 and len(b) > 5: dist.append(hist_distribution(str(k), a, b))
    VIS_CACHE.store.clear()
    return to_contract(rec, plots, dist, pwarn, method=f"MLP domain classifier on {VIS_ENC.info['name']} embeddings + brightness, contrast, colour, resolution, blur, noise, background, object-appearance, "
                       "class-distribution and embedding tests", limitations=LIMITATIONS, extra_metadata={"encoder": VIS_ENC.info})

def detect_drift(reference_path: str, production_path: str) -> dict:
    """Compare a reference and a production dataset. Returns the integration-guide dict; raises ValueError with a user-readable message on invalid input."""
    with DRIFT_LOCK:
        set_global_seed(SEED)
        try: return _detect(str(reference_path), str(production_path))
        except DatasetValidationError as e: raise ValueError(str(e)) from None
