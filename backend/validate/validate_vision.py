"""Validate an image dataset directory."""
from collections import Counter
from typing import Any, Dict

from ._common import MAX_ITEMS, build_result, check_dir, iter_files, rel

SUPPORTED = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


def validate(dataset_dir: str) -> Dict[str, Any]:
    errors, warnings = [], []
    root = check_dir(dataset_dir, errors)
    summary: Dict[str, Any] = {}
    if root is None:
        return build_result("vision", errors, warnings, summary)
    try:
        from PIL import Image
    except ImportError:
        errors.append("Pillow is not installed on the server")
        return build_result("vision", errors, warnings, summary)

    files = iter_files(root)
    imgs = [f for f in files if f.suffix.lower() in SUPPORTED]
    if len(files) > len(imgs):
        warnings.append(f"{len(files) - len(imgs)} non-image file(s) ignored")
    if not imgs:
        errors.append(f"No supported images found. Supported: {', '.join(sorted(SUPPORTED))}")
        return build_result("vision", errors, warnings, summary)
    if len(imgs) > MAX_ITEMS:
        warnings.append(f"Only the first {MAX_ITEMS} of {len(imgs)} images were checked")

    sizes, modes, formats, bad = Counter(), Counter(), Counter(), 0
    for f in imgs[:MAX_ITEMS]:
        try:
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im:
                sizes[f"{im.width}x{im.height}"] += 1
                modes[im.mode] += 1
                formats[im.format or "?"] += 1
        except Exception as e:
            bad += 1
            if bad <= 10:
                errors.append(f"Corrupt or unreadable image {rel(f, root)}: {type(e).__name__}")
    if bad > 10:
        errors.append(f"... and {bad - 10} more corrupt images")

    if not errors:
        summary = {
            "images": len(imgs),
            "formats": dict(formats),
            "modes": dict(modes),
            "top_sizes": dict(sizes.most_common(5)),
            "distinct_sizes": len(sizes),
        }
        if len(imgs) < 30:
            warnings.append("Very few images (<30). Drift estimates may be unreliable.")
    return build_result("vision", errors, warnings, summary)
