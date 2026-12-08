"""Validate an audio dataset directory (wav fully parsed; mp3/flac/ogg/m4a header-checked)."""
import wave
from collections import Counter
from typing import Any, Dict

from ._common import MAX_ITEMS, build_result, check_dir, iter_files, rel

SUPPORTED = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def _header_ok(path, ext: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(12)
    if ext == ".mp3":
        return head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    if ext == ".flac":
        return head[:4] == b"fLaC"
    if ext == ".ogg":
        return head[:4] == b"OggS"
    if ext == ".m4a":
        return head[4:8] == b"ftyp"
    return False


def validate(dataset_dir: str) -> Dict[str, Any]:
    errors, warnings = [], []
    root = check_dir(dataset_dir, errors)
    summary: Dict[str, Any] = {}
    if root is None:
        return build_result("audio", errors, warnings, summary)

    files = iter_files(root)
    good = [f for f in files if f.suffix.lower() in SUPPORTED]
    if len(files) > len(good):
        warnings.append(f"{len(files) - len(good)} non-audio file(s) ignored")
    if not good:
        errors.append(f"No supported audio files found. Supported: {', '.join(sorted(SUPPORTED))}")
        return build_result("audio", errors, warnings, summary)
    if len(good) > MAX_ITEMS:
        warnings.append(f"Only the first {MAX_ITEMS} of {len(good)} files were checked")

    formats, rates, channels, total_sec, bad = Counter(), Counter(), Counter(), 0.0, 0
    for f in good[:MAX_ITEMS]:
        ext = f.suffix.lower()
        formats[ext] += 1
        try:
            if ext == ".wav":
                with wave.open(str(f), "rb") as w:
                    if w.getnframes() == 0:
                        raise ValueError("no audio frames")
                    rates[w.getframerate()] += 1
                    channels[w.getnchannels()] += 1
                    total_sec += w.getnframes() / float(w.getframerate())
            elif not _header_ok(f, ext):
                raise ValueError("invalid file header")
        except Exception as e:
            bad += 1
            if bad <= 10:
                errors.append(f"Corrupt or unreadable audio {rel(f, root)}: {str(e)[:100]}")
    if bad > 10:
        errors.append(f"... and {bad - 10} more corrupt files")

    if not errors:
        summary = {
            "files": len(good), "formats": dict(formats),
            "sample_rates": {str(k): v for k, v in rates.items()},
            "channels": {str(k): v for k, v in channels.items()},
            "wav_total_seconds": round(total_sec, 2),
        }
        if len(rates) > 1:
            warnings.append("Multiple sample rates found; make sure drift scripts resample consistently")
    return build_result("audio", errors, warnings, summary)
