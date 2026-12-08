"""Safe upload saving and ZIP extraction."""
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

from config import Settings


class ZipError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class UploadTooLarge(Exception):
    pass


async def save_upload(upload, dest: Path, max_bytes: int) -> int:
    """Stream an UploadFile to disk, enforcing a size limit."""
    size = 0
    with open(dest, "wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise UploadTooLarge(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit")
            out.write(chunk)
    return size


def safe_extract(zip_path: Path, dest: Path, settings: Settings) -> Path:
    """Extract a ZIP defensively. Returns the dataset root directory."""
    if not zipfile.is_zipfile(zip_path):
        raise ZipError("invalid_zip", "File is not a valid ZIP archive")
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise ZipError("invalid_zip", f"Corrupt ZIP archive: {e}")
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos:
            raise ZipError("empty_zip", "ZIP archive contains no files")
        if len(infos) > settings.max_files:
            raise ZipError("too_many_files", f"ZIP contains {len(infos)} files (limit {settings.max_files})")
        declared = sum(i.file_size for i in infos)
        if declared > settings.max_extracted_bytes:
            raise ZipError("zip_too_large", f"Extracted size exceeds {settings.max_extracted_mb} MB limit")
        archive_size = max(zip_path.stat().st_size, 1)
        if declared / archive_size > settings.max_compression_ratio and declared > 50 * 1024 * 1024:
            raise ZipError("zip_bomb", "Compression ratio is suspiciously high; archive rejected")

        written = 0
        for info in infos:
            name = info.filename.replace("\\", "/")
            parts = PurePosixPath(name).parts
            if "__MACOSX" in parts or PurePosixPath(name).name == ".DS_Store":
                continue
            if name.startswith("/") or ".." in parts or (parts and ":" in parts[0]):
                raise ZipError("unsafe_path", f"Unsafe path in archive: {info.filename}")
            if info.flag_bits & 0x1:
                raise ZipError("encrypted_zip", "Encrypted ZIP files are not supported")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ZipError("unsafe_path", f"Symlinks are not allowed: {info.filename}")
            target = (dest / Path(*parts)).resolve()
            if dest_resolved not in target.parents:
                raise ZipError("unsafe_path", f"Unsafe path in archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > settings.max_extracted_bytes:
                        raise ZipError("zip_too_large", f"Extracted size exceeds {settings.max_extracted_mb} MB limit")
                    out.write(chunk)

    # If everything sits inside a single top-level folder, use it as the root.
    root = dest
    while True:
        entries = [p for p in root.iterdir() if p.name != "__MACOSX" and not p.name.startswith(".")]
        if len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        else:
            break
    return root


def cleanup(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
