import io
import zipfile

import pytest

from config import Settings
from services.zip_service import ZipError, safe_extract

from conftest import make_zip


def test_extract_ok_and_unwraps_single_folder(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({"data/x.csv": "a\n1\n"}))
    root = safe_extract(z, tmp_path / "out", Settings())
    assert (root / "x.csv").exists()


def test_zip_slip_rejected(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({"../evil.txt": "x"}))
    with pytest.raises(ZipError) as e:
        safe_extract(z, tmp_path / "out", Settings())
    assert e.value.code == "unsafe_path"


def test_not_a_zip(tmp_path):
    z = tmp_path / "a.zip"
    z.write_bytes(b"hello")
    with pytest.raises(ZipError):
        safe_extract(z, tmp_path / "out", Settings())


def test_size_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_EXTRACTED_MB", "1")
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({"big.txt": "a" * (2 * 1024 * 1024)}))
    with pytest.raises(ZipError) as e:
        safe_extract(z, tmp_path / "out", Settings())
    assert e.value.code == "zip_too_large"


def test_file_count_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_FILES_PER_ZIP", "2")
    z = tmp_path / "a.zip"
    z.write_bytes(make_zip({f"{i}.txt": "x" for i in range(5)}))
    with pytest.raises(ZipError) as e:
        safe_extract(z, tmp_path / "out", Settings())
    assert e.value.code == "too_many_files"
