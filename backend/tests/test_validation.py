import struct
import wave

from validate import validate_audio, validate_tabular, validate_text, validate_timeseries, validate_vision
from validate._common import iter_files

from conftest import CSV


def test_tabular_ok(tmp_path):
    (tmp_path / "d.csv").write_text(CSV)
    r = validate_tabular.validate(str(tmp_path))
    assert r["success"] and r["summary"]["total_rows"] == 60 and r["summary"]["columns"] == ["a", "b", "c"]


def test_tabular_empty_and_missing(tmp_path):
    assert not validate_tabular.validate(str(tmp_path))["success"]
    assert not validate_tabular.validate(str(tmp_path / "nope"))["success"]


def test_tabular_corrupt(tmp_path):
    (tmp_path / "d.parquet").write_bytes(b"not parquet")
    r = validate_tabular.validate(str(tmp_path))
    assert not r["success"] and r["errors"]


def test_text(tmp_path):
    (tmp_path / "a.txt").write_text("hello world")
    assert validate_text.validate(str(tmp_path))["success"]
    (tmp_path / "b.json").write_text("{bad json")
    assert not validate_text.validate(str(tmp_path))["success"]


def test_vision(tmp_path):
    from PIL import Image
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    assert validate_vision.validate(str(tmp_path))["success"]
    (tmp_path / "bad.jpg").write_bytes(b"junk")
    assert not validate_vision.validate(str(tmp_path))["success"]


def test_timeseries(tmp_path):
    rows = "\n".join(f"2024-01-{d:02d},{d}" for d in range(1, 29))
    (tmp_path / "t.csv").write_text("date,value\n" + rows)
    r = validate_timeseries.validate(str(tmp_path))
    assert r["success"] and r["summary"]["time_column"] == "date"


def test_timeseries_no_numeric(tmp_path):
    (tmp_path / "t.csv").write_text("date,label\n2024-01-01,a\n")
    assert not validate_timeseries.validate(str(tmp_path))["success"]


def test_audio(tmp_path):
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
        w.writeframes(struct.pack("<100h", *range(100)))
    assert validate_audio.validate(str(tmp_path))["success"]
    (tmp_path / "bad.mp3").write_bytes(b"xxxxxxxxxxxx")
    assert not validate_audio.validate(str(tmp_path))["success"]


def test_iter_files_skips_hidden(tmp_path):
    (tmp_path / ".hidden").write_text("x")
    (tmp_path / "ok.txt").write_text("x")
    assert [p.name for p in iter_files(tmp_path)] == ["ok.txt"]
