import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


CSV = "a,b,c\n" + "\n".join(f"{i},{i*2},x{i%3}" for i in range(60)) + "\n"


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("GENERATED_DIR", str(tmp_path / "generated"))
    monkeypatch.delenv("ENABLE_MOCK_RESULTS", raising=False)
    monkeypatch.setenv("RULE_BASED_FALLBACK", "false")   # existing tests expect the raw LLM status; test_rule_fallback.py turns it on
    for name in ("INTERPRETER_ENDPOINT_NAME", "INTERPRETER_URL", "INTERPRETER_ADAPTER_DIR"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_real_interpreter(monkeypatch):
    """By default tests run as if models/llms/drift_interpreter.py were not installed (no model weights in CI).
    Tests that fake the module replace this entry; test_interpreter.py removes it to import the real file."""
    monkeypatch.setitem(sys.modules, "models.llms.drift_interpreter", None)
