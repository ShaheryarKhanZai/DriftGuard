"""Tests for models/llms/drift_interpreter.py. No model weights or GPU needed: the model is replaced by a stub."""
import importlib
import json
import sys

import pytest

from config import Settings
from services import llm_service


@pytest.fixture
def di(monkeypatch, tmp_path):
    """The real module (conftest hides it from the other tests), with a fake adapter folder so the app treats the model as configured.
    Tests must not depend on an adapter being committed in backend/models/llms/adapter."""
    fake = tmp_path / "_fake_adapter"
    fake.mkdir()
    (fake / "adapter_model.safetensors").write_text("x")
    (fake / "driftguard_contract.json").write_text(json.dumps({"base_model": "b/m"}))
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(fake))
    monkeypatch.delitem(sys.modules, "models.llms.drift_interpreter", raising=False)
    mod = importlib.import_module("models.llms.drift_interpreter")
    monkeypatch.setitem(sys.modules, "models.llms.drift_interpreter", mod)  # exactly what llm_service imports by name
    return mod


def _feat(name, score, flagged=True, **kw):
    return {"name": name, "drift_detected": flagged, "severity": "high" if flagged else "none", "score": score,
            "drift_type": "x", "feature_type": "numeric", "metrics": {"psi": score}, **kw}


def _input(n_flagged=10, n_clean=20, severity="high", detected=True):
    feats = [_feat(f"clean{i}", 0.01, flagged=False) for i in range(n_clean)] + [_feat(f"f{i}", round(0.1 + i / 100, 3)) for i in range(n_flagged)]
    return {"dataset_type": "tabular", "datasets": {"reference": {"total_rows": 5}, "production": {"total_rows": 5}},
            "overall": {"drift_detected": detected, "severity": severity, "score": 0.7, "domain_classifier_auc": 0.9},
            "metrics": {"drifted_features": n_flagged}, "features": feats, "features_truncated": False,
            "total_features": len(feats), "warnings": ["w"],
            "metadata": {"method": "m", "experiment_id": "e1", "inference_details": {"a": 1}, "drift_type_methods": {"b": 2}, "schema_version": "1"}}


def _answer(severity="high", detected=True):
    return {"overall_conclusion": "c", "drift_assessment": {"drift_detected": detected, "severity": severity, "confidence": "high"},
            "findings": ["f"], "possible_causes": [], "recommendations": [], "limitations": []}


# ---- input shaping --------------------------------------------------------------------------------------------------
def test_prepare_input_matches_training_view(di):
    src = _input()
    out = di.prepare_input(src)
    assert [f["name"] for f in out["features"]] == [f"f{i}" for i in range(9, 2, -1)]          # flagged only, highest score first, max 7
    assert out["features_truncated"] is True and out["total_features"] == 30
    assert "experiment_id" not in out["metadata"] and "inference_details" not in out["metadata"] and out["metadata"]["method"] == "m"
    for k in ("overall", "metrics", "warnings", "datasets", "dataset_type"):                      # verdict untouched
        assert out[k] == src[k]
    assert len(src["features"]) == 30 and "experiment_id" in src["metadata"]                    # caller's dict not mutated


def test_prepare_input_no_flagged_features_gives_empty_list(di):
    out = di.prepare_input(_input(n_flagged=0, severity="none", detected=False))
    assert out["features"] == [] and out["features_truncated"] is True


def test_prepare_input_can_send_everything(di, monkeypatch):
    monkeypatch.setenv("INTERPRETER_MATCH_TRAINING_VIEW", "false")
    out = di.prepare_input(_input())
    assert len(out["features"]) == 30 and "experiment_id" in out["metadata"]


def test_prepare_input_rejects_empty(di):
    with pytest.raises(ValueError):
        di.prepare_input({})


# ---- prompt parity with training ------------------------------------------------------------------------------------
def test_compact_matches_training_serialisation(di):
    assert di.compact({"b": [1, {"z": 1, "a": "é"}], "a": None}) == '{"a":null,"b":[1,{"a":"é","z":1}]}'


class _Tok:
    """Stands in for the HF tokenizer: records the chat messages, counts one token per 4 characters."""
    pad_token_id, eos_token_id = 0, 1

    def __init__(self):
        self.msgs, self.kwargs = None, None

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        self.msgs, self.kwargs = msgs, kw
        return "".join(m["content"] for m in msgs)

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": [0] * (len(text) // 4)}


def _bundle(system="SYS", kwargs=None):
    return {"tok": _Tok(), "meta": {"system_prompt": system, "template_kwargs": kwargs if kwargs is not None else {"enable_thinking": False}}}


def test_render_uses_contract_system_prompt_and_compact_user_turn(di):
    b = _bundle()
    payload = {"b": 1, "a": 2}
    di._render(b, payload)
    assert b["tok"].msgs == [{"role": "system", "content": "SYS"}, {"role": "user", "content": '{"a":2,"b":1}'}]
    assert b["tok"].kwargs == {"enable_thinking": False}


def test_fit_prompt_drops_lowest_ranked_features_until_it_fits(di, monkeypatch):
    b = _bundle()
    payload = di.prepare_input(_input())
    full_tokens = len(b["tok"](di._render(b, payload))["input_ids"])
    monkeypatch.setenv("INTERPRETER_MAX_PROMPT_TOKENS", str(full_tokens - 40))
    text = di._fit_prompt(b, payload)
    user = json.loads(b["tok"].msgs[1]["content"])
    assert 0 < len(user["features"]) < 7 and user["features"][0]["name"] == "f9" and user["features_truncated"] is True
    assert text


def test_fit_prompt_raises_when_nothing_left_to_drop(di, monkeypatch):
    monkeypatch.setenv("INTERPRETER_MAX_PROMPT_TOKENS", "5")
    with pytest.raises(RuntimeError, match="too large"):
        di._fit_prompt(_bundle(), di.prepare_input(_input()))


# ---- adapter folder ---------------------------------------------------------------------------------------------------
def test_read_meta_from_notebook_contract(di, tmp_path):
    (tmp_path / "driftguard_contract.json").write_text(json.dumps({
        "base_model": "Qwen/Qwen3.5-0.8B", "base_model_revision": None, "system_prompt": "TRAINED PROMPT",
        "chat_template_kwargs": {"enable_thinking": False}, "eos_ids": [7, 8]}))
    m = di._read_meta(tmp_path)
    assert m["system_prompt"] == "TRAINED PROMPT" and m["template_kwargs"] == {"enable_thinking": False} and m["eos_ids"] == [7, 8]


def test_read_meta_from_mlops_model_config(di, tmp_path):
    (tmp_path / "model_config.json").write_text(json.dumps({"base_model_id": "some/base"}))
    m = di._read_meta(tmp_path)
    assert m["base_model"] == "some/base" and m["system_prompt"] == di.FALLBACK_SYSTEM_PROMPT and m["template_kwargs"] == {}


def test_read_meta_missing_files_is_readable(di, tmp_path):
    with pytest.raises(RuntimeError, match="driftguard_contract.json"):
        di._read_meta(tmp_path)


def test_no_adapter_means_unavailable_status(di, monkeypatch, tmp_path):
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(tmp_path / "nope"))
    r = llm_service.run_llm(_input(), Settings())
    assert r["status"] == "unavailable" and r["interpretation"] is None and "No interpreter model" in r["message"]


def test_interpret_drift_without_adapter_explains_how_to_fix(di, monkeypatch, tmp_path):
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(tmp_path / "nope"))
    with pytest.raises(RuntimeError, match="No interpreter model configured"):
        di.interpret_drift(_input())


# ---- output checks --------------------------------------------------------------------------------------------------
def test_check_output_accepts_moderate_for_medium(di):
    assert di.check_output(_answer("moderate"), _input(severity="medium"))


@pytest.mark.parametrize("bad", [_answer("low"), _answer("high", False)])
def test_check_output_rejects_contradiction_with_detector(di, bad):
    with pytest.raises(RuntimeError, match="detector|drift_detected"):
        di.check_output(bad, _input())


def test_check_output_consistency_can_be_switched_off(di, monkeypatch):
    monkeypatch.setenv("INTERPRETER_ENFORCE_CONSISTENCY", "false")
    assert di.check_output(_answer("low"), _input())


def test_check_output_rejects_missing_fields(di):
    with pytest.raises(RuntimeError, match="missing"):
        di.check_output({"overall_conclusion": "c"}, _input())
    with pytest.raises(RuntimeError, match="JSON object"):
        di.check_output(None, _input())


def test_extract_json_handles_noise(di):
    assert di.extract_json('Sure! ```json\n{"a": {"b": "}"}}\n``` done') == {"a": {"b": "}"}}
    assert di.extract_json("no json") is None and di.extract_json('{"broken": ') is None


# ---- end to end through the app's own llm_service ---------------------------------------------------------------------
def test_local_mode_through_run_llm(di, monkeypatch):
    seen = {}
    monkeypatch.setattr(di, "_run_local", lambda payload: seen.setdefault("payload", payload) and _answer())
    r = llm_service.run_llm(_input(), Settings())
    assert r["status"] == "ok" and r["interpretation"]["drift_assessment"]["severity"] == "high"
    assert len(seen["payload"]["features"]) == 7


def test_contradicting_answer_becomes_failed_status_not_an_interpretation(di, monkeypatch):
    monkeypatch.setattr(di, "_run_local", lambda payload: _answer("low"))
    r = llm_service.run_llm(_input(), Settings())
    assert r["status"] == "failed" and r["interpretation"] is None and "severity" in r["message"]


def test_remote_mode_gets_the_training_view(di, monkeypatch):
    from models.llms import remote_client
    got = {}
    monkeypatch.setenv("INTERPRETER_URL", "http://x")
    monkeypatch.setattr(remote_client, "invoke_remote", lambda p: got.setdefault("p", p) and _answer())
    monkeypatch.setattr(di, "_run_local", lambda p: pytest.fail("local model must not run when a remote one is configured"))
    assert llm_service.run_llm(_input(), Settings())["status"] == "ok"
    assert len(got["p"]["features"]) == 7 and "experiment_id" not in got["p"]["metadata"]


# ---- command line -----------------------------------------------------------------------------------------------------
def test_cli_with_llm_input_file(di, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(di, "_run_local", lambda payload: _answer())
    src, out = tmp_path / "in.json", tmp_path / "out.json"
    src.write_text(json.dumps(_input()))
    assert di.main(["--input", str(src), "--save", str(out)]) == 0
    assert json.loads(out.read_text())["drift_assessment"]["severity"] == "high"
    assert "overall_conclusion" in capsys.readouterr().out


def test_cli_with_raw_drift_result_needs_type(di, tmp_path):
    raw = {k: v for k, v in _input().items() if k not in ("dataset_type", "datasets", "total_features", "features_truncated")}
    src = tmp_path / "raw.json"
    src.write_text(json.dumps(raw))
    with pytest.raises(SystemExit):
        di.main(["--input", str(src)])


def test_cli_with_raw_drift_result(di, monkeypatch, tmp_path):
    monkeypatch.setattr(di, "_run_local", lambda payload: _answer())
    raw = {k: v for k, v in _input().items() if k not in ("dataset_type", "datasets", "total_features", "features_truncated")}
    src = tmp_path / "raw.json"
    src.write_text(json.dumps(raw))
    assert di.main(["--input", str(src), "--type", "tabular"]) == 0


def test_cli_reports_failure_with_exit_code_1(di, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(di, "_run_local", lambda payload: _answer("low"))
    src = tmp_path / "in.json"
    src.write_text(json.dumps(_input()))
    assert di.main(["--input", str(src)]) == 1
    assert "Interpretation failed" in capsys.readouterr().err


def test_cli_folder_mode_builds_the_same_input_as_the_app(di, monkeypatch, tmp_path):
    from conftest import CSV
    from services import drift_service
    seen = {}
    for name in ("ref", "prod"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "d.csv").write_text(CSV)
    fake_drift = drift_service.normalize_result({k: v for k, v in _input().items() if k in ("overall", "metrics", "features", "warnings", "metadata")})
    monkeypatch.setattr(drift_service, "run_drift", lambda t, r, p, s: fake_drift)
    monkeypatch.setattr(di, "_run_local", lambda payload: seen.setdefault("p", payload) and _answer())
    assert di.main(["--type", "tabular", "--reference", str(tmp_path / "ref"), "--production", str(tmp_path / "prod")]) == 0
    assert seen["p"]["dataset_type"] == "tabular" and seen["p"]["datasets"]["reference"]["total_rows"] == 60 and seen["p"]["total_features"] == 30


def test_untrained_modality_is_refused_not_made_up(di, monkeypatch):
    meta = {"modalities": ["tabular", "text"]}
    di.check_modality(meta, "tabular")
    with pytest.raises(RuntimeError, match="timeseries"):
        di.check_modality(meta, "timeseries")
    di.check_modality({"modalities": None}, "timeseries")                 # old contract without the list: no guard
    monkeypatch.setenv("INTERPRETER_ALLOW_UNTRAINED_MODALITIES", "true")
    di.check_modality(meta, "timeseries")


def test_read_meta_reads_modalities(di, tmp_path):
    (tmp_path / "driftguard_contract.json").write_text(json.dumps({"base_model": "b", "modalities": ["unknown"]}))
    assert di._read_meta(tmp_path)["modalities"] is None
    (tmp_path / "driftguard_contract.json").write_text(json.dumps({"base_model": "b", "modalities": ["text", "vision"]}))
    assert di._read_meta(tmp_path)["modalities"] == ["text", "vision"]


def _adapter_dir(root, skip=()):
    root.mkdir(parents=True, exist_ok=True)
    for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"):
        if f not in skip:
            (root / f).write_text("x")
    if "driftguard_contract.json" not in skip:
        (root / "driftguard_contract.json").write_text(json.dumps({"base_model": "Qwen/Qwen3.5-0.8B", "modalities": ["text"]}))
    return root


def test_install_adapter_from_zip_with_wrapping_folder(di, tmp_path, monkeypatch):
    import zipfile
    src = _adapter_dir(tmp_path / "adapter")
    zp = tmp_path / "adapter.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in src.iterdir():
            z.write(f, f"adapter/{f.name}")
    dest = tmp_path / "app" / "adapter"
    dest.mkdir(parents=True); (dest / "old.txt").write_text("old")
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(dest))
    assert di.install_adapter(str(zp)) == dest
    assert (dest / "driftguard_contract.json").is_file() and not (dest / "old.txt").exists()
    assert not (tmp_path / "app" / ".adapter.incoming").exists()


def test_install_adapter_rejects_incomplete_and_keeps_old(di, tmp_path, monkeypatch):
    dest = _adapter_dir(tmp_path / "live")
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(dest))
    bad = _adapter_dir(tmp_path / "bad", skip=("driftguard_contract.json",))
    with pytest.raises(RuntimeError, match="incomplete"):
        di.install_adapter(str(bad))
    assert (dest / "driftguard_contract.json").is_file()                        # the working adapter was not touched


def test_check_reports_missing_adapter_and_ready_cli_exit_codes(di, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(tmp_path / "none"))
    assert di.main(["--check"]) == 1 and "NOT READY" in capsys.readouterr().out
    monkeypatch.setenv("INTERPRETER_URL", "http://x")
    assert di.main(["--check"]) == 0 and "READY" in capsys.readouterr().out


def test_check_flags_missing_packages(di, tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPRETER_ADAPTER_DIR", str(_adapter_dir(tmp_path / "a")))
    lines = di.check_setup()
    assert any("adapter ok" in l and "text" in l for l in lines)
    assert any(l.startswith("PROBLEM") and "requirements-llm.txt" in l for l in lines)   # torch/transformers/peft are not in the test env
