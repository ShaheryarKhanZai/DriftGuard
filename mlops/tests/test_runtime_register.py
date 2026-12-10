"""Serving prompt parity, adapter registration and idempotent deploy. No GPU, no AWS."""
import json
import tarfile
import zipfile
from unittest import mock

import pytest

from driftguard_mlops import deploy, runtime
from driftguard_mlops.prompting import SYSTEM_PROMPT, compact
from driftguard_mlops.register_adapter import AdapterError, register_adapter

CONTRACT = {"base_model": "Qwen/Qwen3.5-0.8B", "system_prompt": "TRAINED", "chat_template_kwargs": {"enable_thinking": False},
            "eos_ids": [5], "max_new_tokens": 640, "modalities": ["vision", "text"], "dataset_sha256": "ab" * 32}


def _adapter(folder, contract=CONTRACT, skip=()):
    folder.mkdir(parents=True, exist_ok=True)
    for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer_config.json"):
        if f not in skip:
            (folder / f).write_bytes(b"x" + f.encode())
    if "driftguard_contract.json" not in skip:
        (folder / "driftguard_contract.json").write_text(json.dumps(contract))
    return folder


def test_read_meta_uses_contract_and_lifts_short_token_limit(tmp_path):
    m = runtime.read_meta(str(_adapter(tmp_path / "a")))
    assert m["system_prompt"] == "TRAINED" and m["template_kwargs"] == {"enable_thinking": False} and m["eos_ids"] == [5]
    assert m["max_new_tokens"] == runtime.MIN_NEW_TOKENS          # the notebook's 640 would cut answers off
    assert m["modalities"] == ["vision", "text"]


def test_unknown_modality_list_from_old_contract_means_no_guard(tmp_path):
    m = runtime.read_meta(str(_adapter(tmp_path / "a", {**CONTRACT, "modalities": ["unknown"]})))
    assert m["modalities"] is None
    runtime.check_modality(m, "timeseries")


def test_check_modality_blocks_untrained_type(tmp_path):
    m = runtime.read_meta(str(_adapter(tmp_path / "a")))
    runtime.check_modality(m, "vision")
    with pytest.raises(runtime.UnsupportedModality, match="timeseries"):
        runtime.check_modality(m, "timeseries")


def test_model_config_folder_keeps_repo_prompt(tmp_path):
    (tmp_path / "model_config.json").write_text(json.dumps({"base_model_id": "b/m"}))
    m = runtime.read_meta(str(tmp_path))
    assert m["base_model"] == "b/m" and m["system_prompt"] == SYSTEM_PROMPT and m["template_kwargs"] == {}


def test_build_prompt_is_the_training_prompt():
    class Tok:
        dg_meta = {"system_prompt": "S", "template_kwargs": {"enable_thinking": False}}
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
            self.seen = (msgs, kw)
            return "p"
    t = Tok()
    assert runtime.build_prompt(t, {"b": 1, "a": 2}) == "p"
    assert t.seen == ([{"role": "system", "content": "S"}, {"role": "user", "content": compact({"a": 2, "b": 1})}], {"enable_thinking": False})


def test_register_adapter_zip_builds_root_level_tar_and_registers(tmp_path):
    src = _adapter(tmp_path / "src")
    zp = tmp_path / "adapter.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in src.iterdir():
            z.write(f, f.name)
    s3, reg = mock.MagicMock(), mock.MagicMock()
    reg.register.return_value = "arn:pkg"
    uploaded = {}
    s3.upload_file.side_effect = lambda path, bucket, key, ExtraArgs=None: uploaded.update(bucket=bucket, key=key, names=tarfile.open(path).getnames())
    res = register_adapter(str(zp), "s3://bkt/ct/adapters", "img:1", reg, s3, {"json_strict_rate": 0.97})
    assert res["package_arn"] == "arn:pkg" and uploaded["bucket"] == "bkt" and uploaded["key"].endswith("/model.tar.gz")
    assert "driftguard_contract.json" in uploaded["names"] and all("/" not in n for n in uploaded["names"])
    reg.ensure_group.assert_called_once()
    assert reg.register.call_args.kwargs["inference_image"] == "img:1"


def test_register_adapter_rejects_incomplete_folder(tmp_path):
    with pytest.raises(AdapterError, match="driftguard_contract.json"):
        register_adapter(str(_adapter(tmp_path / "a", skip=("driftguard_contract.json",))), "s3://b/p", "img", mock.MagicMock(), mock.MagicMock())
    with pytest.raises(AdapterError, match="inference-image"):
        register_adapter(str(_adapter(tmp_path / "b")), "s3://b/p", "", mock.MagicMock(), mock.MagicMock())


def test_register_adapter_rejects_zip_slip(tmp_path):
    zp = tmp_path / "bad.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(AdapterError, match="unsafe"):
        register_adapter(str(zp), "s3://b/p", "img", mock.MagicMock(), mock.MagicMock())


def test_already_deployed_uses_tags():
    sm = mock.MagicMock()
    sm.list_tags.return_value = {"Tags": [{"Key": "deployed_to", "Value": "ep"}]}
    assert deploy.already_deployed(sm, "arn", "ep") and not deploy.already_deployed(sm, "arn", "other")
    sm.list_tags.side_effect = Exception("denied")
    assert deploy.already_deployed(sm, "arn", "ep") is False


def test_deploy_refuses_package_from_another_group():
    sm = mock.MagicMock()
    sm.describe_model_package.return_value = {"ModelApprovalStatus": "Approved", "ModelPackageGroupName": "someone-elses"}
    with pytest.raises(deploy.DeployError, match="group"):
        deploy.deploy("arn", "ep", "role", {"model_package_group": "driftguard-interpreter", "deploy": {}}, [], sm, mock.MagicMock())
