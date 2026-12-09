"""CPU smoke test of the real training and prediction code on a tiny randomly initialised model.
It proves the code path (tokenisation, label masking, Trainer, LoRA save/load, generation) works.
It says nothing about model quality. Skipped when torch/transformers/peft are missing."""
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from driftguard_mlops import make_sample_data  # noqa: E402
from driftguard_mlops.prompting import compact  # noqa: E402
from driftguard_mlops.splits import write_jsonl  # noqa: E402

CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def tiny_base(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    recs = make_sample_data.make_records(40)
    corpus = [compact(r["input"]) + compact(r["output"]) for r in recs]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(path)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=2048, n_embd=32, n_layer=2, n_head=2)).save_pretrained(path)


def test_train_save_load_generate(tmp_path):
    from driftguard_mlops import predict, train
    base = tmp_path / "base"
    tiny_base(str(base))
    recs = make_sample_data.make_records(24)
    write_jsonl(str(tmp_path / "train.jsonl"), recs[:20])
    write_jsonl(str(tmp_path / "val.jsonl"), recs[20:])
    hp = {"base_model_id": str(base), "method": "lora", "epochs": 1, "learning_rate": 1e-3, "per_device_batch_size": 2, "grad_accum_steps": 1,
          "max_seq_len": 2048, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "seed": 1}
    out = tmp_path / "model"
    metrics = train.run_training(str(tmp_path / "train.jsonl"), str(tmp_path / "val.jsonl"), str(out), hp)
    assert metrics["n_train"] == 20 and metrics["train_loss"] is not None
    (out / "model_config.json").write_text(json.dumps({"base_model_id": str(base)}))
    assert (out / "adapter_config.json").exists()
    model, tok = predict.load_hf(str(out))
    text = predict.generate_one(model, tok, recs[0]["input"], max_new_tokens=8)
    assert isinstance(text, str)
