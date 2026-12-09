"""Fine-tune the interpreter (LoRA / QLoRA) with plain transformers + peft.

SageMaker contract: channels in /opt/ml/input/data/{train,validation}, hyperparameters in
/opt/ml/input/config/hyperparameters.json, artifacts to /opt/ml/model. Locally: pass paths as arguments.
Heavy imports are lazy so `--dry-run` and the tests work without a GPU or transformers.
"""
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from .config import load_config
from .profile import build_profile
from .prompting import build_messages
from .splits import read_jsonl

SM_HP = "/opt/ml/input/config/hyperparameters.json"


def sagemaker_hyperparameters(path: str = SM_HP) -> Dict[str, Any]:
    """SageMaker stores every hyperparameter as a JSON-encoded string."""
    if not Path(path).exists():
        return {}
    out = {}
    for k, v in json.loads(Path(path).read_text()).items():
        try:
            out[k] = json.loads(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def format_example(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    return build_messages(rec["input"], rec["output"])


def plan(records: List[Dict[str, Any]], hp: Dict[str, Any]) -> Dict[str, Any]:
    chars = [sum(len(m["content"]) for m in format_example(r)) for r in records]
    est = [c / 3.2 for c in chars]            # rough chars-per-token for JSON text
    over = sum(1 for e in est if e > hp["max_seq_len"])
    steps = max(1, len(records) // (hp["per_device_batch_size"] * hp["grad_accum_steps"])) * hp["epochs"]
    return {"n_examples": len(records), "est_tokens_mean": round(sum(est) / max(len(est), 1)), "est_tokens_max": round(max(est or [0])),
            "examples_over_max_seq_len": over, "optimizer_steps": steps, "hyperparameters": hp}


def run_training(train_path: str, val_path: str, out_dir: str, hp: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    base = hp["base_model_id"]
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = None
    if hp["method"] == "qlora" and cuda:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    dtype = torch.bfloat16 if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=quant, torch_dtype=dtype, device_map="auto" if cuda else None)
    if quant is not None:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
                                             target_modules="all-linear", task_type="CAUSAL_LM"))

    def encode(rec):
        msgs = format_example(rec)
        prompt = tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        ids = tok(full, add_special_tokens=False)["input_ids"]
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"]) if full.startswith(prompt) else 0
        if len(ids) > hp["max_seq_len"]:
            return None
        return {"input_ids": ids, "labels": [-100] * n_prompt + ids[n_prompt:]}  # learn only the answer

    class Rows(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]

    def build(path):
        rows = [encode(r) for r in read_jsonl(path)]
        kept = [r for r in rows if r]
        return Rows(kept), len(rows) - len(kept)

    train_ds, skipped = build(train_path)
    val_ds, _ = build(val_path)
    if len(train_ds) == 0:
        raise ValueError("No training examples fit within max_seq_len")

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([b["input_ids"] + [pad] * (m - len(b["input_ids"])) for b in batch]),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch]),
                "labels": torch.tensor([b["labels"] + [-100] * (m - len(b["labels"])) for b in batch])}

    args = TrainingArguments(output_dir=os.path.join(out_dir, "_trainer"), num_train_epochs=hp["epochs"], learning_rate=hp["learning_rate"],
                             per_device_train_batch_size=hp["per_device_batch_size"], per_device_eval_batch_size=hp["per_device_batch_size"],
                             gradient_accumulation_steps=hp["grad_accum_steps"], lr_scheduler_type="cosine", warmup_ratio=0.03,
                             logging_steps=10, eval_strategy="epoch" if len(val_ds) else "no", save_strategy="no", report_to="none",
                             bf16=cuda and torch.cuda.is_bf16_supported(), use_cpu=not cuda, seed=hp["seed"], remove_unused_columns=False,
                             gradient_checkpointing=cuda, optim="paged_adamw_8bit" if quant is not None else "adamw_torch")
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds if len(val_ds) else None, data_collator=collate)
    trainer.train()

    out = Path(out_dir)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    hist = trainer.state.log_history
    metrics = {"train_loss": next((h["loss"] for h in reversed(hist) if "loss" in h), None),
               "eval_loss": next((h["eval_loss"] for h in reversed(hist) if "eval_loss" in h), None),
               "n_train": len(train_ds), "n_skipped_too_long": skipped}
    return metrics


def main(train_path: str, val_path: str, model_dir: str, overrides: Dict[str, Any], dry_run: bool = False, config: str = None) -> Dict[str, Any]:
    cfg = load_config(config)
    hp = {**cfg["training"], **sagemaker_hyperparameters(), **{k: v for k, v in overrides.items() if v is not None}}
    train_records = read_jsonl(train_path)
    p = plan(train_records, hp)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    (Path(model_dir) / "training_plan.json").write_text(json.dumps(p, indent=2))
    print(json.dumps(p, indent=2))
    if dry_run:
        return {"dry_run": True, **p}
    metrics = run_training(train_path, val_path, model_dir, hp)
    (Path(model_dir) / "model_config.json").write_text(json.dumps({"base_model_id": hp["base_model_id"], "method": hp["method"], "max_seq_len": hp["max_seq_len"]}, indent=2))
    (Path(model_dir) / "training_metrics.json").write_text(json.dumps(metrics, indent=2))
    (Path(model_dir) / "reference_profile.json").write_text(json.dumps(build_profile([r["input"] for r in train_records])))
    return metrics
