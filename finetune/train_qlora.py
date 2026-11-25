"""QLoRA fine-tuning of the base model on the harness chat records (run on a T4 GPU).

    python train_qlora.py --config config.json [--max-steps 20]

Loss is computed on assistant turns only, so the model learns to plan tool calls and to write
evidence-based answers, not to reproduce prompts. Output: adapter/ with
adapter_model.safetensors and adapter_config.json, plus training_log.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def to_text(records: list[dict], tokenizer) -> list[str]:
    """Render each chat record with the base model's own chat template (as at run time)."""
    return [tokenizer.apply_chat_template(r["messages"], tokenize=False,
                                          add_generation_prompt=False) for r in records]


def main(argv=None) -> int:  # pragma: no cover - needs a CUDA GPU and unsloth
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--max-steps", type=int, default=-1, help="for a quick smoke run")
    ap.add_argument("--out", default="adapter")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    root = Path(args.config).parent
    tr = cfg["training"]

    from unsloth import FastLanguageModel  # noqa: I001  (must be imported first)
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["training_checkpoint"], max_seq_length=tr["max_seq_length"],
        dtype=None, load_in_4bit=True)
    lora = cfg["lora"]
    model = FastLanguageModel.get_peft_model(
        model, r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias=lora["bias"],
        use_gradient_checkpointing=tr["gradient_checkpointing"], random_state=tr["seed"])
    train = Dataset.from_dict({"text": to_text(load_jsonl(root / cfg["data"]["train"]),
                                                tokenizer)})
    dev = Dataset.from_dict({"text": to_text(load_jsonl(root / cfg["data"]["dev"]), tokenizer)})
    bf16 = torch.cuda.is_bf16_supported()
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=train, eval_dataset=dev,
        args=SFTConfig(
            dataset_text_field="text", max_seq_length=tr["max_seq_length"], packing=False,
            output_dir="checkpoints", num_train_epochs=tr["epochs"], max_steps=args.max_steps,
            per_device_train_batch_size=tr["per_device_batch_size"],
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=tr["gradient_accumulation_steps"],
            learning_rate=tr["learning_rate"], lr_scheduler_type=tr["lr_scheduler"],
            warmup_ratio=tr["warmup_ratio"], weight_decay=tr["weight_decay"],
            optim=tr["optimizer"], fp16=not bf16, bf16=bf16, seed=tr["seed"],
            logging_steps=tr["logging_steps"], eval_strategy="steps",
            eval_steps=tr["eval_steps"], save_steps=tr["save_steps"], save_total_limit=2,
            report_to="none"))
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    t0 = time.time()
    stats = trainer.train()
    model.save_pretrained(args.out)  # adapter_model.safetensors + adapter_config.json
    tokenizer.save_pretrained(args.out)
    log = {"config": cfg, "train_runtime_s": round(time.time() - t0),
           "metrics": stats.metrics, "log_history": trainer.state.log_history,
           "gpu": torch.cuda.get_device_name(0), "n_train": len(train), "n_dev": len(dev)}
    Path(args.out, "training_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(stats.metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
