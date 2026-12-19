"""LoRA fine-tuning of Qwen3.5-2B for statement extraction.

Runs on a single 16 GB GPU (Kaggle or Colab T4). Uses Unsloth with a 16-bit base
model: Unsloth's Qwen3.5 guidance advises against 4-bit QLoRA for this family.
Loss is computed on the assistant reply only.

Usage (on the GPU machine):
    pip install unsloth
    python finetune_extractor.py --data data/processed/extraction --out runs/r16

Options for the experiments in docs/DESIGN.md:
    --rank 8|16|32        LoRA rank
    --fraction 0.1..1.0   share of training tables used
    --export-gguf         also write a q4_k_m GGUF for Ollama
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

BASE_MODEL = "unsloth/Qwen3.5-2B"
MAX_SEQ_LEN = 3840
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_split(path: Path, fraction: float = 1.0, seed: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    if fraction >= 1.0:
        return rows
    # Sample whole tables so that all renderings of a table stay together.
    table = lambda r: r["id"].rsplit("_", 1)[0]  # noqa: E731  "<filing>_<statement>_<rendering>"
    tables = sorted({table(r) for r in rows})
    keep = set(random.Random(seed).sample(tables, max(1, round(fraction * len(tables)))))
    return [r for r in rows if table(r) in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--export-gguf", action="store_true")
    args = ap.parse_args()

    from unsloth import FastLanguageModel  # imported first so that it can patch transformers
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=False, load_in_16bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, bias="none",
        target_modules=TARGET_MODULES, use_gradient_checkpointing="unsloth", random_state=args.seed)

    def to_text(rows):
        return Dataset.from_list([{"text": tokenizer.apply_chat_template(
            r["messages"], tokenize=False, enable_thinking=False)} for r in rows])

    train = to_text(load_split(args.data / "train.jsonl", args.fraction, args.seed))
    val = to_text(load_split(args.data / "val.jsonl"))
    print(f"train {len(train)}  val {len(val)}")

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=val,
        args=SFTConfig(
            output_dir=str(args.out),
            dataset_text_field="text",
            max_length=MAX_SEQ_LEN,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.05,
            weight_decay=0.01,
            optim="adamw_8bit",
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=50,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            report_to="none",
            seed=args.seed,
        ),
    )
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    result = trainer.train()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "lora")
    tokenizer.save_pretrained(args.out / "lora")
    (args.out / "train_log.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "train": result.metrics,
         "history": trainer.state.log_history}, indent=1))

    if args.export_gguf:
        model.save_pretrained_gguf(str(args.out / "gguf"), tokenizer, quantization_method="q4_k_m")


if __name__ == "__main__":
    main()
