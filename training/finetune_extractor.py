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

Continued training (v4, statements from other countries):
    python finetune_extractor.py --data data --out runs/v4 --init-adapter v3_lora \
        --replay 0.35 --epochs 3 --lr 1e-4 --val-limit 120 --time-budget-min 150

    --init-adapter DIR    start from a trained adapter of the same rank instead of from zero
    --replay 0.0..1.0     share of the Indian training tables kept (all international tables are kept),
                          so the model does not forget the Indian statements
    --val-limit N         validation examples used for the periodic evaluation
    --time-budget-min M   stop after M minutes of training and keep the best checkpoint so far
"""

from __future__ import annotations

import argparse
import json
import random
import time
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


def replay(rows: list[dict], share: float, seed: int) -> list[dict]:
    """All international examples and a seeded share of the Indian ones (records without a country)."""
    if share >= 1.0:
        return rows
    indian = [r for r in rows if "country" not in r]
    table = lambda r: r["id"].rsplit("_", 1)[0]  # noqa: E731
    tables = sorted({table(r) for r in indian})
    keep = set(random.Random(seed).sample(tables, round(share * len(tables))))
    return [r for r in rows if "country" in r or table(r) in keep]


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
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--replay", type=float, default=1.0)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--time-budget-min", type=float, default=None)
    args = ap.parse_args()

    from unsloth import FastLanguageModel  # imported first so that it can patch transformers
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=False, load_in_16bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, bias="none",
        target_modules=TARGET_MODULES, use_gradient_checkpointing="unsloth", random_state=args.seed)
    if args.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = load_file(str(args.init_adapter / "adapter_model.safetensors"))
        result = set_peft_model_state_dict(model, state)
        missing = [k for k in result.missing_keys if "lora_" in k]
        if result.unexpected_keys or missing:
            raise SystemExit(f"adapter does not fit: {len(result.unexpected_keys)} unexpected, "
                             f"{len(missing)} missing LoRA weights")
        print(f"started from {args.init_adapter} ({len(state)} tensors)")

    def to_text(rows):
        return Dataset.from_list([{"text": tokenizer.apply_chat_template(
            r["messages"], tokenize=False, enable_thinking=False)} for r in rows])

    train_rows = replay(load_split(args.data / "train.jsonl", args.fraction, args.seed), args.replay, args.seed)
    val_rows = load_split(args.data / "val.jsonl")
    if args.val_limit and args.val_limit < len(val_rows):
        val_rows = random.Random(args.seed).sample(val_rows, args.val_limit)
    train, val = to_text(train_rows), to_text(val_rows)
    n_intl = sum("country" in r for r in train_rows)
    print(f"train {len(train)} ({n_intl} international)  val {len(val)}")

    class TimeBudget(TrainerCallback):
        """Ends training once the budget is spent; the best checkpoint so far is kept."""
        def __init__(self, minutes):
            self.limit, self.start = minutes * 60 if minutes else None, time.time()

        def on_step_end(self, a, state, control, **kw):
            if self.limit and time.time() - self.start > self.limit:
                print(f"time budget reached at step {state.global_step}")
                control.should_training_stop = True
                control.should_evaluate = control.should_save = True
            return control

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
        callbacks=[TimeBudget(args.time_budget_min)],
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
