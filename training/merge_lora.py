"""Merge the extraction LoRA adapter into the base weights for serving.

Ollama no longer loads LoRA adapters, and the GGUF written by the training
environment uses tensor names the local Ollama runtime does not read. Merging
here and importing the safetensors lets Ollama quantise the fine-tuned model to
the same level (Q8_0) as the base model it is compared against.

    python training/merge_lora.py --adapter checkpoints/extractor_lora_r16/lora \
        --out checkpoints/extractor_merged_r16
    ollama create finsight-extractor -q q8_0 -f checkpoints/extractor_merged_r16/Modelfile
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

MODELFILE = """FROM .
PARAMETER temperature 0
PARAMETER presence_penalty 0
PARAMETER num_ctx 6144
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base_name = json.loads((args.adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    print(f"base {base_name}")
    model = AutoModelForImageTextToText.from_pretrained(base_name, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(base_name).save_pretrained(args.out)
    (args.out / "Modelfile").write_text(MODELFILE)
    print(f"merged model written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
