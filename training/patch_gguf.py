"""Write the fine-tuned weights into the base model's GGUF file.

The local Ollama runtime cannot load the GGUF produced in the training
environment (its llama.cpp names the Qwen3.5 recurrent-layer tensors
differently) and cannot import safetensors on Windows. The fine-tune only
changes the matrices the LoRA adapter targets, so this script copies the GGUF
that Ollama already serves for the base model and replaces those matrices with
the merged weights, quantised to the same type (Q8_0). Every other tensor and
all metadata stay byte-for-byte identical, which also keeps the base-vs-tuned
comparison free of quantisation differences.

    python training/patch_gguf.py --base-gguf <ollama blob of qwen3.5:2b> \
        --merged checkpoints/extractor_merged_r16 --out checkpoints/extractor_gguf/finsight-extractor-q8_0.gguf
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

HF_TO_GGUF = {
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
}
HF_KEY = re.compile(r"model\.language_model\.layers\.(\d+)\.(mlp\.\w+|self_attn\.\w+)\.weight$")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", type=Path, required=True)
    ap.add_argument("--merged", type=Path, required=True, help="directory with the merged model.safetensors")
    ap.add_argument("--adapter", type=Path, default=Path("checkpoints/extractor_lora_r16/lora"),
                    help="adapter used for the merge; decides which matrices are replaced")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    import gguf
    from safetensors import safe_open

    # Matrices the adapter touched, as GGUF tensor names.
    with safe_open(args.adapter / "adapter_model.safetensors", "np") as f:
        touched = set()
        for k in f.keys():
            m = re.search(r"layers\.(\d+)\.(mlp\.\w+|self_attn\.\w+)\.lora_A", k)
            if m:
                touched.add(f"blk.{m.group(1)}.{HF_TO_GGUF[m.group(2)]}.weight")

    merged = {}
    with safe_open(args.merged / "model.safetensors", "pt") as f:
        for k in f.keys():
            m = HF_KEY.match(k)
            if m and m.group(2) in HF_TO_GGUF:
                name = f"blk.{m.group(1)}.{HF_TO_GGUF[m.group(2)]}.weight"
                if name in touched:
                    merged[name] = f.get_tensor(k).float().numpy()
    missing = touched - set(merged)
    if missing:
        raise SystemExit(f"merged weights missing for {sorted(missing)[:5]}")

    reader = gguf.GGUFReader(args.base_gguf)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(args.out, arch=arch, endianess=reader.endianess)

    # Layout check: the base tensor in the GGUF and the merged weight must have the
    # same shape and differ only by the fine-tuning update plus quantisation noise.
    replaced = {}
    worst = 0.0
    for t in reader.tensors:
        if t.name not in merged:
            continue
        if t.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            raise SystemExit(f"{t.name} is {t.tensor_type.name}, expected Q8_0")
        base = gguf.quants.dequantize(t.data, t.tensor_type)
        new = merged[t.name]
        if base.shape != new.shape:
            raise SystemExit(f"{t.name}: GGUF {base.shape} vs merged {new.shape}")
        rel = float(np.linalg.norm(new - base) / np.linalg.norm(base))
        worst = max(worst, rel)
        if rel > 0.05:
            raise SystemExit(f"{t.name}: merged weight differs from base by {rel:.3f}; layouts do not match")
        replaced[t.name] = gguf.quants.quantize(new, gguf.GGMLQuantizationType.Q8_0)
    print(f"replacing {len(replaced)} tensors; largest relative change {worst:.4f}")

    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    for t in reader.tensors:
        data = replaced.get(t.name, t.data)
        writer.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        writer.write_tensor_data(replaced.get(t.name, t.data), tensor_endianess=reader.endianess)
    writer.close()
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
