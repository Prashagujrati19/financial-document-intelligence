# finsight-extractor-v4

LoRA adapter for [Qwen3.5-2B](https://huggingface.co/unsloth/Qwen3.5-2B) that reads one financial
statement (income statement, balance sheet or cash flow statement) as page text and returns its
figures as JSON: unit, period columns and a fixed set of metrics. Trained on Indian NSE filings and
annual-report layouts (v3), then on statements from European ESEF reports (v4). Results and the
training set-up are in [docs/INTERNATIONAL.md](../../docs/INTERNATIONAL.md).

| File | What it is |
|---|---|
| `adapter_model.safetensors`, `adapter_config.json` | The adapter: rank 16, alpha 32, on the attention and MLP projections |
| `Modelfile` | Ollama definition for the quantised model |

The quantised model for Ollama (`finsight-extractor-q8_0.gguf`, 2.0 GB, Q8_0) is too large for the
repository and is attached to the
[v4 release](https://github.com/Prashagujrati19/financial-document-intelligence/releases/tag/extractor-v4).

## Running it in Ollama

```bash
# download finsight-extractor-q8_0.gguf from the release into this folder, then
ollama create finsight-extractor-v4 -f models/finsight-extractor-v4/Modelfile
python scripts/process_report.py --pdf <report.pdf> --doc-id <id> --company <name> \
    --fiscal-year <year> --model finsight-extractor-v4
```

The prompt the model expects is built by `finsight.extraction.prompt.messages(statement, text,
version=2)`; free-form JSON output (`format="json"`) works better than a JSON schema, which fixes
the order of the metrics.

## Rebuilding the GGUF from the adapter

```bash
python training/merge_lora.py --adapter models/finsight-extractor-v4 --out checkpoints/extractor_merged_v4
python training/patch_gguf.py --base-gguf <Ollama qwen3.5:2b blob> --merged checkpoints/extractor_merged_v4 \
    --out models/finsight-extractor-v4/finsight-extractor-q8_0.gguf
```

## Limits

Text input only (no scanned pages). Lines a statement does not print are left out rather than
filled; on US 10-K statements it also leaves out some printed lines (cost of revenue, gross profit,
operating income), as no US statements were in training.
