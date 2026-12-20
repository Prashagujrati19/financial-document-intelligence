#!/bin/sh
# Start Ollama, pull the model that writes summaries and chat answers, and register
# the extractor once the app has downloaded its GGUF into the shared volume.
set -e
ollama serve &
until ollama list >/dev/null 2>&1; do sleep 1; done

ollama list | grep -q "^qwen3.5:2b" || ollama pull qwen3.5:2b

dir=/models/extractor_gguf_v4
until [ -f "$dir/finsight-extractor-q8_0.gguf" ] && [ -f "$dir/Modelfile" ]; do
  echo "waiting for the extractor download"; sleep 10
done
ollama list | grep -q "^finsight-extractor-v4" || ollama create finsight-extractor-v4 -f "$dir/Modelfile"
echo "models ready"
wait
