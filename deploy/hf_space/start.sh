#!/bin/sh
# Start Ollama, copy the processed reports into place on first start, then serve the app.
set -e
ollama serve >/dev/null 2>&1 &
until ollama list >/dev/null 2>&1; do sleep 1; done

mkdir -p data/processed/vectors
[ -f data/finsight.db ] || cp seed/finsight.db data/finsight.db
cp -n seed/vectors/*.npy data/processed/vectors/ 2>/dev/null || true

exec uvicorn finsight.api.app:app --host 0.0.0.0 --port 7860
