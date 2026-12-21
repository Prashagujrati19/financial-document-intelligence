# The FinSight API and web page. The language models run in the ollama service
# (docker-compose.yml); the page classifier, search embedder and extractor GGUF are
# downloaded from the GitHub releases on first start into the checkpoints volume.
# With FINSIGHT_DEMO=1 the ten processed reports are downloaded too, so the page opens
# with data in it.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/checkpoints/huggingface

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY finsight finsight
COPY scripts scripts
COPY models models
COPY results/analysis results/analysis

EXPOSE 8000
CMD ["sh", "-c", "python scripts/fetch_models.py --no-create ${FINSIGHT_DEMO:+--demo} && uvicorn finsight.api.app:app --host 0.0.0.0 --port 8000"]
