# FinSight as a Hugging Face Docker Space (free CPU hardware). One container runs Ollama
# and the API with the web page on port 7860. The models are downloaded while the image
# is built, so a restart does not fetch them again.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl zstd ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://ollama.com/install.sh | sh

RUN useradd -m -u 1000 user
ENV HOME=/home/user PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OLLAMA_MODELS=/home/user/ollama HF_HOME=/home/user/app/checkpoints/huggingface
WORKDIR /home/user/app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY --chown=user . .
USER user

# classifier, search embedder and extractor from the Hugging Face model repo; the extractor is
# registered in Ollama and its download removed, and the summary and chat model is pulled
RUN python scripts/fetch_models.py --no-create --source hf --hf-repo PrashaGujrati/finsight-models \
    && (ollama serve >/dev/null 2>&1 &) \
    && until ollama list >/dev/null 2>&1; do sleep 1; done \
    && ollama create finsight-extractor-v4 -f checkpoints/extractor_gguf_v4/Modelfile \
    && ollama pull qwen3.5:2b \
    && rm -f checkpoints/extractor_gguf_v4/*.gguf

EXPOSE 7860
CMD ["sh", "start.sh"]
