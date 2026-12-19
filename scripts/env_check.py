"""FinSight environment check: verifies every component the project depends on.

Run:  .venv\\Scripts\\python.exe scripts\\env_check.py
"""
import importlib
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
RESULTS = []


def check(name):
    def wrap(fn):
        t0 = time.time()
        try:
            detail = fn() or ""
            RESULTS.append(("PASS", name, detail, time.time() - t0))
        except Exception as e:  # noqa: BLE001
            RESULTS.append(("FAIL", name, f"{type(e).__name__}: {e}", time.time() - t0))
            traceback.print_exc()
        return fn
    return wrap


@check("PyTorch + CUDA GPU")
def _():
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    p = torch.cuda.get_device_properties(0)
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    (x @ x).sum().item()
    return f"torch {torch.__version__}, {p.name}, {p.total_memory/1e9:.1f} GB, bf16 matmul OK"


@check("Library imports")
def _():
    mods = ["transformers", "peft", "trl", "datasets", "accelerate", "sentence_transformers",
            "docling", "pymupdf", "pdfplumber", "qdrant_client", "rank_bm25", "sklearn",
            "scipy", "statsmodels", "pandas", "plotly", "jinja2", "streamlit", "yfinance",
            "ollama", "seqeval", "evaluate", "lxml"]
    vers = []
    for m in mods:
        mod = importlib.import_module(m)
        vers.append(f"{m}={getattr(mod, '__version__', '?')}")
    return ", ".join(vers)


@check("Transformers knows Qwen3.5 architecture")
def _():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-2B")
    return f"model_type={cfg.model_type}"


PROMPT = ('Extract as JSON with keys metric, value, unit, year. Output JSON only: '
          '"Revenue from operations was Rs 1,38,279 crore in FY2025."')


@check("Qwen3.5-2B (main model) loads via Transformers and generates JSON")
def _():
    # 2B in bf16 is ~4.5 GB > 4 GB VRAM, so device_map="auto" offloads part to CPU RAM.
    # Training of 2B happens on Kaggle/Colab; this only proves the architecture runs here.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen3.5-2B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto",
                                                 max_memory={0: "3GiB", "cpu": "12GiB"})
    inputs = tok.apply_chat_template([{"role": "user", "content": PROMPT}],
                                     add_generation_prompt=True, return_tensors="pt",
                                     return_dict=True, enable_thinking=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    mem = torch.cuda.max_memory_allocated() / 1e9
    del model
    torch.cuda.empty_cache()
    return f"peak GPU {mem:.2f} GB | output: {text[:150]!r}"


@check("Qwen3.5-2B via Ollama (how the app runs it locally)")
def _():
    import time as _t
    import ollama
    t0 = _t.time()
    r = ollama.chat(model="qwen3.5:2b", messages=[{"role": "user", "content": PROMPT}],
                    format="json", think=False, options={"temperature": 0})
    tok_s = r.eval_count / (r.eval_duration / 1e9) if r.eval_duration else 0
    return f"{tok_s:.0f} tokens/s, {(_t.time()-t0):.1f}s | output: {r.message.content[:150]!r}"


@check("DistilBERT loads on GPU (classifier fine-tuning)")
def _():
    from transformers import AutoModelForSequenceClassification
    m = AutoModelForSequenceClassification.from_pretrained(
        "distilbert/distilbert-base-uncased", num_labels=5).to("cuda")
    return f"{sum(p.numel() for p in m.parameters())/1e6:.0f}M params"


@check("bge-small embeddings + Qdrant (local) + BM25")
def _():
    from qdrant_client import QdrantClient, models
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    docs = ["EBITDA margin declined due to commodity costs", "Net debt reduced to zero",
            "Dividend of Rs 25 per share recommended"]
    vecs = emb.encode(docs, normalize_embeddings=True)
    q = QdrantClient(":memory:")
    q.create_collection("t", vectors_config=models.VectorParams(size=vecs.shape[1],
                                                                distance=models.Distance.COSINE))
    q.upsert("t", [models.PointStruct(id=i, vector=v.tolist(), payload={"text": d})
                   for i, (d, v) in enumerate(zip(docs, vecs))])
    hit = q.query_points("t", query=emb.encode("why did profitability fall",
                                               normalize_embeddings=True).tolist(), limit=1).points[0]
    bm = BM25Okapi([d.lower().split() for d in docs]).get_scores("debt".split())
    return f"vector top hit: {hit.payload['text']!r}; BM25 top: {docs[int(bm.argmax())]!r}"


@check("Docling parses a financial-statement page")
def _():
    import pymupdf
    from docling.document_converter import DocumentConverter
    src = pymupdf.open("data/raw/annual_reports/maruti/MSIL_FY2026.pdf")
    one = pymupdf.open()
    one.insert_pdf(src, from_page=221, to_page=221)  # balance sheet spread (2 printed pages)
    one.save("data/processed/_docling_test.pdf")
    doc = DocumentConverter().convert("data/processed/_docling_test.pdf").document
    tables = doc.tables
    shape = tables[0].export_to_dataframe(doc=doc).shape if tables else None
    return f"{len(tables)} table(s) found, first table shape {shape}"


@check("Market data (yfinance)")
def _():
    import yfinance as yf
    px = yf.Ticker("M&M.NS").history(period="5d")["Close"]
    assert len(px), "no prices returned"
    return f"M&M.NS last close {px.iloc[-1]:.1f}"


@check("Datasets present on disk")
def _():
    from pathlib import Path
    need = ["finer139/train.jsonl", "tatqa/tatqa_dataset_train.json", "finqa/train.json",
            "indfin_bench/IndFin-Bench.csv", "financebench/financebench_open_source.jsonl",
            "fin_rate/qa/DR-QA.json"]
    missing = [n for n in need if not (Path("data/external") / n).exists()]
    assert not missing, f"missing {missing}"
    pdfs = list(Path("data/raw/annual_reports").rglob("*.pdf"))
    return f"{len(need)} datasets OK, {len(pdfs)} annual-report PDFs"


if __name__ == "__main__":
    print("\n" + "=" * 90)
    for status, name, detail, secs in RESULTS:
        print(f"[{status}] {name}  ({secs:.1f}s)\n        {detail}")
    print("=" * 90)
    fails = sum(r[0] == "FAIL" for r in RESULTS)
    print(f"{len(RESULTS) - fails}/{len(RESULTS)} checks passed")
