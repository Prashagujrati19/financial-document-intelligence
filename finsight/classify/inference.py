"""Load the trained page classifier for use in the pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from finsight.classify.data import LABELS, normalise
from finsight.config import ROOT

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "page_classifier_distilbert"


class PageClassifier:
    """DistilBERT page-type classifier with its fitted temperature."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str | None = None, max_len: int = 512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, use_kernels=False).to(self.device).eval()
        self.temperature = json.loads((checkpoint / "temperature.json").read_text())["temperature"]

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok([normalise(t) for t in texts[i:i + batch]], truncation=True,
                           max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float() / self.temperature
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def __call__(self, texts: list[str]) -> list[tuple[str, float]]:
        """(label, probability) for each page."""
        probs = self.predict_proba(texts)
        return [(LABELS[i], float(p[i])) for p, i in zip(probs, probs.argmax(1))]
