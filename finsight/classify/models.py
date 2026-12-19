"""Three page classifiers of increasing capacity.

1. Logistic regression on TF-IDF n-grams (classical baseline).
2. MLP on TF-IDF features, written and trained from scratch in PyTorch (~1M parameters).
3. DistilBERT, fully fine-tuned on the first 512 tokens of each page.

All three return class probabilities so that they can be compared on the same
metrics. The neural models are calibrated with temperature scaling on the
validation set.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from finsight.classify.data import LABELS, PageSet, normalise

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = len(LABELS)


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse square-root frequency weights, normalised to mean 1."""
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def val_macro_f1(y, probs) -> float:
    return f1_score(y, probs.argmax(1), labels=list(range(N_CLASSES)), average="macro", zero_division=0)


# --------------------------------------------------------------------------- calibration

def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature T minimising validation NLL of softmax(logits / T)."""
    z = torch.tensor(logits, dtype=torch.float32)
    t = torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return torch.softmax(torch.tensor(logits) / temperature, dim=1).numpy()


# --------------------------------------------------------------------------- 1. baseline

class TfidfLogReg:
    name = "logreg"

    def __init__(self, C_grid=(0.3, 1.0, 3.0, 10.0)):
        self.C_grid = C_grid

    def fit(self, train: PageSet, val: PageSet) -> "TfidfLogReg":
        self.vec = TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), min_df=2,
                                   max_features=50_000, sublinear_tf=True)
        X_tr, X_va = self.vec.fit_transform(train.texts), None
        X_va = self.vec.transform(val.texts)
        best = None
        for C in self.C_grid:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
            clf.fit(X_tr, train.y)
            score = val_macro_f1(val.y, clf.predict_proba(X_va))
            if best is None or score > best[0]:
                best = (score, C, clf)
        self.val_f1, self.C, self.clf = best
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform(texts))


# --------------------------------------------------------------------------- 2. MLP

class MLP(nn.Module):
    def __init__(self, n_in: int, hidden=(128, 64), dropout: float = 0.3):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, N_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class TfidfMLP:
    name = "mlp"

    def __init__(self, vocab: int = 8000, hidden=(128, 64), dropout: float = 0.3,
                 weighted: bool = True, epochs: int = 40, lr: float = 1e-3, batch: int = 64,
                 patience: int = 8, seed: int = 0):
        self.vocab, self.hidden, self.dropout, self.weighted = vocab, hidden, dropout, weighted
        self.epochs, self.lr, self.batch, self.patience, self.seed = epochs, lr, batch, patience, seed

    def _x(self, texts):
        return torch.tensor(self.vec.transform(texts).toarray(), dtype=torch.float32)

    def fit(self, train: PageSet, val: PageSet) -> "TfidfMLP":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.vec = TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), min_df=2,
                                   max_features=self.vocab, sublinear_tf=True)
        self.vec.fit(train.texts)
        X_tr, X_va = self._x(train.texts).to(DEVICE), self._x(val.texts).to(DEVICE)
        y_tr = torch.tensor(train.y).to(DEVICE)

        self.model = MLP(X_tr.shape[1], self.hidden, self.dropout).to(DEVICE)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        weight = class_weights(train.y).to(DEVICE) if self.weighted else None
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        best, best_state, wait = -1.0, None, 0
        self.history = []
        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(y_tr), device=DEVICE)
            total = 0.0
            for i in range(0, len(perm), self.batch):
                idx = perm[i:i + self.batch]
                loss = F.cross_entropy(self.model(X_tr[idx]), y_tr[idx], weight=weight)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            logits = self._logits(X_va)
            score = val_macro_f1(val.y, softmax(logits))
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(y_tr), "val_macro_f1": score})
            if score > best:
                best, best_state, wait = score, copy.deepcopy(self.model.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.val_f1 = best
        self.temperature = fit_temperature(self._logits(X_va), val.y)
        return self

    @torch.no_grad()
    def _logits(self, X) -> np.ndarray:
        self.model.eval()
        return self.model(X).cpu().numpy()

    def predict_logits(self, texts) -> np.ndarray:
        return self._logits(self._x(texts).to(DEVICE))

    def predict_proba(self, texts, calibrated: bool = True) -> np.ndarray:
        return softmax(self.predict_logits(texts), self.temperature if calibrated else 1.0)


# --------------------------------------------------------------------------- 3. DistilBERT

class DistilBertClassifier:
    name = "distilbert"
    checkpoint = "distilbert/distilbert-base-uncased"

    def __init__(self, max_len: int = 512, epochs: int = 4, lr: float = 3e-5, batch: int = 8,
                 accum: int = 2, oversample: int = 0, seed: int = 0):
        # oversample: minimum number of examples per class in each epoch. The statement classes
        # have 10-20 training pages, too few for a 67M-parameter model to separate them.
        self.max_len, self.epochs, self.lr, self.batch, self.accum, self.seed = max_len, epochs, lr, batch, accum, seed
        self.oversample = oversample

    def _encode(self, texts):
        return self.tok([normalise(t) for t in texts], truncation=True, max_length=self.max_len,
                        padding="max_length", return_tensors="pt")

    def fit(self, train: PageSet, val: PageSet) -> "DistilBertClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        torch.manual_seed(self.seed)
        self.tok = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint, num_labels=N_CLASSES, id2label=dict(enumerate(LABELS)), use_kernels=False,
            label2id={l: i for i, l in enumerate(LABELS)}).to(DEVICE)
        self.n_params = sum(p.numel() for p in self.model.parameters())

        enc = self._encode(train.texts)
        y = torch.tensor(train.y)
        index = np.arange(len(y))
        if self.oversample:
            rng = np.random.default_rng(self.seed)
            extra = [rng.choice(np.flatnonzero(train.y == c), self.oversample - n)
                     for c, n in enumerate(np.bincount(train.y, minlength=N_CLASSES)) if 0 < n < self.oversample]
            index = np.concatenate([index, *extra])
        weight = class_weights(np.asarray(train.y)[index]).to(DEVICE)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(index) / (self.batch * self.accum)))
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

        best, best_state = -1.0, None
        self.history = []
        start = time.time()
        for epoch in range(self.epochs):
            self.model.train()
            g = torch.Generator().manual_seed(self.seed + epoch)
            perm = torch.as_tensor(index)[torch.randperm(len(index), generator=g)]
            total = 0.0
            for step, i in enumerate(range(0, len(perm), self.batch)):
                idx = perm[i:i + self.batch]
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    logits = self.model(input_ids=enc["input_ids"][idx].to(DEVICE),
                                        attention_mask=enc["attention_mask"][idx].to(DEVICE)).logits
                loss = F.cross_entropy(logits.float(), y[idx].to(DEVICE), weight=weight) / self.accum
                scaler.scale(loss).backward()
                total += loss.item() * self.accum * len(idx)
                if (step + 1) % self.accum == 0 or i + self.batch >= len(perm):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
            val_logits = self.predict_logits(val.texts)
            score = val_macro_f1(val.y, softmax(val_logits))
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(perm), "val_macro_f1": score})
            if score > best:
                best = score
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self.train_seconds = time.time() - start
        self.model.load_state_dict(best_state)
        self.val_f1 = best
        self.temperature = fit_temperature(self.predict_logits(val.texts), val.y)
        return self

    @torch.no_grad()
    def predict_logits(self, texts, batch: int = 32) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(texts), batch):
            enc = self._encode(texts[i:i + batch])
            with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                logits = self.model(input_ids=enc["input_ids"].to(DEVICE),
                                    attention_mask=enc["attention_mask"].to(DEVICE)).logits
            out.append(logits.float().cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, texts, calibrated: bool = True) -> np.ndarray:
        return softmax(self.predict_logits(texts), self.temperature if calibrated else 1.0)
