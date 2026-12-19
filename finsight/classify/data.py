"""Page-classification dataset: parsed page text joined with page labels.

Split
-----
The test set is every FY2026 report (Mahindra, Maruti, and the two Tata demerger
reports): reports published after all training reports, including two companies'
layouts the training set has never seen. FY2024 and FY2025 reports form the
training pool; a stratified 20% of its pages is held out for model selection and
temperature calibration.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from finsight.config import DATA, PAGES_DIR

LABELS = ["balance_sheet", "profit_loss", "cash_flow", "notes", "other"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}
TEST_YEAR = 2026
VAL_FRACTION = 0.2
SEED = 13

NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


@dataclass
class PageSet:
    doc_ids: list[str]
    page_nos: list[int]
    texts: list[str]
    y: np.ndarray

    def __len__(self) -> int:
        return len(self.texts)

    def subset(self, idx) -> "PageSet":
        idx = list(idx)
        return PageSet([self.doc_ids[i] for i in idx], [self.page_nos[i] for i in idx],
                       [self.texts[i] for i in idx], self.y[idx])


def normalise(text: str) -> str:
    """Lower-case and replace every figure by a single token.

    Individual amounts carry no information about the page type, but how many
    figures a page holds does.
    """
    return NUMBER.sub(" 0 ", text.lower())


def strip_head(text: str, lines: int = 6) -> str:
    """Remove the first lines of a page (where statement titles sit)."""
    return "\n".join(text.split("\n")[lines:])


def load_pages() -> PageSet:
    labels = {}
    with (DATA / "labels" / "page_labels.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[(row["doc_id"], int(row["page_no"]))] = row["label"]

    doc_ids, page_nos, texts, y = [], [], [], []
    for path in sorted(PAGES_DIR.glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            p = json.loads(line)
            doc_ids.append(p["doc_id"])
            page_nos.append(p["page_no"])
            texts.append(p["text"])
            y.append(LABEL_TO_ID[labels[(p["doc_id"], p["page_no"])]])
    return PageSet(doc_ids, page_nos, texts, np.array(y))


def fiscal_year(doc_id: str) -> int:
    return int(re.search(r"FY(\d{4})", doc_id).group(1))


def split(pages: PageSet) -> tuple[PageSet, PageSet, PageSet]:
    """Return train, validation and test sets."""
    test_idx = [i for i, d in enumerate(pages.doc_ids) if fiscal_year(d) == TEST_YEAR]
    pool_idx = [i for i, d in enumerate(pages.doc_ids) if fiscal_year(d) != TEST_YEAR]
    train_idx, val_idx = train_test_split(
        pool_idx, test_size=VAL_FRACTION, random_state=SEED, stratify=pages.y[pool_idx])
    return pages.subset(train_idx), pages.subset(val_idx), pages.subset(test_idx)
