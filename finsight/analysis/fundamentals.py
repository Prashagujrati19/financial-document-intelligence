"""Annual fundamentals from audited year-end XBRL filings.

One row per (company, scope, fiscal year), in INR crore. The FY2026 filings also
carry the FY2025 balance sheet, which gives opening balances for averages.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from finsight.config import DATA, ROOT
from finsight.extraction.nse import read_xbrl

CRORE = 1e7

# field -> (XBRL element, kind); kind "flow" = 12-month figure, "stock" = year-end balance
FIELDS: dict[str, tuple[str, str]] = {
    "revenue": ("RevenueFromOperations", "flow"),
    "other_income": ("OtherIncome", "flow"),
    "total_income": ("Income", "flow"),
    "cost_of_materials": ("CostOfMaterialsConsumed", "flow"),
    "purchases_of_stock": ("PurchasesOfStockInTrade", "flow"),
    "change_in_inventories": ("ChangesInInventoriesOfFinishedGoodsWorkInProgressAndStockInTrade", "flow"),
    "employee_expense": ("EmployeeBenefitExpense", "flow"),
    "finance_costs": ("FinanceCosts", "flow"),
    "depreciation": ("DepreciationDepletionAndAmortisationExpense", "flow"),
    "total_expenses": ("Expenses", "flow"),
    "profit_before_tax": ("ProfitBeforeTax", "flow"),
    "tax_expense": ("TaxExpense", "flow"),
    "net_profit": ("ProfitLossForPeriod", "flow"),
    "operating_cash_flow": ("CashFlowsFromUsedInOperatingActivities", "flow"),
    "investing_cash_flow": ("CashFlowsFromUsedInInvestingActivities", "flow"),
    "financing_cash_flow": ("CashFlowsFromUsedInFinancingActivities", "flow"),
    "capex": ("PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities", "flow"),
    "total_assets": ("Assets", "stock"),
    "current_assets": ("CurrentAssets", "stock"),
    "inventories": ("Inventories", "stock"),
    "trade_receivables": ("TradeReceivablesCurrent", "stock"),
    "cash": ("CashAndCashEquivalents", "stock"),
    "total_equity": ("Equity", "stock"),
    "share_capital": ("EquityShareCapital", "stock"),
    "other_equity": ("OtherEquity", "stock"),
    "borrowings_non_current": ("BorrowingsNoncurrent", "stock"),
    "borrowings_current": ("BorrowingsCurrent", "stock"),
    "current_liabilities": ("CurrentLiabilities", "stock"),
    "non_current_liabilities": ("NoncurrentLiabilities", "stock"),
    "total_liabilities": ("Liabilities", "stock"),
}


@dataclass(frozen=True)
class Key:
    symbol: str
    scope: str        # standalone / consolidated
    fiscal_year: int  # 2026 = year ended 31 March 2026


def _filings(manifest: Path) -> dict[Key, Path]:
    """Latest year-end filing per company, scope and fiscal year."""
    best: dict[Key, tuple[int, Path]] = {}
    for r in csv.DictReader(manifest.open(encoding="utf-8")):
        if r["status"] != "ok" or not r["period_end"].endswith("-03-31"):
            continue
        key = Key(r["symbol"], r["statement"], int(r["period_end"][:4]))
        seq = int(r["seq_id"])
        if key not in best or seq > best[key][0]:
            best[key] = (seq, ROOT / r["xbrl_file"])
    return {k: v[1] for k, v in best.items()}


def load_fundamentals(manifest: Path | None = None) -> dict[Key, dict[str, float | None]]:
    manifest = manifest or DATA / "raw" / "nse" / "manifest.csv"
    elements = {e for e, _ in FIELDS.values()}
    table: dict[Key, dict[str, float | None]] = {}
    for key, path in _filings(manifest).items():
        facts = read_xbrl(path, elements)
        end = f"{key.fiscal_year}-03-31"
        prior_end = f"{key.fiscal_year - 1}-03-31"
        row: dict[str, float | None] = {}
        for name, (element, kind) in FIELDS.items():
            ctx = (end, 12) if kind == "flow" else (end, None)
            v = facts.get(element, {}).get(ctx)
            row[name] = None if v is None else v / CRORE
            if kind == "stock":  # opening balance, if the filing carries it
                pv = facts.get(element, {}).get((prior_end, None))
                row[f"{name}_opening"] = None if pv is None else pv / CRORE
        table[key] = row
    return table
