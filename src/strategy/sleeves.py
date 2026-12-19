"""Strategy sleeves: each strategy that places orders on the Alpaca paper account trades its own $10k.

Dec 19 2026, user's request: "for each strategy use 10k from 100k account, so that we know what works and what
fails". A sleeve's equity = settings.sleeve_capital + the realized P&L of that strategy's own ledger trades opened
on or after settings.sleeve_start; each strategy sizes from its own sleeve only, so one strategy's losses never
shrink another's size. The account-level reserve (settings.reserve_capital) still caps what all of them hold.

A ledger trade belongs to a sleeve by its notes prefix (first match wins):
    first_candle  -> FC          gex_idea (SPY/QQQ/index)  -> GEX_INDEX     gex_idea (single stock) -> GEX_STOCK
    cspread / cs_assign -> CS    vp_sweep -> VPS                            top20 -> TOP20
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

FC, GEX_INDEX, GEX_STOCK, CS, VPS, TOP20 = "fc", "gex_index", "gex_stock", "cs", "vps", "top20"
ORDER = (FC, GEX_INDEX, GEX_STOCK, CS, VPS, TOP20)
LABELS = {FC: "First candle", GEX_INDEX: "GEX SPY/QQQ", GEX_STOCK: "GEX stocks", CS: "SPY credit spread",
          VPS: "VP sweep", TOP20: "Top-20"}
VPS_TAG, TOP20_TAG = "vp_sweep", "top20"


def sleeve_of(t: dict) -> Optional[str]:
    from .credit_spread import ASSIGN_TAG, TAG as CS_TAG
    from .first_candle import STRATEGY_TAG as FC_TAG
    from .gex_plan import BROKER_TAG as GEX_TAG, NOT_STOCKS

    notes = t.get("notes") or ""
    if notes.startswith(FC_TAG):
        return FC
    if notes.startswith(GEX_TAG):
        return GEX_INDEX if t.get("underlying") in NOT_STOCKS else GEX_STOCK
    if notes.startswith((CS_TAG + "|", ASSIGN_TAG)):
        return CS
    if notes.startswith(VPS_TAG + "|"):
        return VPS
    if notes.startswith(TOP20_TAG + "|"):
        return TOP20
    return None


def counted(t: dict, start: str) -> bool:
    """Trades opened on or after the sleeve start date count toward it."""
    return (t.get("trade_date") or "") >= start


def realized(trades: Iterable[dict], key: str, start: str) -> float:
    return round(sum(float(t.get("realized_pnl") or 0) for t in trades
                     if t.get("status") == "CLOSED" and sleeve_of(t) == key and counted(t, start)), 2)


def equity(trades: Iterable[dict], key: str, capital: float, start: str) -> float:
    """capital + the sleeve's own realized P&L since start (never below 0)."""
    return max(0.0, round(capital + realized(trades, key, start), 2))


def contracts(budget: float, cost_each: float, cap: Optional[int] = None) -> int:
    """Whole contracts / spreads whose cost (the max loss for bought premium) fits the budget."""
    if cost_each <= 0 or budget <= 0:
        return 0
    n = int(budget // cost_each)
    return min(n, int(cap)) if cap is not None else n


@dataclass
class Row:
    key: str
    label: str
    start_capital: float
    pnl: float
    equity: float
    return_pct: float
    trades: int
    wins: int
    open: int
    max_drawdown_pct: float
    today_pnl: float


def summary(trades: list[dict], capital: float, start: str, today: date) -> list[Row]:
    """One row per sleeve: P&L, equity and return on its capital, win count, worst peak-to-trough drop."""
    out = []
    for key in ORDER:
        mine = sorted((t for t in trades if sleeve_of(t) == key and counted(t, start)),
                      key=lambda t: (t.get("closed_at") or t.get("opened_at") or ""))
        closed = [t for t in mine if t.get("status") == "CLOSED"]
        pnl = round(sum(float(t.get("realized_pnl") or 0) for t in closed), 2)
        eq, peak, dd = capital, capital, 0.0
        for t in closed:
            eq += float(t.get("realized_pnl") or 0)
            peak = max(peak, eq)
            dd = min(dd, (eq - peak) / peak if peak > 0 else 0.0)
        out.append(Row(
            key=key, label=LABELS[key], start_capital=capital, pnl=pnl, equity=round(capital + pnl, 2),
            return_pct=round(100 * pnl / capital, 2) if capital else 0.0, trades=len(closed),
            wins=sum(float(t.get("realized_pnl") or 0) > 0 for t in closed),
            open=sum(t.get("status") == "OPEN" for t in mine), max_drawdown_pct=round(100 * dd, 2),
            today_pnl=round(sum(float(t.get("realized_pnl") or 0) for t in closed
                                if (t.get("closed_at") or "")[:10] == today.isoformat()), 2)))
    return out
