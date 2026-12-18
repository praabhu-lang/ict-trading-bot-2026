"""Top-20 confluence options book - PAPER ONLY (simulated fills at live quotes, never broker orders).

User's request Dec 18 2026: market + GEX + order flow + pre-market levels + LLM news on the 20 most traded names,
then a long call/put or a debit/credit spread. Same rules as research/top20_confluence_backtest.py:

  10:00-10:20 ET, once a day per ticker, from the closed 09:30-09:55 bars:
    market  SPY prior close vs 20d SMA + SPY now vs today's open (sign of the sum)
    trend   prior close vs 20d SMA
    premkt  price above the pre-market high (+1) / below the pre-market low (-1)
    gex     price above / below the gamma flip (the GEX scan's latest 0DTE-or-nearest levels)
    flow    09:30-10:00 signed volume sum(vol*(close-open)/(high-low)), counted when |net| >= 20% of volume
            (a 5-min bar proxy: real tick order flow needs Alpaca's paid SIP stream)
  Two books:
    base   the backtest's rule: |sum of the 5 votes| >= 3 (opens at the first cycle from 10:00)
    news   the 5 votes + the LLM news verdict (sentiment >= +0.3 -> +1, <= -0.3 -> -1), |sum of 6| >= 3,
           and no trade when the LLM says risk "block". Checked 2 tickers per engine cycle (news API: 5 calls
           a minute), only where |5 votes| >= 2, until 10:40.
  Structure  negative gamma and |score| >= 4 -> long ATM call/put; positive gamma -> credit spread against the move
             (short the first OTM strike, long 2 listed strikes further); else debit spread (ATM / 2 strikes out).
  Expiry     the first expiry >= 2 calendar days out.
  Exit       5-min close beyond the opening 30-min range against the trade, else 15:45. Long legs exit at the bid,
             short legs at the ask (entry: long at the ask, short at the bid). 1 contract / 1 spread per trade.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from ..core.clock import ET

TICKERS = ("SPY", "QQQ", "AAPL", "AMD", "AMZN", "AVGO", "COST", "GOOGL", "JPM", "LLY", "MA", "META", "MSFT", "NFLX",
           "NVDA", "ORCL", "TSLA", "V", "WMT", "XOM")
ENTRY_FROM, ENTRY_TO = time(10, 0), time(10, 20)
EXIT_AT = time(15, 45)
NEWS_DEADLINE = time(10, 40)      # news verdicts not in by then: that ticker is skipped in the news book
NEWS_PER_CYCLE = 2
NEWS_CUT = 0.3
FEE = 0.65


def in_entry_window(now: datetime) -> bool:
    return ENTRY_FROM <= now.astimezone(ET).time() < ENTRY_TO


def opening_bars(bars: pd.DataFrame, d: date) -> pd.DataFrame:
    """The six closed 5-min bars 09:30-09:55 of day d (index = bar start, ET)."""
    b = bars[bars.index.date == d]
    t = b.index.hour * 60 + b.index.minute
    return b[(t >= 570) & (t < 600)]


def flow_vote(op: pd.DataFrame) -> int:
    rng = (op["high"] - op["low"]).replace(0, np.nan)
    delta = float(np.nansum(op["volume"] * (op["close"] - op["open"]) / rng))
    return 0 if abs(delta) < 0.2 * float(op["volume"].sum()) else int(np.sign(delta))


def votes(px: float, spy: dict, prev_close: float, prev_sma20: float, pm_hi: float | None, pm_lo: float | None,
          flip: float | None, op: pd.DataFrame) -> dict:
    """spy = {prev_close, prev_sma20, px, open}. Each vote is -1 / 0 / +1."""
    mk = int(np.sign(np.sign(spy["prev_close"] - spy["prev_sma20"]) + np.sign(spy["px"] - spy["open"])))
    return {"mkt": mk,
            "trend": int(np.sign(prev_close - prev_sma20)),
            "premkt": 0 if pm_hi is None or pm_lo is None else (1 if px > pm_hi else -1 if px < pm_lo else 0),
            "gex": 0 if flip is None else (1 if px > flip else -1),
            "flow": flow_vote(op)}


def news_vote(llm: dict | None) -> int:
    if not llm:
        return 0
    s = float(llm.get("sentiment") or 0)
    return 1 if s >= NEWS_CUT else -1 if s <= -NEWS_CUT else 0


@dataclass
class Plan:
    kind: str                         # long | debit | credit
    legs: list[tuple[str, int, float]]  # (symbol, +1 long / -1 short, strike)
    expiry: date


def pick(chain, px: float, score: int, net_gex: float | None, d: date) -> Plan | None:
    """The structure and legs for a trade (see module doc), from the chain's listed strikes."""
    bull = score > 0
    exps = sorted({o.expiry for o in chain.options if o.expiry >= d + timedelta(days=2)})
    if not exps:
        return None
    exp = exps[0]

    def strikes(pc):
        m = {o.strike: o.symbol for o in chain.options if o.expiry == exp and o.put_call == pc}
        return sorted(m), m
    if net_gex is not None and net_gex > 0:
        pc = "P" if bull else "C"                                  # sell against the move
        ks, m = strikes(pc)
        otm = [k for k in ks if (k < px if pc == "P" else k > px)]
        if len(otm) < 3:
            return None
        short = otm[-1] if pc == "P" else otm[0]
        j = ks.index(short) + (-2 if pc == "P" else 2)
        if not 0 <= j < len(ks):
            return None
        return Plan("credit", [(m[short], -1, short), (m[ks[j]], +1, ks[j])], exp)
    pc = "C" if bull else "P"
    ks, m = strikes(pc)
    if len(ks) < 5:
        return None
    atm = min(ks, key=lambda k: abs(k - px))
    if net_gex is not None and net_gex < 0 and abs(score) >= 4:
        return Plan("long", [(m[atm], +1, atm)], exp)
    j = ks.index(atm) + (2 if pc == "C" else -2)
    if not 0 <= j < len(ks):
        return None
    return Plan("debit", [(m[atm], +1, atm), (m[ks[j]], -1, ks[j])], exp)


def fill_in(q: int, bid: float, ask: float) -> float:
    return ask if q > 0 else bid


def fill_out(q: int, bid: float, ask: float) -> float:
    return bid if q > 0 else ask


def pnl(legs: list[dict]) -> float:
    """$ for 1 contract / 1 spread: legs = [{q, entry, exit}], fees both sides."""
    return round(sum(x["q"] * (x["exit"] - x["entry"]) * 100 - 2 * FEE for x in legs), 2)


def stop_hit(bull: bool, close: float, or_hi: float, or_lo: float) -> bool:
    return close < or_lo if bull else close > or_hi
