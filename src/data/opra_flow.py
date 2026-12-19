"""OPRA multi-leg packages from Alpaca option trades -> src/strategy/flow_filter.py -> ledger table flow_packages.

Read-only market data (GET /v1beta1/options/trades with the bot's own Alpaca keys); never orders.

OPRA does not link the legs of a complex trade, so legs are grouped by their identical nanosecond timestamp,
exchange and multi-leg condition code.  Only the contracts we ask for are seen: +-``strikes`` $1 strikes around
spot on the next ``expiries`` sessions; a package whose other legs are outside that window shows up partly (often as
a ``SINGLE_LEG``).  The free data plan serves trades only once they are 15+ minutes old, and Alpaca has no historical
option quotes, so leg sides come out ``UNKNOWN`` unless a :class:`QuoteBook` with real NBBO quotes is supplied.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, Iterable, Mapping, Optional, Protocol

from ..core.clock import ET, is_trading_day
from ..strategy import flow_filter as ff
from .models import occ_symbol, parse_occ

TRADES_URL = "https://data.alpaca.markets/v1beta1/options/trades"
SYMBOLS_PER_CALL = 50
MAX_PAGES = 50
FREE_PLAN_DELAY = timedelta(minutes=16)


@dataclass(frozen=True)
class OptionTrade:
    symbol: str
    ts_raw: str            # RFC 3339 with nanoseconds: the grouping key
    timestamp: datetime    # ET, microseconds
    exchange: str
    condition: str
    price: float
    size: int


class TradesSource(Protocol):
    def option_trades(self, symbols: list[str], start: datetime, end: datetime) -> list[OptionTrade]: ...


def parse_ts(raw: str) -> datetime:
    """'2026-12-18T15:00:20.651170564Z' -> ET datetime (nanoseconds cut to microseconds)."""
    s = raw.rstrip("Z")
    if "." in s:
        head, frac = s.split(".", 1)
        s = f"{head}.{(frac + '000000')[:6]}"
    return datetime.fromisoformat(s + "+00:00").astimezone(ET)


class AlpacaOptionTrades:
    """Historical option trades (OPRA conditions included) with the bot's Alpaca keys; GETs only."""

    def __init__(self, http, headers: Mapping[str, str]):
        self.http, self.headers = http, dict(headers)

    @classmethod
    def from_chains(cls, chains) -> "AlpacaOptionTrades":
        """Reuse the session and keys of data/alpaca_options.AlpacaOptionChains."""
        return cls(chains.http, chains.headers)

    def option_trades(self, symbols: list[str], start: datetime, end: datetime) -> list[OptionTrade]:
        out: list[OptionTrade] = []
        for i in range(0, len(symbols), SYMBOLS_PER_CALL):
            params = {"symbols": ",".join(symbols[i:i + SYMBOLS_PER_CALL]), "start": start.isoformat(),
                      "end": end.isoformat(), "limit": 10000, "sort": "asc"}
            for _ in range(MAX_PAGES):
                resp = self.http.get(TRADES_URL, headers=self.headers, params=params, timeout=20)
                if resp.status_code != 200:
                    raise RuntimeError(f"Alpaca option trades -> {resp.status_code}: {resp.text[:200]}")
                body = resp.json() or {}
                for sym, rows in (body.get("trades") or {}).items():
                    for t in rows:
                        out.append(OptionTrade(sym, t["t"], parse_ts(t["t"]), str(t.get("x", "")),
                                               str(t.get("c", "")), float(t["p"]), int(t["s"])))
                token = body.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
        return out


def contracts(underlying: str, spot: float, day: date, strikes: int = 20, expiries: int = 2) -> list[str]:
    """OCC symbols: $1 strikes within +-``strikes`` of spot, calls and puts, on the next ``expiries`` sessions
    (SPY / QQQ list an expiry every weekday; a symbol that does not exist simply has no trades)."""
    days, d = [], day
    while len(days) < expiries:
        if is_trading_day(d):
            days.append(d)
        d += timedelta(days=1)
    atm = round(spot)
    return [occ_symbol(underlying, e, cp, k) for e in days for cp in "CP"
            for k in range(atm - strikes, atm + strikes + 1)]


def group_packages(trades: Iterable[OptionTrade], underlying: str, codes: Iterable[str]) -> list[ff.Package]:
    """Legs with one of ``codes`` grouped by (exact timestamp, exchange, condition)."""
    allowed = set(codes)
    groups: dict[tuple, list[OptionTrade]] = defaultdict(list)
    for t in trades:
        if t.condition in allowed:
            groups[(t.ts_raw, t.exchange, t.condition)].append(t)
    out = []
    for (raw, exch, cond), rows in sorted(groups.items()):
        legs = []
        for t in rows:
            p = parse_occ(t.symbol)
            if p is None:
                continue
            _, exp, pc, k = p
            legs.append(ff.Leg(expiry=exp, right=pc, strike=k, size=t.size, price=t.price, timestamp=t.timestamp,
                               symbol=t.symbol))
        if legs:
            out.append(ff.Package(timestamp=rows[0].timestamp, underlying=underlying, legs=tuple(legs),
                                  opra_codes=frozenset({cond}), exchange_id=exch,
                                  package_id=f"{underlying}:{raw}:{exch}:{cond}"))
    return out


def collect_window(conn: sqlite3.Connection, source: TradesSource, tickers: Iterable[str],
                   spot: Callable[[str], Optional[float]], day: date, start: datetime, end: datetime, *,
                   codes: Iterable[str] = ff.MULTI_LEG_CODES, strikes: int = 20, expiries: int = 2,
                   book: Optional[ff.QuoteBook] = None, min_legs: int = 2,
                   min_notional: float = 0.0) -> dict[str, int]:
    """Fetch [start, end) for each ticker, classify and store packages with at least ``min_legs`` legs (a lone leg is
    usually a package whose other legs fell outside the contract window) and ``min_notional`` premium.  A full SPY
    day is ~15k multi-leg packages; >= $25k keeps a few hundred.  Returns packages stored per ticker."""
    done: dict[str, int] = {}
    codes = set(codes)
    for tk in tickers:
        px = spot(tk)
        if not px:
            continue
        trades = source.option_trades(contracts(tk, px, day, strikes, expiries), start, end)
        trades = [t for t in trades if start <= t.timestamp < end]
        out = [ff.classify_package(p, book=book) for p in group_packages(trades, tk, codes)]
        keep = [c for c in out if c.leg_count >= min_legs and c.total_notional >= min_notional]
        ff.save_packages(conn, keep)
        done[tk] = len(keep)
    return done
