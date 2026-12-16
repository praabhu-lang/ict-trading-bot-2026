"""SPY 0DTE call credit spread at the 0DTE call wall, on negative-gamma down days (paper broker account only).

Backtest (Dec 16 2026, proxy GEX rebuilt from option bars, $2 wide, held to expiry, $0.02/leg slippage):
  Jan 2-Jun 3 2026:  40 days, 92% win, +$729 per spread, t 2.7, worst -$127
  Jun 4-Dec 15 2026: 52 days, 90% win, +$625 per spread, t 2.0, worst -$160
Put spreads (put wall or fixed distance) lost in both GEX regimes; positive-gamma call spreads were ~0 in Jan-Jun.

Rule, checked once per hour at 10:00-14:00 ET (first 15 min of the hour), first signal of the day only:
  SPY 0DTE net GEX < 0, SPY below today's open, call wall above spot, short call at the wall, long call `width` higher,
  estimated credit (mid - mid - 2 x 0.02) >= min credit. Held to expiry; at the flatten time it is bought back only
  if SPY is within `close_buffer` of the short strike (no assignment). Settled the next session from the expiry close.

The ledger books one row per spread: symbol = the short call, entry_price = the net credit, exit_price = the net debit
to close (0 when it expires worthless); Ledger.close_trade flips the sign for TAG so P&L = (credit - debit) x qty x 100.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

from ..core.clock import ET

TAG = "cspread"
CHECK_HOURS = (10, 11, 12, 13, 14)
CHECK_MINUTES = 15            # a slot is checked on the first scan in HH:00-HH:15
EST_SLIP = 0.02               # per leg, as in the backtest


@dataclass
class Spread:
    short: str                # OCC symbols
    long: str
    short_k: float
    long_k: float
    width: float
    expiry: date


def slot(now: datetime) -> int | None:
    """The hourly check slot `now` falls in, or None."""
    t = now.astimezone(ET)
    if t.hour in CHECK_HOURS and t.minute < CHECK_MINUTES:
        return t.hour
    return None


def signal(p, today_open: float | None, now: datetime) -> str:
    """'' when the profile (gex_plan.Profile of SPY) meets the rule, else why not."""
    if p.ticker != "SPY":
        return "not SPY"
    if p.expiry != now.astimezone(ET).date():
        return f"levels are for {p.expiry}, not 0DTE"
    if p.gex.net_gex is None or p.gex.net_gex >= 0:
        return "positive gamma"
    if today_open is None or p.spot >= today_open:
        return "SPY not below today's open"
    if p.gex.call_wall is None or p.gex.call_wall <= p.spot:
        return "call wall not above spot"
    return ""


def pick(chain, short_k: float, width: float, d: date) -> Spread | None:
    """The 0DTE calls at the wall and `width` above it from an OptionChain, or None if either strike is missing."""
    calls = {o.strike: o.symbol for o in chain.options if o.put_call == "C" and o.expiry == d}
    long_k = round(short_k + width, 2)
    if short_k not in calls or long_k not in calls:
        return None
    return Spread(calls[short_k], calls[long_k], short_k, long_k, width, d)


def est_credit(short_q: tuple[float, float], long_q: tuple[float, float]) -> float:
    (sb, sa), (lb, la) = short_q, long_q
    if not (sb > 0 and sa >= sb and la > 0 and la >= lb):
        return 0.0
    return round((sb + sa) / 2 - (lb + la) / 2 - 2 * EST_SLIP, 2)


def qty(sleeve: float, risk_pct: float, width: float, credit: float, max_qty: int) -> int:
    """Spreads whose full loss ((width - credit) x 100 each) stays within risk_pct of the sleeve."""
    loss = (width - credit) * 100
    return max(0, min(int(max_qty), int(sleeve * risk_pct // loss))) if loss > 0 else 0


def settle_value(settle: float, short_k: float, width: float) -> float:
    """Spread value at expiry: the short call's intrinsic, capped at the width."""
    return round(min(max(settle - short_k, 0.0), width), 2)


def parse(notes: str) -> dict:
    """Fields of a TAG ledger row's notes: cspread|long=...|short_k=...|long_k=...|width=...|exp=..."""
    out = {}
    for part in (notes or "").split("|")[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    for k in ("short_k", "long_k", "width"):
        if k in out:
            out[k] = float(out[k])
    if "exp" in out:
        out["exp"] = date.fromisoformat(out["exp"])
    return out


def notes(sp: Spread, extra: str = "") -> str:
    return (f"{TAG}|long={sp.long}|short_k={sp.short_k:g}|long_k={sp.long_k:g}|width={sp.width:g}"
            f"|exp={sp.expiry.isoformat()}{extra}")


def is_cs(t: dict) -> bool:
    return (t.get("notes") or "").startswith(TAG + "|")

