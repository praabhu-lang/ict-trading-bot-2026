"""SPY/QQQ volume-profile sweep + VWAP + absorption, PAPER ONLY (pure logic): buy a 0DTE call (put) when price
sweeps a prior-day volume-profile level below (above) the open, closes back over it, VWAP is at least 1R away in
the trade's direction, and the sweep bars' order flow was against the move (absorption).

Backtested Dec 18 2026 on SPY/QQQ 5-min bars and real Alpaca option bars (5-min trade prices, no bid/ask history):
  underlying, 2R target:      Jan 2-Jun 3 n=38 +0.26R, Jun 4-Dec 17 n=53 +0.08R (t <= 1.1)
  underlying, VWAP target:    +1.0R / +0.21R
  0DTE ATM, VWAP exit, -50% option stop: +5.8% / -1.6% per trade, $10k -> $11,973 / $9,234 at ~10% of equity a trade
It was the best of a few confluence slices (sweep x VWAP x volume profile x order flow); the same rule on the
day's top-10 stocks lost. Not an edge yet: this paper run is the test.

Signal (regular-session 5-minute bars):
  levels   prior session's volume profile (each bar's volume spread evenly over its range, bins of 0.05% of price):
           POC, and the 70% value area's VAH / VAL. A level under today's first open can be swept from above (long),
           one over it from below (short). Each level trades at most once a day.
  sweep    a bar trades through the level; within that bar or the next MAX_WAIT bars one closes back on the other
           side (else the level is dropped). The extreme of those bars is the wick.
  bar      the reclaim bar starts FIRST_BAR..LAST_BAR ET.
  stop     wick -/+ STOP_ATR x ATR (ATR = mean 5-min high-low over the last ATR_BARS bars); risk R = entry - stop must
           be MIN_R_ATR..MAX_R_ATR x ATR.
  VWAP     session VWAP (typical price) at least 1R away in the trade's direction.
  flow     absorption: estimated delta (volume x close location in the bar's range) summed over the sweep bars is
           against the trade (sellers hit the low, price came back).
Exit: the underlying touches VWAP (target) or the stop, the option bid falls OPTION_STOP under the fill, or 15:55.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

STRATEGY_TAG = "vp_sweep"
TICKERS = ("SPY", "QQQ")
FIRST_BAR = time(9, 45)
LAST_BAR = time(15, 25)
MAX_WAIT = 2                    # bars after the break bar to close back over the level
ATR_BARS, ATR_MIN_BARS = 84, 20
STOP_ATR = 0.1
MIN_R_ATR, MAX_R_ATR = 0.25, 3.0
VALUE_AREA = 0.70
OPTION_STOP = 0.50
TIME_EXIT = time(15, 55)
ENTRY_GRACE_MIN = 5             # skip a signal the engine saw this long after its bar closed
LEVELS = ("pVAH", "pVAL", "pPOC")


def profile(prev: pd.DataFrame, step: float) -> tuple[float, float, float]:
    """(POC, VAH, VAL) of a session's 5-minute bars, volume spread evenly over each bar's range."""
    lo, hi = float(prev["low"].min()), float(prev["high"].max())
    edges = np.arange(np.floor(lo / step) * step, hi + step, step)
    vol = np.zeros(len(edges))
    for l, h, v in zip(prev["low"].values, prev["high"].values, prev["volume"].values):
        a, b = int((l - edges[0]) // step), int((h - edges[0]) // step)
        vol[a:b + 1] += v / (b - a + 1)
    p = int(vol.argmax())
    tot, acc, a, b = vol.sum(), vol[p], p, p
    while acc < VALUE_AREA * tot:
        up = vol[b + 1] if b + 1 < len(vol) else -1
        dn = vol[a - 1] if a > 0 else -1
        if up >= dn:
            b += 1
            acc += up
        else:
            a -= 1
            acc += dn
    return float(edges[p] + step / 2), float(edges[b] + step), float(edges[a])


def session_vwap(day: pd.DataFrame) -> np.ndarray:
    tp = (day["high"].values + day["low"].values + day["close"].values) / 3
    v = day["volume"].values.astype(float)
    return np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1e-9)


def signals(bars: pd.DataFrame, d: date) -> list[dict]:
    """Every qualified signal of session `d` so far (closed bars only), oldest first. `bars` = regular-session
    5-minute bars of `d` and at least the prior session (lowercase OHLCV, ET index)."""
    if bars.empty:
        return []
    dates = bars.index.date
    day = bars[dates == d]
    earlier = sorted(set(x for x in dates if x < d))
    if len(day) < 2 or not earlier:
        return []
    prev = bars[dates == earlier[-1]]
    atr_all = (bars["high"] - bars["low"]).rolling(ATR_BARS, min_periods=ATR_MIN_BARS).mean()
    atr = atr_all[dates == d].values
    step = round(max(0.01, float(day["close"].iloc[0]) * 0.0005), 2)
    poc, vah, val = profile(prev, step)
    H, L, C, V = (day[k].values.astype(float) for k in ("high", "low", "close", "volume"))
    O0 = float(day["open"].iloc[0])
    vwap = session_vwap(day)
    clv = np.where(H > L, ((C - L) - (H - C)) / np.maximum(H - L, 1e-9), 0.0)
    delta = V * clv
    active = {k: (p, 1 if p < O0 else -1) for k, p in (("pVAH", vah), ("pVAL", val), ("pPOC", poc)) if p != O0}
    pending: dict[str, tuple[int, float]] = {}
    out = []
    for i in range(len(day)):
        t = day.index[i]
        for k, (p, s) in list(active.items()):
            broke = (L[i] < p) if s == 1 else (H[i] > p)
            if k not in pending and not broke:
                continue
            n, ext = pending.get(k, (0, L[i] if s == 1 else H[i]))
            ext = min(ext, L[i]) if s == 1 else max(ext, H[i])
            if (C[i] > p) if s == 1 else (C[i] < p):
                del active[k]
                pending.pop(k, None)
                sig = _qualify(t, i, s, k, p, ext, n, C, vwap, atr[i], delta)
                if sig:
                    out.append(sig)
            elif n + 1 > MAX_WAIT:
                del active[k]
                pending.pop(k, None)
            else:
                pending[k] = (n + 1, ext)
    return out


def _qualify(t, i, s, k, p, ext, nwait, C, vwap, atr, delta) -> dict | None:
    if not (FIRST_BAR <= t.time() <= LAST_BAR) or not np.isfinite(atr) or atr <= 0:
        return None
    entry = float(C[i])
    stop = ext - s * STOP_ATR * atr
    risk = s * (entry - stop)
    if not (MIN_R_ATR * atr <= risk <= MAX_R_ATR * atr):
        return None
    if s * (vwap[i] - entry) < risk:                        # VWAP must be >= 1R away in the trade's direction
        return None
    flow = s * float(delta[i - nwait:i + 1].sum())
    if flow >= 0:                                           # absorption: the sweep's flow was against the trade
        return None
    return {"bar": t.isoformat(), "side": "long" if s == 1 else "short", "level": k, "level_px": round(float(p), 2),
            "entry": round(entry, 2), "stop": round(float(stop), 2), "risk": round(float(risk), 3),
            "vwap": round(float(vwap[i]), 2), "wick": round(float(ext), 2), "atr": round(float(atr), 3),
            "wait_bars": int(nwait), "flow": round(flow)}


def bar_close(bar_iso: str) -> datetime:
    return datetime.fromisoformat(bar_iso) + timedelta(minutes=5)


def underlying_exit(pos: dict, day: pd.DataFrame) -> tuple[str, float] | None:
    """("STOP", price) / ("VWAP", price) from the closed bars after the signal bar (stop checked first in a bar,
    as in the backtest), or None."""
    if day.empty:
        return None
    s = 1 if pos["side"] == "long" else -1
    vwap = session_vwap(day)
    after = day.index > datetime.fromisoformat(pos["signal_bar"])
    for j in np.flatnonzero(after):
        lo, hi = float(day["low"].iloc[j]), float(day["high"].iloc[j])
        if (lo <= pos["stop"]) if s == 1 else (hi >= pos["stop"]):
            return "STOP", pos["stop"]
        if (hi >= vwap[j]) if s == 1 else (lo <= vwap[j]):
            return "VWAP", round(float(vwap[j]), 2)
    return None


def r_multiple(pos: dict, price: float) -> float:
    s = 1 if pos["side"] == "long" else -1
    return round(s * (price - pos["entry"]) / pos["risk"], 2)


def option_strike(strikes, spot: float, side: str) -> float | None:
    """ATM, rounded toward in the money: a call at the highest strike <= spot, a put at the lowest >= spot."""
    ks = sorted(set(strikes))
    if not ks:
        return None
    if side == "long":
        below = [k for k in ks if k <= spot]
        return below[-1] if below else ks[0]
    above = [k for k in ks if k >= spot]
    return above[0] if above else ks[-1]


def nearest_expiry(expiries, d: date) -> date | None:
    later = sorted(e for e in set(expiries) if e >= d)
    return later[0] if later else None
