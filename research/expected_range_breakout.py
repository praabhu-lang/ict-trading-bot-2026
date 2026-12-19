"""Daily expected range (ATR) playbook: go with the breakout while the day has range left, fade fake breakouts.

User, Dec 19 2026: "define the daily expected ATR and go with the direction and trade; find where the fake breakout /
breakout failure is and trade it".  Underlying-only first (R multiples, before option costs), 5-min regular-session
bars, signals on a CLOSED bar, entry at the next bar's open, entries 10:00-15:00, flat at the 15:55 bar close.

Expected range ER (known before the open):
  adr    mean(high - low) of the prior 14 sessions
  garch  1.596 x daily sigma (GARCH(1,1) forecast in vol_forecast) x prior close   (E[high-low] of a random walk)
Day levels: OR = 09:30-10:00 high/low; PDH/PDL = prior session high/low.  used = today's high - low so far / ER.

Setups (each level L in {OR, PD}; one trade per setup per ticker per day):
  follow      first close beyond L while used <= U (U = 0.5 / 0.7): go with it.  stop = L -/+ 0.25 ER (back inside),
              target = the expected extreme: day low + ER (long) / day high - ER (short), at least 1R away.
  fake        the bar trades beyond L but CLOSES back inside, within 3 bars of the first poke: fade it.
              stop = the poke's extreme + 0.05 ER, target = 2R (and a VWAP-target variant).
  fake_exh    fake, but only once used >= 0.9 (the day has already spent its expected range).
  follow_late follow taken only when used >= 0.9 (control: breakouts after the range is spent).
Every setup also reported flipped (same entry, opposite side, mirrored stop/target distance) as a placebo.
Periods: Jan 2-Jun 3 2026 and Jun 4-Dec 18 2026 reported separately (GLD/USO bars start Jun 1).
"""
import sqlite3
import sys
from datetime import time

import numpy as np
import pandas as pd

DB = "data/marketdb/market_data.db"
ET = "America/New_York"
TICKERS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["SPY", "QQQ", "GLD", "USO"]


def day_bars(con, sym):
    u = pd.read_sql("SELECT ts, open, high, low, close, volume FROM bars_5m WHERE symbol=? AND ts>=?", con,
                    params=(sym, int(pd.Timestamp("2025-12-01", tz=ET).timestamp())))
    u.index = pd.DatetimeIndex(pd.to_datetime(u.pop("ts"), unit="s", utc=True)).tz_convert(ET)
    u = u[(u.index.time >= time(9, 30)) & (u.index.time < time(16, 0))]
    return {d: g for d, g in u.groupby(u.index.date) if len(g) >= 70}


def expected_ranges(con, sym, days):
    d = pd.read_sql("SELECT date, high, low, close FROM daily WHERE symbol=? ORDER BY date", con, params=(sym,))
    d["date"] = pd.to_datetime(d.date).dt.date
    d = d.set_index("date")
    adr = (d.high - d.low).rolling(14).mean().shift(1)
    g = pd.read_sql("SELECT date, vol FROM vol_forecast WHERE symbol=? AND model='garch11'", con, params=(sym,))
    g["date"] = pd.to_datetime(g.date).dt.date
    g = g.set_index("date").vol
    prev_close = d.close.shift(1)
    out = {}
    for day in days:
        if day in adr.index and not np.isnan(adr[day]):
            ga = 1.596 * g[day] / 100 / np.sqrt(252) * prev_close[day] if day in g.index else np.nan
            out[day] = dict(adr=adr[day], garch=ga, pdh=d.high.shift(1)[day], pdl=d.low.shift(1)[day])
    return out


def simulate(bars, i_in, side, stop, target, vwap_target=False):
    """Walk from the entry bar (index i_in, filled at its open).  Returns R (stop first if both touch in a bar)."""
    entry = bars.open.iloc[i_in]
    risk = (entry - stop) if side > 0 else (stop - entry)
    if risk <= 0:
        return None
    for j in range(i_in, len(bars)):
        h, l = bars.high.iloc[j], bars.low.iloc[j]
        if (side > 0 and l <= stop) or (side < 0 and h >= stop):
            px = min(stop, bars.open.iloc[j]) if side > 0 else max(stop, bars.open.iloc[j])
            return (px - entry) * side / risk
        tgt = bars.vwap.iloc[j - 1] if vwap_target and j > i_in else target
        if tgt is not None and ((side > 0 and h >= tgt > entry) or (side < 0 and l <= tgt < entry)):
            px = max(tgt, bars.open.iloc[j]) if side > 0 else min(tgt, bars.open.iloc[j])
            return (px - entry) * side / risk
        if bars.index[j].time() >= time(15, 55):
            return (bars.close.iloc[j] - entry) * side / risk
    return (bars.close.iloc[-1] - entry) * side / risk


def scan_day(sym, day, b, lv, er_kind):
    ER = lv[er_kind]
    if not ER or np.isnan(ER) or ER <= 0:
        return []
    b = b.copy()
    pv = (b.high + b.low + b.close) / 3 * b.volume
    b["vwap"] = pv.cumsum() / b.volume.cumsum().replace(0, np.nan)
    b["hi"], b["lo"] = b.high.cummax(), b.low.cummin()
    b["used"] = (b.hi - b.lo) / ER
    orb = b[b.index.time < time(10, 0)]
    levels = {"OR": (orb.high.max(), orb.low.min()), "PD": (lv["pdh"], lv["pdl"])}
    out = []
    for lname, (H, L) in levels.items():
        done = set()
        poke = {1: None, -1: None}                      # bar index of the first poke beyond the level
        for i in range(len(b) - 1):
            t = b.index[i].time()
            if t < time(10, 0):
                continue
            if t >= time(15, 0):
                break
            r = b.iloc[i]
            for side, lvl in ((1, H), (-1, L)):
                beyond_close = r.close > lvl if side > 0 else r.close < lvl
                poked = r.high > lvl if side > 0 else r.low < lvl
                prev_inside = (b.close.iloc[i - 1] <= lvl) if side > 0 else (b.close.iloc[i - 1] >= lvl)
                # follow: first close beyond the level
                if beyond_close and prev_inside:
                    stop = lvl - side * 0.25 * ER
                    tgt = (r.lo + ER) if side > 0 else (r.hi - ER)
                    entry = b.open.iloc[i + 1]
                    risk = abs(entry - stop)
                    if (tgt - entry) * side < risk:
                        tgt = entry + side * risk
                    for name, ok in (("follow_u50", r.used <= 0.5), ("follow_u70", r.used <= 0.7),
                                     ("follow_late", r.used >= 0.9)):
                        if ok and (name, side) not in done:
                            done.add((name, side))
                            out.append(dict(setup=name, level=lname, side=side, i=i + 1, stop=stop, tgt=tgt,
                                            used=r.used))
                if poked and poke[side] is None:
                    poke[side] = i
                # fake: poked beyond, closed back inside within 3 bars of the first poke
                if poke[side] is not None and 0 <= i - poke[side] <= 3 and not beyond_close:
                    ext = b.high.iloc[poke[side]:i + 1].max() if side > 0 else b.low.iloc[poke[side]:i + 1].min()
                    stop = ext + side * 0.05 * ER
                    entry = b.open.iloc[i + 1]
                    risk = abs(stop - entry)
                    fs = -side                                    # fade direction
                    for name, ok in (("fake", True), ("fake_exh", r.used >= 0.9)):
                        for tname in ("2R", "vwap"):
                            key = (name + "_" + tname, side)
                            if ok and key not in done and (stop - entry) * side > 0:
                                done.add(key)
                                out.append(dict(setup=f"{name}_{tname}", level=lname, side=fs, i=i + 1, stop=stop,
                                                tgt=entry + fs * 2 * risk if tname == "2R" else None,
                                                vwap=tname == "vwap", used=r.used))
    rows = []
    for s in out:
        for flip in (False, True):
            side, stop, tgt = s["side"], s["stop"], s["tgt"]
            entry = b.open.iloc[s["i"]]
            if flip:
                side = -side
                stop = entry - (stop - entry)
                tgt = None if tgt is None else entry - (tgt - entry)
            R = simulate(b, s["i"], side, stop, tgt, vwap_target=s.get("vwap", False) and not flip)
            if R is None:
                continue
            if flip and s.get("vwap"):
                R = simulate(b, s["i"], side, stop, entry + side * 2 * abs(entry - stop))
            rows.append(dict(sym=sym, day=day, er=er_kind, setup=s["setup"], level=s["level"], side=side,
                             flip=flip, used=s["used"], R=R, entry_t=b.index[s["i"]].strftime("%H:%M")))
    return rows


def main():
    con = sqlite3.connect(DB)
    rows = []
    for sym in TICKERS:
        bars = day_bars(con, sym)
        lv = expected_ranges(con, sym, bars.keys())
        for day, bd in bars.items():
            if day < pd.Timestamp("2026-01-02").date() or day not in lv:
                continue
            for er in ("adr", "garch"):
                rows += scan_day(sym, day, bd, lv[day], er)
        print(sym, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["period"] = np.where(pd.to_datetime(df.day) < "2026-06-04", "Jan2-Jun3", "Jun4-Dec18")
    df["grp"] = np.where(df.sym.isin(["SPY", "QQQ"]), "SPY+QQQ", df.sym)
    df.to_csv("results/expected_range_breakout_trades.csv", index=False)
    s = df.groupby(["er", "grp", "setup", "level", "flip", "period"]).R.agg(
        n="size", avgR="mean", win=lambda r: (r > 0).mean(), totR="sum",
        t=lambda r: r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 else np.nan).reset_index()
    s.to_csv("results/expected_range_breakout_summary.csv", index=False)
    # ER calibration: how often the day's full range exceeds ER
    print(df.groupby(["er", "grp", "setup", "flip", "period"]).R.agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
