"""Gann intraday rules on SPY / QQQ (Jan 2 2026 on) and GLD / USO (Jun 2026 on), 5-min bars, underlying R.

User, Dec 19 2026: "check what is Gann angle strategy and see what works and what fails".

A. Square of 9 levels: r = sqrt(anchor); level_k = (r + k * step)^2, step 0.0625 / 0.125 / 0.25 (11.25 / 22.5 / 45 deg),
   anchor = prior close or today's 09:30 open.  First level above the anchor = R1, below = S1.
   sq9_break  first close above R1 -> long (stop = anchor, target = R2); below S1 -> short (stop anchor, target S2)
   sq9_fade   a bar touches R1 and closes back below it -> short (stop R1 + 0.25 x (R1 - anchor), target anchor);
              mirrored at S1
   Placebo "shift": the same rules with every level moved by half a step (not Gann levels).
B. Gann angles from the morning swing: low (high) of 09:30-10:30; 1x1 slope = ADR14 per session = ADR / 78 per 5-min
   bar; 2x1 = twice as steep, 1x2 = half.  From 10:30 to 15:00:
   angle_bounce  price above the rising 1x1, a bar's low touches it and closes above -> long, stop below the 1x2
                 line... simplified: stop = line - 0.15 ADR, target 2R.  Mirrored off the morning high (falling 1x1).
   angle_break   first close below the rising 1x1 from the morning low -> short (stop = line + 0.15 ADR, target 2R);
                 mirrored above the falling 1x1 from the morning high.
   Placebo "slope": same rules with a 1x1 of 0.5 x and 2 x ADR per session.
Entries at the next bar's open, flat at 15:55, stop first when a bar touches both.  Each also flipped.
Periods Jan2-Jun3 / Jun4-Dec18 reported separately.
"""
import sqlite3
import sys
from datetime import time

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
from expected_range_breakout import day_bars, expected_ranges, simulate  # noqa: E402

DB = "data/marketdb/market_data.db"
TICKERS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["SPY", "QQQ", "GLD", "USO"]


def sq9_levels(anchor, step, shift=0.0):
    r = np.sqrt(anchor)
    ks = np.arange(-6, 7) + shift
    lv = (r + ks * step) ** 2
    above, below = np.sort(lv[lv > anchor]), np.sort(lv[lv < anchor])[::-1]
    return above, below


def sq9_trades(b, anchor, step, shift):
    up, dn = sq9_levels(anchor, step, shift)
    if len(up) < 2 or len(dn) < 2:
        return []
    R1, R2, S1, S2 = up[0], up[1], dn[0], dn[1]
    out, done = [], set()
    for i in range(1, len(b) - 1):
        t = b.index[i].time()
        if t < time(9, 35):
            continue
        if t >= time(15, 0):
            break
        o, h, l, c = b.open.iloc[i], b.high.iloc[i], b.low.iloc[i], b.close.iloc[i]
        pc = b.close.iloc[i - 1]
        if "bu" not in done and c > R1 >= pc:
            done.add("bu"); out.append(("sq9_break", 1, i + 1, anchor if anchor < R1 else S1, R2))
        if "bd" not in done and c < S1 <= pc:
            done.add("bd"); out.append(("sq9_break", -1, i + 1, anchor if anchor > S1 else R1, S2))
        if "fu" not in done and h >= R1 > c:
            done.add("fu"); out.append(("sq9_fade", -1, i + 1, R1 + 0.25 * (R1 - anchor), anchor))
        if "fd" not in done and l <= S1 < c:
            done.add("fd"); out.append(("sq9_fade", 1, i + 1, S1 - 0.25 * (anchor - S1), anchor))
    return out


def angle_trades(b, adr, mult):
    slope = mult * adr / 78
    m = b[b.index.time < time(10, 30)]
    if m.empty:
        return []
    il, ih = int(np.argmin(m.low.values)), int(np.argmax(m.high.values))
    lo, hi = m.low.iloc[il], m.high.iloc[ih]
    out, done = [], set()
    for i in range(len(m), len(b) - 1):
        t = b.index[i].time()
        if t >= time(15, 0):
            break
        up_line = lo + slope * (i - il)              # rising 1x1 from the morning low
        dn_line = hi - slope * (i - ih)              # falling 1x1 from the morning high
        h, l, c, pc = b.high.iloc[i], b.low.iloc[i], b.close.iloc[i], b.close.iloc[i - 1]
        pul, pdl = lo + slope * (i - 1 - il), hi - slope * (i - 1 - ih)
        if "bu" not in done and pc > pul and l <= up_line < c:
            done.add("bu"); out.append(("angle_bounce", 1, i + 1, up_line - 0.15 * adr, None))
        if "bd" not in done and pc < pdl and h >= dn_line > c:
            done.add("bd"); out.append(("angle_bounce", -1, i + 1, dn_line + 0.15 * adr, None))
        if "ku" not in done and pc >= pul and c < up_line:
            done.add("ku"); out.append(("angle_break", -1, i + 1, up_line + 0.15 * adr, None))
        if "kd" not in done and pc <= pdl and c > dn_line:
            done.add("kd"); out.append(("angle_break", 1, i + 1, dn_line - 0.15 * adr, None))
    return out


def run_trades(b, specs, meta):
    rows = []
    for setup, side, i, stop, tgt in specs:
        if i >= len(b):
            continue
        entry = b.open.iloc[i]
        risk = (entry - stop) * side
        if risk <= 0:
            continue
        if tgt is None or (tgt - entry) * side <= 0:
            tgt = entry + side * 2 * risk
        for flip in (False, True):
            s, st, tg = (side, stop, tgt) if not flip else (-side, entry + side * risk, entry - (tgt - entry))
            R = simulate(b, i, s, st, tg)
            if R is not None:
                rows.append(dict(meta, setup=setup, side=s, flip=flip, R=R, rr=abs(tgt - entry) / risk,
                                 entry_t=b.index[i].strftime("%H:%M")))
    return rows


def main():
    con = sqlite3.connect(DB)
    rows = []
    for sym in TICKERS:
        bars = day_bars(con, sym)
        lv = expected_ranges(con, sym, bars.keys())
        d = pd.read_sql("SELECT date, close FROM daily WHERE symbol=? ORDER BY date", con, params=(sym,))
        prev_close = dict(zip(pd.to_datetime(d.date).dt.date, d.close.shift(1)))
        for day, b in bars.items():
            if day < pd.Timestamp("2026-01-02").date() or day not in lv:
                continue
            for anchor_name, anchor in (("prev_close", prev_close.get(day)), ("open", b.open.iloc[0])):
                if not anchor or np.isnan(anchor):
                    continue
                for step in (0.0625, 0.125, 0.25):
                    for variant, shift in (("gann", 0.0), ("shift", 0.5)):
                        rows += run_trades(b, sq9_trades(b, anchor, step, shift),
                                           dict(sym=sym, day=day, family="sq9", anchor=anchor_name, step=step,
                                                variant=variant))
            for mult, variant in ((1.0, "gann"), (0.5, "slope0.5"), (2.0, "slope2")):
                rows += run_trades(b, angle_trades(b, lv[day]["adr"], mult),
                                   dict(sym=sym, day=day, family="angle", anchor="morning", step=mult,
                                        variant=variant))
        print(sym, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df["period"] = np.where(pd.to_datetime(df.day) < "2026-06-04", "Jan2-Jun3", "Jun4-Dec18")
    df["grp"] = np.where(df.sym.isin(["SPY", "QQQ"]), "SPY+QQQ", df.sym)
    df.to_csv("results/gann_trades.csv", index=False)
    s = df.groupby(["family", "setup", "anchor", "step", "variant", "grp", "flip", "period"]).R.agg(
        n="size", avgR="mean", win=lambda r: (r > 0).mean(), totR="sum",
        t=lambda r: r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 2 else np.nan).reset_index()
    s.to_csv("results/gann_summary.csv", index=False)
    print(s[~s.flip].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
