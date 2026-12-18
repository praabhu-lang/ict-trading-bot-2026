"""SPY 0DTE ATM/+3 call credit spread sold at 15:15: does it survive the bot's real exit (buy back at 15:45 when SPY is
near the short strike, else let it expire) and SPY's physical settlement?  Option 5-min bars from data/marketdb."""
import sqlite3
from datetime import time

import numpy as np
import pandas as pd

con = sqlite3.connect("data/marketdb/market_data.db")
ET = "America/New_York"
und = pd.read_sql("SELECT ts, open, close FROM bars_5m WHERE symbol='SPY' AND ts>=?", con,
                  params=(int(pd.Timestamp("2024-02-01").timestamp()),))
und.index = pd.DatetimeIndex(pd.to_datetime(und.pop("ts"), unit="s", utc=True)).tz_convert(ET)
und = und[(und.index.time >= time(9, 30)) & (und.index.time < time(16, 0))]
c = pd.read_sql("SELECT id, symbol, expiry, strike FROM contracts WHERE underlying='SPY' AND cp='C'", con)
c = c[c.expiry >= "2024-02-01"]
hs = lambda p: max(0.01, 0.01 * p)  # noqa: E731


def bar_open(cid, t0, t1):
    r = con.execute("SELECT o FROM option_5m WHERE cid=? AND ts>=? AND ts<=? ORDER BY ts LIMIT 1",
                    (int(cid), int(t0.timestamp()), int(t1.timestamp()))).fetchone()
    return r[0] if r else None


rows = []
for day, u in und.groupby(und.index.date):
    d = pd.Timestamp(day).tz_localize(ET)
    e, x = d + pd.Timedelta(hours=15, minutes=15), d + pd.Timedelta(hours=15, minutes=45)
    x2 = d + pd.Timedelta(hours=15, minutes=55)
    if e not in u.index or x not in u.index:
        continue
    s_in, s_x, s_close = u.at[e, "open"], u.at[x, "open"], u["close"].iloc[-1]
    cc = c[c.expiry == day.isoformat()].set_index("strike")
    if cc.empty:
        continue
    ks = min(cc.index, key=lambda k: abs(k - s_in)); kl = ks + 3
    if kl not in cc.index:
        continue
    win = pd.Timedelta(minutes=10)
    so, lo = bar_open(cc.at[ks, "id"], e, e + win), bar_open(cc.at[kl, "id"], e, e + win)
    if not so or not lo:
        continue
    credit = (so - hs(so)) - (lo + hs(lo))
    sx, lx = bar_open(cc.at[ks, "id"], x, x + win), bar_open(cc.at[kl, "id"], x, x + win)
    expiry_val = min(max(s_close - ks, 0), 3)
    row = dict(day=pd.Timestamp(day), credit=credit, s_in=s_in, s_x=s_x, s_close=s_close, ks=ks,
               hold=(credit - expiry_val) * 100,
               between=ks < s_close < kl)  # would be assigned on the short only -> short SPY shares
    sx2, lx2 = bar_open(cc.at[ks, "id"], x2, x2 + pd.Timedelta(minutes=4)), bar_open(cc.at[kl, "id"], x2, x2 + pd.Timedelta(minutes=4))
    if sx2 is not None and lx2 is not None and x2 in u.index:
        row["close_1555"] = (credit - ((sx2 + hs(sx2)) - (lx2 - hs(lx2)))) * 100
        s_x2 = u.at[x2, "open"]
        row["at1555_if_near"] = row["close_1555"] if s_x2 >= ks - 0.5 else row["hold"]
        row["between_after_1555"] = (s_x2 < ks - 0.5) and (ks < s_close < kl)
    if sx is not None and lx is not None:
        debit = (sx + hs(sx)) - (lx - hs(lx))
        row["close_1545"] = (credit - debit) * 100
        for buf in (0.0, 0.5, 1.0):
            near = s_x >= ks - buf
            row[f"bot_buf{buf}"] = row["close_1545"] if near else row["hold"]
            row[f"bot_buf{buf}_closed"] = near
    rows.append(row)
r = pd.DataFrame(rows).dropna()
PER = {"2024": ("2024", "2024"), "2025": ("2025", "2025"), "26 Jan2-Jun3": ("2026-01-02", "2026-06-03"),
       "26 Jun4-Dec17": ("2026-06-04", "2026-12-31")}
out = []
for col in ("hold", "close_1545", "bot_buf1.0", "bot_buf0.5", "bot_buf0.0", "close_1555", "at1555_if_near"):
    row = {"exit": col}
    for p, (a, b) in PER.items():
        row[p] = r.set_index("day")[col].loc[a:b].sum()
    row["worst day"] = r[col].min()
    out.append(row)
pd.set_option("display.width", 200)
print(len(r), "days")
print(pd.DataFrame(out).round(0).to_string(index=False))
print("share of days the bot rule (buffer $1) buys back at 15:45:", round(r["bot_buf1.0_closed"].mean() * 100), "%")
print("15:55 rule: days left to expire that still closed between the strikes:", int(r.between_after_1555.sum()))
print("days SPY closed between the strikes (short assigned, long not):", int(r.between.sum()), "of", len(r))
r.to_csv("results/late_call_spread_exit_check.csv", index=False)
