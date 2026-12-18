"""Which SPY / QQQ options make money?  A scan of every stored contract (data/marketdb, Feb 2024 -> Dec 17 2026).

For each session, ticker, expiry (0DTE / next expiry), call/put, strike (+-12 $1 strikes around the open) and entry time
(09:35, 10:00, 12:00, 14:00, 15:15): buy at the option's first 5-min bar open at/after the entry time (within 10 min),
then
  0DTE  -> hold to expiry: worth max(0, S_close - K) for a call (S_close = last regular 5-min close of the day)
  0DTE  -> sell at the 15:55 bar close
  next  -> hold overnight to its expiry (next session's close)
Cost: half-spread max($0.01, 1% of price) on every fill (none at expiry settlement).  Seller = the other side of the
same trade with the same costs.  Moneyness at entry, call view: (S/K - 1) for calls, (K/S - 1) for puts, so > 0 = ITM.
Results per contract (x100 shares) and as % of the premium paid.
"""
from datetime import time

import numpy as np
import pandas as pd
import sqlite3

DB = "data/marketdb/market_data.db"
ENTRIES = [time(9, 35), time(10, 0), time(12, 0), time(14, 0), time(15, 15)]
MONEY_BINS = [-1, -0.01, -0.005, -0.0025, -0.001, 0.001, 0.0025, 0.005, 0.01, 1]
MONEY_LABELS = ["OTM >1%", "OTM .5-1%", "OTM .25-.5%", "OTM .1-.25%", "ATM ±.1%", "ITM .1-.25%", "ITM .25-.5%",
                "ITM .5-1%", "ITM >1%"]


def period(d):
    if d < pd.Timestamp("2025-01-01"):
        return "2024"
    if d < pd.Timestamp("2026-01-01"):
        return "2025"
    return "2026 Jan2-Jun3" if d < pd.Timestamp("2026-06-04") else "2026 Jun4-Dec17"


def half_spread(p):
    return np.maximum(0.01, 0.01 * p)


def underlying(con, sym):
    b = pd.read_sql("SELECT ts, open, close FROM bars_5m WHERE symbol=? AND ts>=?", con,
                    params=(sym, int(pd.Timestamp("2024-01-25").timestamp())))
    b.index = pd.DatetimeIndex(pd.to_datetime(b.pop("ts"), unit="s", utc=True)).tz_convert("America/New_York")
    b = b[(b.index.time >= time(9, 30)) & (b.index.time < time(16, 0))]
    return b


def scan_ticker(con, sym):
    und = underlying(con, sym)
    day_close = und.groupby(und.index.date)["close"].last()
    contracts = pd.read_sql("SELECT id, expiry, cp, strike FROM contracts WHERE underlying=?", con, params=(sym,))
    contracts["expiry"] = pd.to_datetime(contracts.expiry).dt.date
    meta = contracts.set_index("id")
    rows = []
    months = pd.period_range("2024-02", "2026-12", freq="M")
    for m in months:
        a, b = m.start_time.tz_localize("America/New_York"), m.end_time.tz_localize("America/New_York")
        ob = pd.read_sql(
            "SELECT o.cid, o.ts, o.o, o.c FROM option_5m o JOIN contracts c ON c.id=o.cid "
            "WHERE c.underlying=? AND o.ts>=? AND o.ts<=?", con, params=(sym, int(a.timestamp()), int(b.timestamp())))
        if ob.empty:
            continue
        ob["t"] = pd.to_datetime(ob.ts, unit="s", utc=True).dt.tz_convert("America/New_York")
        ob["day"] = ob.t.dt.date
        ob["tod"] = ob.t.dt.time
        ob = ob.join(meta, on="cid")
        ob = ob[(ob.expiry >= ob.day)]
        sessions = sorted(ob.day.unique())
        for day, g in ob.groupby("day"):
            if day not in day_close.index:
                continue
            nxt = [s for s in day_close.index if s > day]
            u = und[und.index.date == day]
            last = g[g.tod == time(15, 55)].set_index("cid")["c"]
            for et in ENTRIES:
                lo = pd.Timestamp.combine(day, et).tz_localize("America/New_York")
                win = g[(g.t >= lo) & (g.t <= lo + pd.Timedelta(minutes=10))]
                if win.empty:
                    continue
                first = win.sort_values("t").drop_duplicates("cid")
                su = u[u.index >= lo]
                if su.empty:
                    continue
                s_in = su["open"].iloc[0]
                for r in first.itertuples():
                    zero = r.expiry == day
                    if not zero and (not nxt or r.expiry != nxt[0]):
                        continue
                    k, call = r.strike, r.cp == "C"
                    money = (s_in / k - 1) if call else (k / s_in - 1)
                    if r.o <= 0:
                        continue
                    buy = r.o + half_spread(r.o)
                    sell_in = r.o - half_spread(r.o)
                    s_exp = day_close[day] if zero else day_close.get(r.expiry, np.nan)
                    if np.isnan(s_exp):
                        continue
                    intrinsic = max(0.0, (s_exp - k) if call else (k - s_exp))
                    base = dict(sym=sym, day=pd.Timestamp(day), entry=et.strftime("%H:%M"), cp=r.cp, money=money,
                                prem=r.o, k=k, s_in=s_in, s_exp=s_exp,
                                extrinsic=r.o - max(0.0, (s_in - k) if call else (k - s_in)))
                    style = "0DTE to expiry" if zero else "next expiry, overnight"
                    rows.append(dict(base, style=style, buy_pnl=(intrinsic - buy) * 100, buy_ret=intrinsic / buy - 1,
                                     sell_pnl=(sell_in - intrinsic) * 100))
                    if zero and r.cid in last.index and lo.time() < time(15, 55):
                        px = last[r.cid]
                        rows.append(dict(base, style="0DTE exit 15:55",
                                         buy_pnl=(px - half_spread(px) - buy) * 100,
                                         buy_ret=(px - half_spread(px)) / buy - 1,
                                         sell_pnl=(sell_in - px - half_spread(px)) * 100))
        print(sym, m, len(rows), flush=True)
    return pd.DataFrame(rows)


def main():
    con = sqlite3.connect(DB)
    df = pd.concat([scan_ticker(con, s) for s in ("SPY", "QQQ")], ignore_index=True)
    df["mbin"] = pd.cut(df.money, MONEY_BINS, labels=MONEY_LABELS)
    df["period"] = df.day.map(period)
    df.to_parquet("results/option_chain_scan.parquet")
    print(len(df), "trades")


if __name__ == "__main__":
    main()
