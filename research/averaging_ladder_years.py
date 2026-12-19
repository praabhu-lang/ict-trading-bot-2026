"""Averaging ladder (1-3-5-8-17), dip-limit entry, half at average, by calendar year with monthly drawdowns.

Entry: limit buy at prior close - 1 x ATR14 (no trend filter; GEX proxy history does not reach 2022).
Usage: venv/bin/python research/averaging_ladder_years.py 2022 2025 2026
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402

SIZE, K, DIP = 3.0, 1.5, 1.0


def prices():
    for _ in range(4):
        raw = yf.download(A.TICKERS, start="2020-06-01", end="2026-12-19", progress=False, auto_adjust=False,
                          group_by="ticker")
        out = {}
        for s in A.TICKERS:
            d = raw[s].dropna().copy()
            c = d["Close"]
            tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()],
                           axis=1).max(axis=1)
            d["atr"] = tr.rolling(14).mean()
            d["trend"] = True
            out[s] = d.dropna()
        if all(len(v) > 1000 for v in out.values()):
            return out
    raise RuntimeError("download incomplete")


class Wall:
    def __init__(self, put_wall):
        self.put_wall, self.net_gex, self.flip = put_wall, 1.0, np.nan


def dip_levels(d):
    c, a = d["Close"].to_numpy(), d["atr"].to_numpy()
    return {dt: Wall(c[i] - DIP * a[i]) for i, dt in enumerate(d.index[1:])}


def year(p, y):
    a, b = f"{y}-01-01", f"{y}-12-31"
    pnl, trades, expo = [], [], []
    for s in A.TICKERS:
        ex = []
        tr, eq = A.run(p[s], dip_levels(p[s]), "all", K, 1.0, 0.0, None, True, a, b, 0.5, entry="putwall",
                       need_trend=False, size=SIZE, expo=ex)
        d = eq.diff(); d.iloc[0] = eq.iloc[0] - A.START_CASH
        pnl.append(d.rename(s)); expo.append(pd.Series(ex, index=eq.index, name=s))
        trades += [dict(sym=s, **t) for t in tr]
    pnl = pd.concat(pnl, axis=1).fillna(0)
    t = pd.DataFrame(trades)
    port = 200_000 + pnl.sum(axis=1).cumsum()
    names = 10_000 + pnl.cumsum()
    expo = pd.concat(expo, axis=1).sum(axis=1)
    t["m"] = pd.to_datetime(t.exit).dt.month
    rows, peak, npeak, prev = [], 200_000.0, pd.Series(10_000.0, index=names.columns), 200_000.0
    for m in range(1, 13):
        idx = port.index[port.index.month == m]
        if not len(idx):
            continue
        dd, ndd, wsym = 0.0, 0.0, ""
        for i in idx:
            peak = max(peak, port[i]); dd = min(dd, port[i] / peak - 1)
            npeak = np.maximum(npeak, names.loc[i]); x = names.loc[i] / npeak - 1
            if x.min() < ndd:
                ndd, wsym = x.min(), x.idxmin()
        tm = t[t.m == m]
        rows.append(dict(month=pd.Timestamp(y, m, 1).strftime("%b"), profit=port[idx[-1]] - prev,
                         pct=(port[idx[-1]] / prev - 1) * 100, acct_dd=dd * 100, name_dd=ndd * 100, name=wsym,
                         worst_trade=tm.pnl.min() if len(tm) else 0.0, stops=int((tm.why == "STOP").sum()),
                         lvl4=int((tm.tranches >= 4).sum()), lvl5=int((tm.tranches == 5).sum()),
                         in_use=expo[idx].max() / 200_000 * 100))
        prev = port[idx[-1]]
    r = pd.DataFrame(rows)
    hold = np.mean([p[s].Close.loc[a:b].iloc[-1] / p[s].Close.loc[:f"{y - 1}-12-31"].iloc[-1] - 1 for s in A.TICKERS])
    spy = p["SPY"].Close.loc[a:b].iloc[-1] / p["SPY"].Close.loc[:f"{y - 1}-12-31"].iloc[-1] - 1
    return r, t, port, hold, spy


def main():
    years = [int(x) for x in sys.argv[1:]] or [2022, 2025, 2026]
    p = prices()
    pd.set_option("display.width", 220)
    for y in years:
        r, t, port, hold, spy = year(p, y)
        r.to_csv(f"results/averaging_ladder_{y}_monthly.csv", index=False)
        print(f"\n===== {y}  (20 names x $10k, size {SIZE:.0f}x, dip {DIP} ATR, step {K} ATR, half at average) =====")
        print(r.round({"profit": 0, "pct": 2, "acct_dd": 2, "name_dd": 1, "worst_trade": 0, "in_use": 0}).to_string(index=False))
        print(f"year: ${port.iloc[-1] - 200_000:,.0f} ({(port.iloc[-1] / 200_000 - 1) * 100:.1f}%), "
              f"max account DD {(port / port.cummax().clip(lower=200_000) - 1).min() * 100:.2f}%, "
              f"hold the 20 names {hold * 100:.1f}%, SPY {spy * 100:.1f}%, trades {len(t)}")
        reach = {lv: int((t.tranches >= lv).sum()) for lv in range(2, 6)}
        days = {lv: t[t.tranches >= lv].fill_days.map(lambda x: x[lv - 1]).median() for lv in range(2, 6) if reach[lv]}
        print(f"reached level 2-5: {reach}; median trading days to level: {days}")
        five = t[t.tranches == 5]
        if len(five):
            five = five.assign(entry=pd.to_datetime(five.entry).dt.date, exit=pd.to_datetime(five.exit).dt.date,
                               ret=(five.ret * 100).round(1))
            print(five[["sym", "entry", "fill_days", "exit", "why", "trimmed", "pnl", "ret"]].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
