"""Averaging ladder, long AND short, with the trend as confluence (2022, 2025, 2026).

Both sides: 1-3-5-8 ladder, 3x unit size, step 1.5 ATR, half out at the average, rest at 1 step, final stop one step
past the 8, no new ladder within 5 sessions of earnings and out at the close before the gap, ATR sizing
(0.5x / 1x / 2x by the stock's ATR% vs the bottom/top 20% of all names' history before the year).
  long : limit buy 1 ATR under the prior close;  short : limit sell 1 ATR over the prior close (mirror engine)
Trend confluence (on the prior close):
  200d  : long above the 200-day SMA, short below it
  full  : long close > SMA50 > SMA200 and SMA200 rising (20d);  short the mirror
Books: each side alone, and long+short together (each name's $10k serves both sides; they rarely overlap because the
trend states exclude each other).
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402
import averaging_ladder_learn as M  # noqa: E402
import averaging_ladder_years as Y  # noqa: E402

BASE = dict(ladder=[1, 3, 5, 8], earn_block=5, earn_exit=True)
YEARS = (2022, 2025, 2026)


def trend_cols(d):
    c = d["Close"]
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    rising = s200 > s200.shift(20)
    return {("200d", 1): c > s200, ("200d", -1): c < s200,
            ("full", 1): (c > s50) & (s50 > s200) & rising, ("full", -1): (c < s50) & (s50 < s200) & ~rising}


def side_run(d, side, trend, y, q20, q80, atr_size=True):
    x = d.copy()
    x["trend"] = trend_cols(d)[(trend, side)]
    if side < 0:
        x = A.mirror(x)
    gate = None
    if atr_size:
        a = d["f_atrp"]
        def gate(date):
            v = a.get(date, np.nan)
            return 0.5 if v < q20 else (2.0 if v > q80 else 1.0)
    ex = []
    tr, eq = A.run(x, Y.dip_levels(x), "all", Y.K, 1.0, 0.0, None, True, f"{y}-01-01", f"{y}-12-31", 0.5,
                   entry="putwall", need_trend=True, size=Y.SIZE, expo=ex, gate=gate, **BASE)
    pnl = eq.diff(); pnl.iloc[0] = eq.iloc[0] - A.START_CASH
    return tr, pnl, pd.Series(ex, index=eq.index)


def book(p, sides, trend, y):
    allv = pd.concat([p[s]["f_atrp"].loc[:f"{y - 1}-12-31"] for s in A.TICKERS]).dropna()
    q20, q80 = np.quantile(allv, [0.2, 0.8])
    pnl, expo, trades = [], [], []
    for s in A.TICKERS:
        for side in sides:
            tr, x, e = side_run(p[s], side, trend, y, q20, q80)
            pnl.append(x.rename((s, side))); expo.append(e)
            trades += [dict(sym=s, side=side, **t) for t in tr]
    pnl = pd.concat(pnl, axis=1).fillna(0)
    port = 200_000 + pnl.sum(axis=1).cumsum()
    t = pd.DataFrame(trades)
    months, peak, prev = [], 200_000.0, 200_000.0
    for m in range(1, 13):
        idx = port.index[port.index.month == m]
        dd = 0.0
        for i in idx:
            peak = max(peak, port[i]); dd = min(dd, port[i] / peak - 1)
        months.append(dict(m=m, pct=(port[idx[-1]] / prev - 1) * 100, dd=dd * 100))
        prev = port[idx[-1]]
    by_side = {sd: pnl.loc[:, [c for c in pnl.columns if c[1] == sd]].sum().sum() for sd in sides}
    return dict(ret=(port.iloc[-1] / 200_000 - 1) * 100, dd=(port / port.cummax().clip(lower=200_000) - 1).min() * 100,
                long_usd=by_side.get(1, 0.0), short_usd=by_side.get(-1, 0.0),
                trades=len(t), shorts=int((t.side < 0).sum()) if len(t) else 0,
                win=(t.pnl > 0).mean() * 100 if len(t) else np.nan,
                worst_trade=t.ret.min() * 100 if len(t) else 0.0,
                worst_short=t[t.side < 0].ret.min() * 100 if (len(t) and (t.side < 0).any()) else 0.0,
                in_use=pd.concat(expo, axis=1).sum(axis=1).max() / 200_000 * 100), pd.DataFrame(months), t


def main():
    p = M.prices()
    rows, monthly, trades = [], {}, []
    for trend in ("200d", "full"):
        for name, sides in (("long only", (1,)), ("short only", (-1,)), ("long + short", (1, -1))):
            for y in YEARS:
                r, m, t = book(p, sides, trend, y)
                rows.append(dict(trend=trend, book=name, year=y, **r))
                monthly[(trend, name, y)] = m
                if name == "long + short":
                    trades.append(t.assign(trend=trend, year=y))
                print(trend, name, y, round(r["ret"], 2), flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("results/averaging_ladder_shorts_summary.csv", index=False)
    pd.concat(trades).to_csv("results/averaging_ladder_shorts_trades.csv", index=False)
    pd.to_pickle(monthly, "results/averaging_ladder_shorts_monthly.pkl")
    pd.set_option("display.width", 230)
    print("\n" + r.round(2).to_string(index=False))
    print("\n3 years:\n" + r.groupby(["trend", "book"], sort=False).agg(
        sum_ret=("ret", "sum"), worst_dd=("dd", "min"), worst_trade=("worst_trade", "min"),
        long_usd=("long_usd", "sum"), short_usd=("short_usd", "sum")).round(2).to_string())


if __name__ == "__main__":
    main()
