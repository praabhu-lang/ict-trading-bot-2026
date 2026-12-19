"""Long the stocks, short only SPY/QQQ (index hedge) - averaging ladder, shares only.

Same rules as research/averaging_ladder_shorts.py (4 levels, half at average, earnings exit, ATR sizing, 3x, trend
confluence).  Books are lists of (side, tickers); the account is $10k per name slot used.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402
import averaging_ladder_learn as M  # noqa: E402
import averaging_ladder_shorts as S  # noqa: E402

ETF = ["SPY", "QQQ"]
STOCKS = [s for s in A.TICKERS if s not in ETF]
BOOKS = {
    "long 20 (no shorts)": [(1, A.TICKERS)],
    "long 20 + short SPY/QQQ": [(1, A.TICKERS), (-1, ETF)],
    "long 18 stocks (no shorts)": [(1, STOCKS)],
    "long 18 stocks + short SPY/QQQ": [(1, STOCKS), (-1, ETF)],
}


def book(p, legs, trend, y):
    allv = pd.concat([p[s]["f_atrp"].loc[:f"{y - 1}-12-31"] for s in A.TICKERS]).dropna()
    q20, q80 = np.quantile(allv, [0.2, 0.8])
    names = sorted({s for _, ts in legs for s in ts})
    cap = 10_000 * len(names)
    pnl, expo, trades = [], [], []
    for side, ts in legs:
        for s in ts:
            tr, x, e = S.side_run(p[s], side, trend, y, q20, q80)
            pnl.append(x.rename((s, side))); expo.append(e)
            trades += [dict(sym=s, side=side, **t) for t in tr]
    pnl = pd.concat(pnl, axis=1).fillna(0)
    port = cap + pnl.sum(axis=1).cumsum()
    t = pd.DataFrame(trades)
    months, peak, prev = [], float(cap), float(cap)
    for m in range(1, 13):
        idx = port.index[port.index.month == m]
        dd = 0.0
        for i in idx:
            peak = max(peak, port[i]); dd = min(dd, port[i] / peak - 1)
        months.append(dict(m=m, pct=(port[idx[-1]] / prev - 1) * 100, dd=dd * 100))
        prev = port[idx[-1]]
    sh = t[t.side < 0]
    return dict(cap=cap, ret=(port.iloc[-1] / cap - 1) * 100,
                dd=(port / port.cummax().clip(lower=cap) - 1).min() * 100,
                long_usd=t[t.side > 0].pnl.sum(), short_usd=sh.pnl.sum(), shorts=len(sh),
                short_win=(sh.pnl > 0).mean() * 100 if len(sh) else np.nan,
                worst_trade=t.ret.min() * 100, worst_short=sh.ret.min() * 100 if len(sh) else 0.0), \
        pd.DataFrame(months), t


def main():
    p = M.prices()
    rows, monthly, trades = [], {}, []
    for trend in ("200d", "full"):
        for name, legs in BOOKS.items():
            for y in S.YEARS:
                r, m, t = book(p, legs, trend, y)
                rows.append(dict(trend=trend, book=name, year=y, **r)); monthly[(trend, name, y)] = m
                trades.append(t.assign(trend=trend, book=name, year=y))
    r = pd.DataFrame(rows)
    r.to_csv("results/averaging_ladder_index_hedge_summary.csv", index=False)
    pd.concat(trades).to_csv("results/averaging_ladder_index_hedge_trades.csv", index=False)
    pd.to_pickle(monthly, "results/averaging_ladder_index_hedge_monthly.pkl")
    pd.set_option("display.width", 230)
    print(r.round(2).to_string(index=False))
    print("\n3 years:\n" + r.groupby(["trend", "book"], sort=False).agg(
        sum_ret=("ret", "sum"), worst_dd=("dd", "min"), worst_trade=("worst_trade", "min"),
        long_usd=("long_usd", "sum"), short_usd=("short_usd", "sum")).round(2).to_string())


if __name__ == "__main__":
    main()
