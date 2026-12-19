"""2x QQQ above the 200-day, done with LEAPS calls instead of a 2x ETF (modelled prices, 2010 -> 2026).

Rules (signal on the close, trade on the same close; the ETF versions in github_strategies_backtest.py use the same
timing):
  QQQ close > 200-day SMA -> hold ~1-year 0.80-delta calls sized to 2x the account in delta dollars
                             (delta x QQQ x shares = 2 x equity); the rest of the account sits in T-bills
  QQQ close < 200-day SMA -> sell the calls, all T-bills
  monthly check: re-size back to 2x only if delta leverage drifted outside 1.6x-2.4x;  roll to a new 1-year 0.80-delta call when < 6 months are left
Prices: Black-Scholes on the raw QQQ close, IV = VXN x iv_mult, r = 13-week T-bill (^IRX), dividend yield 0.6%.
Checked against real Alpaca QQQ LEAPS bars 2024-26 (results/leaps_calibration.csv): at 0.7-0.9 delta the model is within
~3% of the market (median).  Cost: `cost` x premium on every contract bought or sold (bid/ask).
"""
import sys
from math import exp, log, sqrt

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

Q = 0.006
YEARS = [2022, 2023, 2024, 2025, 2026]


def load():
    for _ in range(4):
        raw = yf.download(["QQQ", "^VXN", "^IRX", "BIL"], start="2008-01-01", end="2026-12-19", progress=False,
                          auto_adjust=False)
        c = raw["Close"].ffill()
        if c["QQQ"].notna().sum() > 4000 and c["^VXN"].notna().sum() > 4000:
            adj = raw["Adj Close"].ffill()
            return c, adj
    raise RuntimeError("download failed")


def bs(S, K, t, r, v):
    t = max(t, 1 / 365)
    d1 = (log(S / K) + (r - Q + v * v / 2) * t) / (v * sqrt(t))
    d2 = d1 - v * sqrt(t)
    return S * exp(-Q * t) * norm.cdf(d1) - K * exp(-r * t) * norm.cdf(d2), exp(-Q * t) * norm.cdf(d1)


def strike_for_delta(S, t, r, v, delta=0.80):
    d1 = norm.ppf(delta / exp(-Q * t))
    return S * exp(-(d1 * v * sqrt(t) - (r - Q + v * v / 2) * t))


def run(c, lev=2.0, iv_mult=1.0, cost=0.01, use_filter=True, start="2010-01-01", band=0.2):
    S, vxn, irx = c["QQQ"], c["^VXN"] / 100, c["^IRX"] / 100
    on = S > S.rolling(200).mean()
    d = c.loc[start:].index
    eq, cash, qty, K, expiry = [], 1.0, 0.0, None, None
    month = None
    for i, day in enumerate(d):
        s, v, r = S[day], vxn[day] * iv_mult, irx[day]
        if i:
            cash *= 1 + irx[d[i - 1]] / 252  # T-bill interest
        opt = 0.0
        if qty:
            t = (expiry - day).days / 365
            opt, delta = bs(s, K, t, r, v)
        want = on[day] if use_filter else True
        new_month = day.month != month
        month = day.month
        drift = False
        if qty and new_month:  # re-size only when delta leverage left the band (e.g. 1.6x-2.4x for 2x)
            equity_now = cash + qty * opt
            drift = abs(qty * delta * s / equity_now - lev) > band * lev
        if qty and (not want or (expiry - day).days < 182 or drift):
            cash += qty * opt * (1 - cost); qty = 0.0  # sell (to cash, or to re-size / roll below)
        if want and qty == 0.0:
            equity = cash
            t = 1.0
            K, expiry = strike_for_delta(s, t, r, v), day + pd.Timedelta(days=365)
            prem, delta = bs(s, K, t, r, v)
            qty = lev * equity / (delta * s)  # shares-equivalent of calls for 2x delta exposure
            spend = qty * prem * (1 + cost)
            if spend > equity:  # never borrow: cap at the whole account
                qty *= equity / spend; spend = equity
            cash -= spend
            opt = prem
        eq.append(cash + qty * (bs(s, K, (expiry - day).days / 365, r, v)[0] if qty else 0.0))
    return pd.Series(eq, index=d)


def etf_versions(c, adj, start="2010-01-01"):
    r = adj.pct_change().fillna(0)
    S = c["QQQ"]
    on = (S > S.rolling(200).mean()).astype(float).shift(1).fillna(0)
    lev2 = 2 * r["QQQ"] - 0.0095 / 252 - r["BIL"]
    out = {"QQQ buy & hold": (1 + r["QQQ"]).cumprod(),
           "2x QQQ ETF 200d": (1 + on * lev2 + (1 - on) * r["BIL"] - on.diff().abs().fillna(0) * 0.0005).cumprod()}
    return {k: v.loc[start:] / v.loc[start:].iloc[0] for k, v in out.items()}


def report(curves):
    rows = []
    for name, eq in curves.items():
        row = {"strategy": name}
        for y in YEARS:
            e = eq.loc[str(y)]
            base = eq.loc[:f"{y - 1}-12-31"].iloc[-1]
            path = pd.concat([pd.Series([base]), e.reset_index(drop=True)])
            row[str(y)] = (e.iloc[-1] / base - 1) * 100
            row[f"dd{y}"] = (path / path.cummax() - 1).min() * 100
        e = eq.loc["2021-12-31":]
        row["22-26 total"] = (e.iloc[-1] / e.iloc[0] - 1) * 100
        row["22-26 maxDD"] = (e / e.cummax() - 1).min() * 100
        yrs = len(eq) / 252
        row["2010-26 CAGR"] = ((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) * 100
        row["2010-26 maxDD"] = (eq / eq.cummax() - 1).min() * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def main():
    c, adj = load()
    curves = etf_versions(c, adj)
    curves["LEAPS 2x 200d, monthly re-size"] = run(c, band=0.0)
    curves["LEAPS 2x 200d"] = run(c)
    curves["LEAPS 2x 200d, IV +15%"] = run(c, iv_mult=1.15)
    curves["LEAPS 2x 200d, 2% cost"] = run(c, cost=0.02)
    curves["LEAPS 1x 200d"] = run(c, lev=1.0)
    curves["LEAPS 2x, no filter"] = run(c, use_filter=False)
    t = report(curves)
    t.to_csv("results/leaps_qqq_200d.csv")
    pd.to_pickle(curves, "results/leaps_qqq_200d_curves.pkl")
    pd.set_option("display.width", 250)
    print(t[[str(y) for y in YEARS] + ["22-26 total", "22-26 maxDD", "2010-26 CAGR", "2010-26 maxDD"]].round(1).to_string())
    print("\nworst drop inside each year (%):")
    print(t[[f"dd{y}" for y in YEARS]].round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())
