"""Well-known public strategies (the ones GitHub repos and papers keep re-implementing), on our own data.

Daily adjusted closes (yfinance, dividends in).  Signals on the close, position from the NEXT session (no look-ahead),
cash earns BIL (T-bill ETF).  Costs: 5 bp per switch; 2x QQQ also pays 0.95%/yr fees + borrow at the T-bill rate.

  SPY / QQQ buy and hold
  QQQ 200d timing   (Faber 2007)            hold QQQ when close > 200-day SMA, else T-bills
  2x QQQ 200d       (the "TQQQ/QLD + 200d" repos)  daily-reset 2x QQQ when QQQ > 200d, else T-bills
  Dual momentum GEM (Antonacci)             monthly: SPY if its 12m return > T-bills and > EFA, EFA if EFA wins, else AGG
  RSI(2) dip        (Connors)               SPY: buy when RSI(2) < 10 and SPY > 200d, sell when close > 5-day SMA
  Momentum top 5    (Jegadeesh-Titman)      monthly: the 5 of our 20 names with the best 12-1 month return, equal weight
                                            (today's large caps -> survivorship bias, read it as an upper bound)
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402

COST = 0.0005
YEARS = [2022, 2023, 2024, 2025, 2026]


def load():
    syms = sorted(set(A.TICKERS + ["SPY", "QQQ", "EFA", "AGG", "BIL"]))
    for _ in range(4):
        px = yf.download(syms, start="2008-01-01", end="2026-12-19", progress=False, auto_adjust=True)["Close"]
        if px[["SPY", "QQQ", "BIL"]].notna().sum().min() > 4000:
            return px.ffill()
    raise RuntimeError("download failed")


def from_weights(px, w):
    """w: target weights decided on each close -> held from the next session."""
    r = px.pct_change().fillna(0)
    held = w.shift(1).fillna(0)
    cash = (1 - held.sum(axis=1)).clip(lower=0)
    ret = (held * r[held.columns]).sum(axis=1) + cash * r["BIL"]
    turnover = held.diff().abs().sum(axis=1).fillna(0)
    return ret - turnover * COST


def rsi(c, n=2):
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def strategies(px):
    out = {}
    one = lambda s: pd.DataFrame({s: 1.0}, index=px.index)  # noqa: E731
    out["SPY buy & hold"] = from_weights(px, one("SPY"))
    out["QQQ buy & hold"] = from_weights(px, one("QQQ"))
    q = px["QQQ"]
    on = (q > q.rolling(200).mean()).astype(float)
    out["QQQ 200d timing"] = from_weights(px, pd.DataFrame({"QQQ": on}))
    # 2x QQQ, daily reset: 2*r - fees - borrow on the extra 1x
    r = px.pct_change().fillna(0)
    lev = 2 * r["QQQ"] - 0.0095 / 252 - r["BIL"]
    held = on.shift(1).fillna(0)
    out["2x QQQ 200d timing"] = held * lev + (1 - held) * r["BIL"] - held.diff().abs().fillna(0) * COST
    out["2x QQQ buy & hold"] = lev
    # GEM, monthly on the last session
    m_end = px.index.to_series().groupby(px.index.to_period("M")).last()
    w = pd.DataFrame(0.0, index=px.index, columns=["SPY", "EFA", "AGG"])
    r12 = px / px.shift(252) - 1
    for d in m_end:
        if pd.isna(r12.at[d, "SPY"]):
            continue
        pick = ("SPY" if r12.at[d, "SPY"] >= r12.at[d, "EFA"] else "EFA") if r12.at[d, "SPY"] > r12.at[d, "BIL"] else "AGG"
        w.loc[d, pick] = 1.0
    w = w.loc[w.index.isin(m_end)].reindex(px.index).ffill().fillna(0)
    out["Dual momentum GEM"] = from_weights(px, w)
    # Connors RSI(2)
    s = px["SPY"]; rs = rsi(s); s200 = s.rolling(200).mean(); s5 = s.rolling(5).mean()
    pos, state = [], 0.0
    for i in range(len(s)):
        if state == 0 and rs.iloc[i] < 10 and s.iloc[i] > s200.iloc[i]:
            state = 1.0
        elif state == 1 and s.iloc[i] > s5.iloc[i]:
            state = 0.0
        pos.append(state)
    out["RSI(2) dip on SPY"] = from_weights(px, pd.DataFrame({"SPY": pos}, index=px.index))
    # cross-sectional momentum, top 5 of the 20, 12-1 month
    names = [x for x in A.TICKERS if x not in ("SPY", "QQQ")] + ["SPY", "QQQ"]
    mom = px[names].shift(21) / px[names].shift(252) - 1
    w = pd.DataFrame(np.nan, index=px.index, columns=names)
    for d in m_end:
        row = mom.loc[d].dropna()
        if len(row) >= 10:
            w.loc[d] = 0.0
            w.loc[d, row.nlargest(5).index] = 0.2
    out["Momentum top 5 of 20"] = from_weights(px, w.ffill().fillna(0))
    return pd.DataFrame(out)


def stats(r):
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    yrs = len(r) / 252
    return eq.iloc[-1] ** (1 / yrs) - 1, dd


def main():
    px = load()
    R = strategies(px).loc["2010-01-01":]
    rows = []
    for name, r in R.items():
        row = {"strategy": name}
        for y in YEARS:
            ry = r.loc[str(y)]
            eq = (1 + ry).cumprod()
            row[f"{y}"] = (eq.iloc[-1] - 1) * 100
            row[f"dd{y}"] = (eq / eq.cummax().clip(lower=1) - 1).min() * 100
        c, d = stats(r.loc["2022-01-01":]); row["22-26 total"] = ((1 + r.loc["2022-01-01":]).prod() - 1) * 100
        row["22-26 maxDD"] = d * 100
        c, d = stats(r); row["2010-26 CAGR"] = c * 100; row["2010-26 maxDD"] = d * 100
        rows.append(row)
    t = pd.DataFrame(rows).set_index("strategy")
    t.to_csv("results/github_strategies_backtest.csv")
    pd.set_option("display.width", 250)
    print(t[[str(y) for y in YEARS] + ["22-26 total", "22-26 maxDD", "2010-26 CAGR", "2010-26 maxDD"]].round(1).to_string())
    print("\nworst drawdown inside each year (%):")
    print(t[[f"dd{y}" for y in YEARS]].round(1).to_string())


if __name__ == "__main__":
    main()
