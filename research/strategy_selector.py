"""A 'strategy of strategies': each month pick or weight the candidate strategies by their own past results.

Candidates (daily return streams, shares/ETFs only, from research/github_strategies_backtest.py + sector momentum):
  SPY, QQQ, QQQ 200d, 2x QQQ 200d, 2x QQQ buy & hold, dual momentum GEM, RSI(2) dip on SPY, sector momentum top 3,
  T-bills.  (Top-5-of-our-20 momentum is left out: survivorship bias.  LEAPS left out: modelled, not tradable at $10k.)

Selectors, decided on each month's last close using ONLY returns up to that close, held the next month:
  equal weight          all candidates, 1/N
  best 6m return        100% in the candidate with the best trailing 6-month return
  best 12m return       same, 12 months
  best 6m Sharpe        best trailing 6-month return / volatility
  top 3 by 6m Sharpe    equal weight in the best 3
  inverse volatility    weights 1/vol(3m), all candidates
  hedge (bandit)        exponential weights on monthly returns, learning rate 4 (online learning, keeps every arm alive)
Switching costs 10 bp of the turnover.
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, "research")
import github_strategies_backtest as G  # noqa: E402

SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
COST = 0.001
YEARS = [2022, 2023, 2024, 2025, 2026]


def candidates():
    px = G.load()
    R = G.strategies(px).drop(columns=["Momentum top 5 of 20"])
    sp = yf.download(SECTORS + ["BIL"], start="2008-01-01", end="2026-12-19", progress=False,
                     auto_adjust=True)["Close"].ffill()
    m_end = sp.index.to_series().groupby(sp.index.to_period("M")).last()
    mom = sp[SECTORS].shift(21) / sp[SECTORS].shift(252) - 1
    w = pd.DataFrame(np.nan, index=sp.index, columns=SECTORS)
    for d in m_end:
        row = mom.loc[d].dropna()
        if len(row) >= 5:
            w.loc[d] = 0.0
            w.loc[d, row.nlargest(3).index] = 1 / 3
    R["Sector momentum top 3"] = G.from_weights(sp, w.ffill().fillna(0)).reindex(R.index).fillna(0)
    R["T-bills"] = px["BIL"].pct_change().fillna(0)
    return R.loc["2010-01-01":]


def select(R, how):
    month_ends = R.index.to_series().groupby(R.index.to_period("M")).last()
    monthly = (1 + R).groupby(R.index.to_period("M")).prod() - 1
    names = list(R.columns)
    W = pd.DataFrame(np.nan, index=R.index, columns=names)
    logw = np.zeros(len(names))
    picks = []
    for k, (per, d) in enumerate(month_ends.items()):
        if k < 12:
            continue
        past = R.loc[:d]
        if how == "equal weight":
            w = np.ones(len(names)) / len(names)
        elif how in ("best 6m return", "best 12m return"):
            n = 126 if "6m" in how else 252
            sc = (1 + past.iloc[-n:]).prod() - 1
            w = (sc.index == sc.idxmax()).astype(float)
        elif how in ("best 6m Sharpe", "top 3 by 6m Sharpe"):
            x = past.iloc[-126:]
            ex = x.sub(x["T-bills"], axis=0)  # Sharpe on the return ABOVE T-bills; T-bills themselves score 0
            sc = ex.mean() / (x.std() + 1e-9)
            sc["T-bills"] = 0.0
            top = sc.nlargest(1 if how == "best 6m Sharpe" else 3).index
            w = np.isin(names, top).astype(float); w /= w.sum()
        elif how == "inverse volatility":
            v = past.iloc[-63:].std() + 1e-6
            w = (1 / v).to_numpy().copy(); w /= w.sum()
        elif how == "hedge (bandit)":
            logw += 4.0 * monthly.loc[per].to_numpy()  # learn from the month that just closed
            w = np.exp(logw - logw.max()); w /= w.sum()
        else:
            raise ValueError(how)
        W.loc[d] = w
        picks.append((d, names[int(np.argmax(w))]))
    W = W.ffill().fillna(0)
    held = W.shift(1).fillna(0)
    ret = (held * R).sum(axis=1) - held.diff().abs().sum(axis=1).fillna(0) * COST
    return ret.loc["2011-01-01":], pd.DataFrame(picks, columns=["date", "top"]).set_index("date")


def table(curves):
    rows = []
    for name, r in curves.items():
        row = {"strategy": name}
        for y in YEARS:
            e = (1 + r.loc[str(y)]).cumprod()
            row[str(y)] = (e.iloc[-1] - 1) * 100
        e = (1 + r.loc["2022":]).cumprod()
        row["22-26"] = (e.iloc[-1] - 1) * 100
        row["22-26 DD"] = (e / e.cummax().clip(lower=1) - 1).min() * 100
        e = (1 + r).cumprod()
        row["2011-26 CAGR"] = (e.iloc[-1] ** (252 / len(r)) - 1) * 100
        row["2011-26 DD"] = (e / e.cummax() - 1).min() * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("strategy")


def main():
    R = candidates()
    sel = {}
    picks = {}
    for how in ("equal weight", "best 6m return", "best 12m return", "best 6m Sharpe", "top 3 by 6m Sharpe",
                "inverse volatility", "hedge (bandit)"):
        sel[f"AGENT: {how}"], picks[how] = select(R, how)
    base = {c: R[c].loc["2011-01-01":] for c in R.columns}
    t = table({**base, **sel})
    t.to_csv("results/strategy_selector.csv")
    pd.to_pickle({"sel": sel, "picks": picks, "R": R}, "results/strategy_selector.pkl")
    pd.set_option("display.width", 250)
    print(t.round(1).to_string())
    for how in ("best 6m Sharpe", "top 3 by 6m Sharpe", "hedge (bandit)"):
        p = picks[how].loc["2021-12-01":]
        print(f"\n{how}: months as top pick 2022-26:", p.top.value_counts().to_dict())


if __name__ == "__main__":
    main()
