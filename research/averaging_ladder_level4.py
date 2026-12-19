"""Averaging ladder: cut at level 4 (1-3-5-8, final stop one step after the 8) + ways to avoid the stocks that failed.

Variants (all 3x unit size, dip limit 1 ATR, step 1.5 ATR, half at average, 20 names x $10k):
  5 levels              1-3-5-8-17 (the earlier run)
  4 levels              1-3-5-8, same unit size (17-unit add dropped)
  4 lv + hindsight skip drops NFLX AMD META NVDA GOOGL ORCL (the 2022/2025 full-ladder losers) - HINDSIGHT, not tradable
  4 lv + 60d cool-off   after a final stop, that name gets no new ladder for 60 sessions
  4 lv + above 200d     new ladders only when the prior close is above the 200-day SMA
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402
import averaging_ladder_years as Y  # noqa: E402

def load_earnings(path="results/earnings_dates.csv"):
    """Gap day per report: after 4pm ET -> next session, otherwise the report day (yfinance earnings dates)."""
    e = pd.read_csv(path)
    out = {}
    for sym, g in e.groupby("sym"):
        ts = pd.to_datetime(g.ts, utc=True).dt.tz_convert("America/New_York")
        out[sym] = sorted({(t.normalize().tz_localize(None), t.hour >= 16) for t in ts})
    return out


def sessions_to_earnings(index, events):
    n = len(index)
    react = []
    for day, after_close in events:
        j = index.searchsorted(day)
        if j < n and index[j] == day and after_close:
            j += 1
        if j < n:
            react.append(j)
    out = np.full(n, 999)
    for j in sorted(set(react)):
        lo = max(0, j - 30)
        out[lo:j + 1] = np.minimum(out[lo:j + 1], j - np.arange(lo, j + 1))
    return out


EARN = load_earnings()
HINDSIGHT = {"NFLX", "AMD", "META", "NVDA", "GOOGL", "ORCL"}
VARIANTS = {
    "5 levels": dict(ladder=[1, 3, 5, 8, 17]),
    "4 levels": dict(ladder=[1, 3, 5, 8]),
    "4 lv + hindsight skip": dict(ladder=[1, 3, 5, 8], skip=HINDSIGHT),
    "4 lv + 60d cool-off": dict(ladder=[1, 3, 5, 8], cooloff=60),
    "4 lv + above 200d": dict(ladder=[1, 3, 5, 8], above200=True),
}


def run_year(p, y, ladder, skip=(), cooloff=0, above200=False, earn_block=None, earn_exit=False):
    a, b = f"{y}-01-01", f"{y}-12-31"
    names = [s for s in A.TICKERS if s not in skip]
    cap = 10_000 * len(names)
    pnl, trades, expo = [], [], []
    for s in names:
        d = p[s].copy()
        d["trend"] = d["Close"] > d["Close"].rolling(200).mean()
        d["to_earn"] = sessions_to_earnings(d.index, EARN.get(s, []))
        ex = []
        tr, eq = A.run(d, Y.dip_levels(d), "all", Y.K, 1.0, 0.0, None, True, a, b, 0.5, entry="putwall",
                       need_trend=above200, size=Y.SIZE, expo=ex, ladder=ladder, cooloff=cooloff,
                       earn_block=earn_block, earn_exit=earn_exit)
        x = eq.diff(); x.iloc[0] = eq.iloc[0] - A.START_CASH
        pnl.append(x.rename(s)); expo.append(pd.Series(ex, index=eq.index))
        trades += [dict(sym=s, **t) for t in tr]
    pnl = pd.concat(pnl, axis=1).fillna(0)
    port = cap + pnl.sum(axis=1).cumsum()
    names_eq = 10_000 + pnl.cumsum()
    t = pd.DataFrame(trades)
    t["m"] = pd.to_datetime(t.exit).dt.month
    rows, peak, npeak, prev = [], float(cap), pd.Series(10_000.0, index=names_eq.columns), float(cap)
    for m in range(1, 13):
        idx = port.index[port.index.month == m]
        if not len(idx):
            continue
        dd, ndd = 0.0, 0.0
        for i in idx:
            peak = max(peak, port[i]); dd = min(dd, port[i] / peak - 1)
            npeak = np.maximum(npeak, names_eq.loc[i]); ndd = min(ndd, (names_eq.loc[i] / npeak - 1).min())
        rows.append(dict(m=m, pct=(port[idx[-1]] / prev - 1) * 100, dd=dd * 100, ndd=ndd * 100))
        prev = port[idx[-1]]
    full = len(ladder)
    deep = t[t.tranches == full]
    per_name = pnl.sum() / 10_000 * 100
    return dict(ret=(port.iloc[-1] / cap - 1) * 100, profit=port.iloc[-1] - cap, dd=(port / port.cummax().clip(lower=cap) - 1).min() * 100,
                worst_name=per_name.min(), worst_sym=per_name.idxmin(), worst_trade=t.ret.min() * 100,
                full=len(deep), full_stopped=int((deep.why == "STOP").sum()), trades=len(t),
                in_use=pd.concat(expo, axis=1).sum(axis=1).max() / cap * 100, months=pd.DataFrame(rows))


def main():
    p = Y.prices()
    res = {(v, y): run_year(p, y, **kw) for v, kw in VARIANTS.items() for y in (2022, 2025, 2026)}
    pd.set_option("display.width", 230)
    summ = pd.DataFrame([dict(variant=v, year=y, **{k: x for k, x in r.items() if k != "months"}) for (v, y), r in res.items()])
    summ.to_csv("results/averaging_ladder_level4_summary.csv", index=False)
    print(summ.round(1).to_string(index=False))
    tot = summ.groupby("variant", sort=False).agg(sum_ret=("ret", "sum"), worst_dd=("dd", "min"), worst_name=("worst_name", "min"),
                                                  worst_trade=("worst_trade", "min"))
    print("\n3 years:\n" + tot.round(1).to_string())
    for v in VARIANTS:
        m = pd.concat({y: res[(v, y)]["months"].set_index("m")[["pct", "dd"]] for y in (2022, 2025, 2026)}, axis=1)
        m.index = [pd.Timestamp(2000, i, 1).strftime("%b") for i in m.index]
        print(f"\n--- {v}: monthly % and account drawdown % ---\n" + m.round(2).to_string())


if __name__ == "__main__":
    main()
