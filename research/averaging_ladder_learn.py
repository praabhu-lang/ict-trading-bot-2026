"""Averaging ladder that learns from its own past trades (walk-forward, no look-ahead).

Base strategy (candidates): 1-3-5-8 ladder, 3x unit size, dip limit 1 ATR under the prior close, step 1.5 ATR, half at
the average, no new ladder within 5 sessions of earnings and out at the close before the gap.  Optionally the 200-day
filter on top.

Step 1 - history: run the base strategy 2015 -> 2026 on every name, record each trade with what was known at entry
         (prior-close features).
Step 2 - learners, retrained at each month start on trades that CLOSED before that month:
  bucket gate : like src/strategy/gex_learn.py - a bucket switches OFF when its last 30 trades average < 0
                (min 30).  Buckets: the symbol, and the 200d/20d/VIX/ATR state at entry.  Trade only if all ON.
  ridge model : numpy ridge regression of trade return on standardized features; trade if predicted return > 0.
Step 3 - re-run the strategy with the learner deciding each new ladder; 2022, 2025, 2026 each from $10k per name.
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, "research")
import averaging_ladder_gex as A  # noqa: E402
import averaging_ladder_level4 as L  # noqa: E402
import averaging_ladder_years as Y  # noqa: E402

BASE = dict(ladder=[1, 3, 5, 8], earn_block=5, earn_exit=True)
FEATS = ["dist200", "dist50", "ret5", "ret20", "atrp", "vix", "spy200", "to_earn", "sym_last20"]
WINDOW, MIN_N = 30, 30


def prices():
    for _ in range(4):
        raw = yf.download(A.TICKERS + ["^VIX"], start="2013-06-01", end="2026-12-19", progress=False,
                          auto_adjust=False, group_by="ticker")
        if all(len(raw[s].dropna()) > 3000 for s in A.TICKERS):
            break
    vix = raw["^VIX"]["Close"].dropna()
    spy = raw["SPY"]["Close"].dropna()
    spy200 = (spy / spy.rolling(200).mean() - 1)
    out = {}
    for s in A.TICKERS:
        d = raw[s].dropna().copy()
        c = d["Close"]
        tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()],
                       axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d["trend"] = c > c.rolling(200).mean()
        d["to_earn"] = L.sessions_to_earnings(d.index, L.EARN.get(s, []))
        f = pd.DataFrame(index=d.index)  # known at the prior close -> shift(1)
        f["dist200"] = c / c.rolling(200).mean() - 1
        f["dist50"] = c / c.rolling(50).mean() - 1
        f["ret5"] = c.pct_change(5)
        f["ret20"] = c.pct_change(20)
        f["atrp"] = d["atr"] / c
        f["vix"] = vix.reindex(d.index).ffill()
        f["spy200"] = spy200.reindex(d.index).ffill()
        d[[f"f_{x}" for x in f.columns]] = f.shift(1).to_numpy()
        d["f_to_earn"] = np.minimum(d["to_earn"], 30)
        out[s] = d.dropna(subset=["atr", "f_dist200"])
    return out


def history(p, above200):
    rows = []
    for s in A.TICKERS:
        d = p[s]
        tr, _ = A.run(d, Y.dip_levels(d), "all", Y.K, 1.0, 0.0, None, True, "2015-01-01", "2026-12-31", 0.5,
                      entry="putwall", need_trend=above200, size=Y.SIZE, **BASE)
        for t in tr:
            x = d.loc[t["entry"]]
            rows.append(dict(sym=s, entry=t["entry"], exit=t["exit"], ret=t["ret"],
                             **{k: x[f"f_{k}"] for k in FEATS if k != "sym_last20"}))
    h = pd.DataFrame(rows).sort_values("entry").reset_index(drop=True)
    # the symbol's own record: average of its last 20 trades closed before this entry
    h["sym_last20"] = np.nan
    for s, g in h.groupby("sym"):
        for i in g.index:
            past = g[g.exit < h.at[i, "entry"]].sort_values("exit").ret.tail(20)
            h.at[i, "sym_last20"] = past.mean() if len(past) >= 5 else 0.0
    return h


def buckets(row):
    return {"sym": row["sym"],
            "trend": "above200" if row["dist200"] > 0 else "below200",
            "ret20": "up20" if row["ret20"] > 0 else "down20",
            "vix": "vix<20" if row["vix"] < 20 else ("vix20-30" if row["vix"] < 30 else "vix30+"),
            "atr": "atr<2%" if row["atrp"] < 0.02 else ("atr2-3%" if row["atrp"] < 0.03 else "atr3%+")}


class Learner:
    def __init__(self, hist, kind):
        self.h, self.kind, self.cache = hist, kind, {}

    def _fit(self, month):
        if month in self.cache:
            return self.cache[month]
        past = self.h[self.h.exit < month]
        if self.kind == "bucket":
            off = set()
            b = past.apply(buckets, axis=1, result_type="expand")
            for col in b.columns:
                for val, g in past.groupby(b[col]):
                    last = g.sort_values("exit").ret.tail(WINDOW)
                    if len(last) >= MIN_N and last.mean() < 0:
                        off.add((col, val))
            model = off
        else:
            if len(past) < 300:
                model = None
            else:
                X = past[FEATS].to_numpy(float)
                y = past.ret.clip(past.ret.quantile(0.01), past.ret.quantile(0.99)).to_numpy()
                mu, sd = X.mean(0), X.std(0) + 1e-9
                Z = np.c_[np.ones(len(X)), (X - mu) / sd]
                lam = np.eye(Z.shape[1]) * 50.0; lam[0, 0] = 0
                w = np.linalg.solve(Z.T @ Z + lam, Z.T @ y)
                model = (mu, sd, w)
        self.cache[month] = model
        return model

    def size(self, sym, feats, date, lo=0.5, hi=2.0):
        """Sizing instead of skipping: bottom 20% of the model's scores (vs its own training-set scores) -> lo,
        top 20% -> hi, else 1."""
        month = pd.Timestamp(date.year, date.month, 1)
        m = self._fit(month)
        if m is None:
            return 1.0
        mu, sd, w = m
        if ("q", month) not in self.cache:
            past = self.h[self.h.exit < month]
            sc = w[0] + ((past[FEATS].to_numpy(float) - mu) / sd) @ w[1:]
            self.cache[("q", month)] = np.quantile(sc, [0.2, 0.8])
        q20, q80 = self.cache[("q", month)]
        x = np.array([feats[k] for k in FEATS], float)
        sc = float(w[0] + ((x - mu) / sd) @ w[1:])
        return lo if sc < q20 else (hi if sc > q80 else 1.0)

    def take(self, sym, feats, date):
        month = pd.Timestamp(date.year, date.month, 1)
        m = self._fit(month)
        if self.kind == "bucket":
            return not any((k, v) in m for k, v in buckets(dict(sym=sym, **feats)).items())
        if m is None:
            return True
        mu, sd, w = m
        x = np.array([feats[k] for k in FEATS], float)
        return float(w[0] + ((x - mu) / sd) @ w[1:]) > 0


def sym_record(hist, sym, date):
    past = hist[(hist.sym == sym) & (hist.exit < date)].sort_values("exit").ret.tail(20)
    return past.mean() if len(past) >= 5 else 0.0


ATR_SIZE = None


def run_year(p, hist, y, learner, above200):
    a, b = f"{y}-01-01", f"{y}-12-31"
    cap = 200_000
    pnl, trades = [], []
    for s in A.TICKERS:
        d = p[s]
        if learner is None:
            gate = None
        else:
            def gate(date, s=s, d=d):
                x = d.loc[date]
                feats = {k: x[f"f_{k}"] for k in FEATS if k != "sym_last20"}
                feats["sym_last20"] = sym_record(hist, s, date)
                if learner == "atr":  # no learning: size by volatility rank vs the stock universe's history
                    return ATR_SIZE(feats["atrp"])
                if getattr(learner, "sizing", False):
                    return learner.size(s, feats, date)
                return learner.take(s, feats, date)
        tr, eq = A.run(d, Y.dip_levels(d), "all", Y.K, 1.0, 0.0, None, True, a, b, 0.5, entry="putwall",
                       need_trend=above200, size=Y.SIZE, gate=gate, **BASE)
        x = eq.diff(); x.iloc[0] = eq.iloc[0] - A.START_CASH
        pnl.append(x.rename(s)); trades += [dict(sym=s, **t) for t in tr]
    pnl = pd.concat(pnl, axis=1).fillna(0)
    port = cap + pnl.sum(axis=1).cumsum()
    t = pd.DataFrame(trades)
    months = []
    peak, prev = float(cap), float(cap)
    for m in range(1, 13):
        idx = port.index[port.index.month == m]
        dd = 0.0
        for i in idx:
            peak = max(peak, port[i]); dd = min(dd, port[i] / peak - 1)
        months.append(dict(m=m, pct=(port[idx[-1]] / prev - 1) * 100, dd=dd * 100))
        prev = port[idx[-1]]
    return dict(ret=(port.iloc[-1] / cap - 1) * 100, dd=(port / port.cummax().clip(lower=cap) - 1).min() * 100,
                worst_trade=t.ret.min() * 100, trades=len(t), win=(t.pnl > 0).mean() * 100,
                avg_trade=t.pnl.mean()), pd.DataFrame(months)


def main():
    p = prices()
    out, monthly = [], {}
    for above200 in (False, True):
        hist = history(p, above200)
        hist.to_csv(f"results/averaging_ladder_learn_history_{'200d' if above200 else 'all'}.csv", index=False)
        for name in ("no learner", "bucket gate", "ridge model"):
            learner = None if name == "no learner" else Learner(hist, "bucket" if name == "bucket gate" else "ridge")
            for y in (2022, 2025, 2026):
                r, m = run_year(p, hist, y, learner, above200)
                base = "4lv+earn+200d" if above200 else "4lv+earn"
                out.append(dict(base=base, learner=name, year=y, **r))
                monthly[(base, name, y)] = m
                print(base, name, y, {k: round(v, 2) for k, v in r.items()}, flush=True)
    r = pd.DataFrame(out)
    r.to_csv("results/averaging_ladder_learn_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + r.round(2).to_string(index=False))
    print("\n3 years:\n" + r.groupby(["base", "learner"]).agg(sum_ret=("ret", "sum"), worst_dd=("dd", "min"),
                                                               worst_trade=("worst_trade", "min"),
                                                               trades=("trades", "sum")).round(2).to_string())
    pd.to_pickle(monthly, "results/averaging_ladder_learn_monthly.pkl")


if __name__ == "__main__":
    main()
