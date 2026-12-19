"""1-3-5-8-17 averaging ladder on trending stocks / index ETFs (daily bars, yfinance).

Idea (user, Dec 18 2026): instead of taking a stop, add the next tranche of the ladder at each stop level,
betting on a reversal. 34 units in total = the whole slot; the last stop after the 17-unit fill is final.

Rules (long in an uptrend, mirror for short in a downtrend):
  trend up   : close > SMA50 > SMA200 and SMA200 above its value 20 days ago
  entry      : flat + trend -> buy tranche 1 at next open
  step       : k x ATR14 (fixed at first entry); level n = previous fill - step
  add        : low touches the level -> fill next tranche there (at the open if it gapped through)
  take profit: high >= average cost + tp x step  -> sell everything (not on a day that added)
  final stop : after the 5th tranche, one more step against -> close everything
Daily bars: on a day that touches both, the adverse fill is assumed first (conservative).

Variants: ladder 1-3-5-8-17, flat 1-1-1-1-1 (same total), and "no averaging" (all 34 units at entry,
stop at one step).  Each symbol runs alone on $10k, compounding, max notional = equity (no margin).
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf

INDEXES = ["SPY", "QQQ", "IWM", "DIA"]
STOCKS = ["NVDA", "AAPL", "MSFT", "META", "AMZN", "GOOGL", "AVGO", "TSLA", "AMD", "NFLX", "LLY", "COST",
          "JPM", "PLTR", "UBER", "ANET", "CRWD", "INTC", "BA", "PYPL", "NKE", "DIS", "XOM", "SMCI"]
LADDERS = {"1-3-5-8-17": [1, 3, 5, 8, 17], "flat 5x": [1, 1, 1, 1, 1], "no-avg": [1]}
PERIODS = [("2010-01-01", "2023-12-31", "2010-23"), ("2024-01-01", "2025-12-31", "2024-25"),
           ("2026-01-02", "2026-06-03", "26 Jan2-Jun3"), ("2026-06-04", "2026-12-31", "26 Jun4-now")]
START_CASH = 10_000.0


def load(symbols):
    raw = yf.download(symbols, start="2008-06-01", progress=False, auto_adjust=True, group_by="ticker")
    out = {}
    for s in symbols:
        d = raw[s].dropna()
        if len(d) < 260:
            continue
        d = d.copy()
        c = d["Close"]
        d["sma50"], d["sma200"] = c.rolling(50).mean(), c.rolling(200).mean()
        tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        up = (c > d["sma50"]) & (d["sma50"] > d["sma200"]) & (d["sma200"] > d["sma200"].shift(20))
        dn = (c < d["sma50"]) & (d["sma50"] < d["sma200"]) & (d["sma200"] < d["sma200"].shift(20))
        d["sig"] = np.where(up, 1, np.where(dn, -1, 0))
        out[s] = d.dropna()
    return out


def run(d, ladder, k, tp, start, end, allow_short=True):
    d = d.loc[start:end]
    o, h, l, c = (d[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    sig, atr, dates = d["sig"].to_numpy(), d["atr"].to_numpy(), d.index
    units_total = sum(ladder) if len(ladder) > 1 else 1
    cash, side, fills, step, trades = START_CASH, 0, [], 0.0, []
    eq_curve, unit_cash = [], 0.0
    pending = 0

    def pos_value(px):
        return sum(q * (px - p) * side for q, p in fills)

    for i in range(len(d)):
        if side == 0 and pending:
            side, step = pending, k * atr[i - 1]
            unit_cash = cash / units_total
            q = unit_cash * (ladder[0] if len(ladder) > 1 else 1) / o[i]
            fills, entry_day = [(q, o[i])], dates[i]
            pending = 0
        if side:
            added, closed = False, None
            while True:  # adds / final stop (adverse first)
                n = len(fills)
                lvl = fills[-1][1] - side * step
                hit = l[i] <= lvl if side > 0 else h[i] >= lvl
                if not hit:
                    break
                px = o[i] if (side > 0 and o[i] < lvl) or (side < 0 and o[i] > lvl) else lvl
                if n < len(ladder):
                    fills.append((unit_cash * ladder[n] / px, px)); added = True
                else:
                    closed = (px, "STOP"); break
            if closed is None and not added:
                qty = sum(q for q, _ in fills)
                avg = sum(q * p for q, p in fills) / qty
                tgt = avg + side * tp * step
                if (side > 0 and h[i] >= tgt) or (side < 0 and l[i] <= tgt):
                    px = o[i] if (side > 0 and o[i] > tgt) or (side < 0 and o[i] < tgt) else tgt
                    closed = (px, "TP")
            if closed is None and i == len(d) - 1:
                closed = (c[i], "OPEN")
            if closed:
                pnl = pos_value(closed[0])
                trades.append(dict(entry=entry_day, exit=dates[i], side=side, tranches=len(fills), why=closed[1],
                                   pnl=pnl, ret=pnl / cash, days=(dates[i] - entry_day).days))
                cash += pnl; side, fills = 0, []
        eq_curve.append(cash + (pos_value(c[i]) if side else 0))
        if side == 0 and i < len(d) - 1 and cash > 0:
            if sig[i] == 1 or (allow_short and sig[i] == -1):
                pending = int(sig[i])
    eq = pd.Series(eq_curve, index=dates)
    return trades, eq


def summarize(trades, eq):
    t = pd.DataFrame(trades)
    dd = (eq / eq.cummax() - 1).min()
    if t.empty:
        return dict(n=0, ret=0.0, maxdd=dd, win=np.nan, stops=0, deep=0, worst=np.nan)
    return dict(n=len(t), ret=eq.iloc[-1] / START_CASH - 1, maxdd=dd, win=(t.pnl > 0).mean(),
                stops=int((t.why == "STOP").sum()), deep=int((t.tranches >= 4).sum()), worst=t.ret.min())


def main():
    k = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    tp = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    data = load(INDEXES + STOCKS)
    rows = []
    for s, d in data.items():
        for lname, lad in LADDERS.items():
            for a, b, pname in PERIODS:
                if d.loc[a:b].empty:
                    continue
                tr, eq = run(d, lad, k, tp, a, b)
                bh = d.loc[a:b, "Close"]
                rows.append(dict(sym=s, grp="index" if s in INDEXES else "stock", ladder=lname, period=pname,
                                 bh=bh.iloc[-1] / bh.iloc[0] - 1, **summarize(tr, eq)))
    r = pd.DataFrame(rows)
    r.to_csv(f"results/averaging_ladder_k{k}_tp{tp}.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    print(f"\n=== step = {k} x ATR14, take profit = avg {'+' if tp >= 0 else ''}{tp} step ===")
    agg = r.groupby(["period", "grp", "ladder"]).agg(
        syms=("sym", "count"), med_ret=("ret", "median"), mean_ret=("ret", "mean"), mean_bh=("bh", "mean"),
        med_dd=("maxdd", "median"), worst_dd=("maxdd", "min"), trades=("n", "sum"), stops=("stops", "sum"),
        deep=("deep", "sum"), losers=("ret", lambda x: (x < 0).sum()), blown=("maxdd", lambda x: (x < -0.5).sum()))
    print(agg.round(3).to_string())
    return r


if __name__ == "__main__":
    main()
