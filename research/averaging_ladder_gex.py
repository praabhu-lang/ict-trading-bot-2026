"""1-3-5-8-17 averaging ladder, GEX-filtered, max one-week hold (2026 only, the GEX proxy history window).

User, Dec 18 2026: use gamma exposure, hold at most a week, and once averaged exit when price gets back to
the average price.

  trend      : long only; close > SMA50 > SMA200, SMA200 rising (shorts hurt in the first study)
  GEX filter : pre-open volume-weighted proxy GEX for the entry day (src/backtest/gex_history.py, no look-ahead)
               all  = no filter;  pos = net GEX > 0;  above_flip = prior close > gamma flip;
               neg  = net GEX < 0 (the opposite, for contrast)
  ladder     : 1-3-5-8-17 of 34 units, adds every k x ATR14 against the last fill
  exits      : 1 tranche   -> take profit at entry + tp_first x step
               averaged    -> exit at average cost + tp_avg x step (tp_avg 0 = back to the average price)
               after the 5th tranche, one more step against -> final stop (or none with --no-final-stop)
               time stop: close at the 5th session's close (max one week)
"""
import logging
import sys
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, ".")
from src.backtest.gex_history import VolumeGexHistory  # noqa: E402

TICKERS = ["SPY", "QQQ", "AAPL", "AMD", "AMZN", "AVGO", "COST", "GOOGL", "JPM", "LLY", "MA", "META", "MSFT",
           "NFLX", "NVDA", "ORCL", "TSLA", "V", "WMT", "XOM"]
WINDOWS = [(date(2026, 1, 2), date(2026, 10, 7)), (date(2026, 10, 8), date(2026, 12, 18))]
PERIODS = [("2026-01-02", "2026-06-03", "Jan2-Jun3"), ("2026-06-04", "2026-12-18", "Jun4-Dec17")]
START_CASH = 10_000.0
LADDER = LADDER_DEFAULT = [1, 3, 5, 8, 17]


def load_prices():
    raw = yf.download(TICKERS, start="2025-01-01", end="2026-12-19", progress=False, auto_adjust=False,
                      group_by="ticker")
    out = {}
    for s in TICKERS:
        d = raw[s].dropna().copy()
        c = d["Close"]
        d["sma50"], d["sma200"] = c.rolling(50).mean(), c.rolling(200).mean()
        tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()],
                       axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d["trend"] = (c > d["sma50"]) & (d["sma50"] > d["sma200"]) & (d["sma200"] > d["sma200"].shift(20))
        out[s] = d.dropna()
    return out


def load_gex(prices):
    path = "results/averaging_ladder_gex_levels.csv"
    try:
        return pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        pass
    rows = []
    for s in TICKERS:
        closes = prices[s]["Close"].copy()
        closes.index = closes.index.date
        for w0, w1 in WINDOWS:
            g = VolumeGexHistory()
            g.prepare(s, w0, w1, closes)
            for d in closes.index:
                if w0 <= d <= w1:
                    r = g(s, d)
                    if r:
                        rows.append(dict(sym=s, date=pd.Timestamp(d), net_gex=r.net_gex, flip=r.gamma_flip,
                                         put_wall=r.put_wall, call_wall=r.call_wall))
        print(f"GEX {s}: {sum(1 for x in rows if x['sym'] == s)} days", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def gex_ok(row, mode, prior_close):
    if mode == "all":
        return True
    if row is None:
        return False
    if mode == "pos":
        return row.net_gex > 0
    if mode == "neg":
        return row.net_gex < 0
    if mode == "above_flip":
        return pd.notna(row.flip) and prior_close > row.flip
    raise ValueError(mode)


def mirror(d):
    """Short side = the long engine on negated prices: levels above, target below, P&L = entry - exit.
    (Quantities use |price|.)  Indicator columns (atr, trend, to_earn, f_*) are kept as they are."""
    m = d.copy()
    m["Open"], m["Close"] = -d["Open"], -d["Close"]
    m["High"], m["Low"] = -d["Low"], -d["High"]
    return m


def run(d, gex, mode, k, tp_first, tp_avg, max_days, final_stop, start, end, partial=0.0,
        entry="open", wall_gap=0.0, need_trend=True, size=1.0, expo=None, ladder=None, cooloff=0, earn_block=None, earn_exit=False, gate=None):
    """partial = 0: exit everything at average + tp_avg x step once averaged.
    partial > 0: at the average sell that fraction, run the rest to average + tp_first x step
    (or the time stop / final stop).  max_days None = no time stop.
    entry "open": buy tranche 1 at the open.  entry "putwall": limit buy at the pre-open put wall, only when the
    wall sits at least wall_gap x ATR under the prior close; no profit exit on the entry day (the high may have
    come before the touch)."""
    LADDER = ladder or LADDER_DEFAULT  # ladder=[1, 3, 5, 8]: final stop one step after level 4
    blocked_until = -1  # cooloff: no new entry for that many sessions after a final stop
    d = d.loc[start:end]
    o, h, l, c = (d[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    trend, atr, dates = d["trend"].to_numpy(), d["atr"].to_numpy(), d.index
    # earnings: d["to_earn"] = sessions until the next earnings gap day (0 = today)
    to_earn = d["to_earn"].to_numpy() if "to_earn" in d else np.full(len(d), 999)
    cash, fills, step, held, trades, eq = START_CASH, [], 0.0, 0, [], []
    realized, trimmed = 0.0, False
    for i in range(len(d)):
        px0 = None
        if not fills and i > 0 and i > blocked_until and (earn_block is None or to_earn[i] > earn_block) \
                and (trend[i - 1] or not need_trend) and (gate is None or (g_mult := gate(dates[i]))) and gex_ok(gex.get(dates[i]), mode, c[i - 1]):
            if entry == "open":
                px0 = o[i]
            else:
                row = gex.get(dates[i])
                pw = row.put_wall if row is not None else None
                if pw is not None and pd.notna(pw) and pw <= c[i - 1] - wall_gap * atr[i - 1] and l[i] <= pw:
                    px0 = min(o[i], pw)
        if px0 is not None:
            step, unit = k * atr[i - 1], size * cash / sum(LADDER_DEFAULT)  # size 3 = full ladder 3x equity
            if gate is not None and not isinstance(g_mult, bool):
                unit *= float(g_mult)  # gate may return a size multiplier instead of True
            fills, held, entry_i = [(unit * LADDER[0] / abs(px0), px0)], 0, i
            fill_i = [i]
            realized, trimmed = 0.0, False
        if fills:
            held += 1
            added, closed = False, None
            while not trimmed:  # adds and final stop, adverse fills first (no new adds once trimmed)
                lvl = fills[-1][1] - step
                if l[i] > lvl:
                    break
                px = min(o[i], lvl)
                if len(fills) < len(LADDER):
                    fills.append((unit * LADDER[len(fills)] / abs(px), px)); added = True
                    fill_i.append(i)
                elif final_stop:
                    closed = (px, "STOP"); break
                else:
                    break
            if trimmed and final_stop and l[i] <= stop_lvl:
                closed = (min(o[i], stop_lvl), "STOP")
            if closed is None and not added and not (entry == "putwall" and i == entry_i):
                qty = sum(q for q, _ in fills)
                avg = sum(q * p for q, p in fills) / qty
                averaged = len(fills) > 1
                if averaged and partial and not trimmed:
                    lvl = avg + tp_avg * step
                    if h[i] >= lvl:
                        px = max(o[i], lvl)
                        realized += sum(q * partial * (px - p) for q, p in fills)
                        fills = [(q * (1 - partial), p) for q, p in fills]
                        trimmed = True
                        stop_lvl = fills[-1][1] - step  # 'completely against' = one step under the last add
                if averaged and not partial:
                    tgt = avg + tp_avg * step
                else:
                    tgt = avg + tp_first * step
                if h[i] >= tgt:
                    closed = (max(o[i], tgt), "TP" if not averaged else ("RUN" if partial else "AVG"))
            if closed is None and earn_exit and to_earn[i] == 1:
                closed = (c[i], "EARN")  # tomorrow gaps on earnings: get out at today's close
            if closed is None and ((max_days and held >= max_days) or i == len(d) - 1):
                closed = (c[i], "TIME")
            if closed:
                pnl = realized + sum(q * (closed[0] - p) for q, p in fills)
                trades.append(dict(entry=dates[entry_i], exit=dates[i], tranches=len(fills), why=closed[1],
                                   trimmed=trimmed, pnl=pnl, ret=pnl / cash,
                                   fill_days=[j - entry_i for j in fill_i], exit_days=i - entry_i))
                cash += pnl; fills = []
                if closed[1] == "STOP" and cooloff:
                    blocked_until = i + cooloff
        eq.append(cash + realized * bool(fills) + sum(q * (c[i] - p) for q, p in fills))
        if expo is not None:
            expo.append(sum(q for q, _ in fills) * abs(c[i]))
    return trades, pd.Series(eq, index=dates)


def main():
    logging.basicConfig(level=logging.WARNING)
    prices = load_prices()
    g = load_gex(prices)
    gex = {s: {r.date: r for r in g[g.sym == s].itertuples()} for s in TICKERS}
    rows, tr_all = [], []
    styles = {  # name: (tp_avg, partial, max_days)
        "all@avg 5d": (0.0, 0.0, 5),
        "half@avg 5d": (0.0, 0.5, 5),
        "half@avg no-limit": (0.0, 0.5, None),
        "all@avg+1step no-limit": (1.0, 0.0, None),
    }
    for mode in ("all", "pos", "above_flip", "neg"):
        for k in (1.0, 1.5):
            for style, (tp_avg, partial, mx) in styles.items():
                for a, b, pn in PERIODS:
                    for s in TICKERS:
                        tr, eq = run(prices[s], gex[s], mode, k, 1.0, tp_avg, mx, True, a, b, partial)
                        t = pd.DataFrame(tr)
                        rows.append(dict(mode=mode, k=k, style=style, per=pn, sym=s,
                                         ret=eq.iloc[-1] / START_CASH - 1, maxdd=(eq / eq.cummax() - 1).min(),
                                         n=len(t), worst=t.ret.min() if len(t) else 0.0))
                        for x in tr:
                            tr_all.append(dict(mode=mode, k=k, style=style, per=pn, sym=s, **x))
    r, t = pd.DataFrame(rows), pd.DataFrame(tr_all)
    r.to_csv("results/averaging_ladder_gex_summary.csv", index=False)
    t.to_csv("results/averaging_ladder_gex_trades.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    agg = r.groupby(["per", "k", "style", "mode"]).agg(
        mean_ret=("ret", "mean"), med_ret=("ret", "median"), losers=("ret", lambda x: (x < 0).sum()),
        med_dd=("maxdd", "median"), worst_dd=("maxdd", "min"), trades=("n", "sum"), worst_trade=("worst", "min"))
    print(agg.round(4).to_string())
    base = t[t.k == 1.5]
    print("\n### k1.5 trade outcomes by exit (ret = % of equity)")
    print(base.groupby(["per", "style", "mode", "why"]).agg(n=("ret", "size"), avg=("ret", "mean"), tot=("ret", "sum"))
          .round(4).to_string())


if __name__ == "__main__":
    main()
