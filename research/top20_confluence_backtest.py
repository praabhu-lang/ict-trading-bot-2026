"""Top-20 confluence options backtest, 2026 (user's request Dec 18 2026).

Rules fixed BEFORE the first run (no tuning):
  Universe  SPY, QQQ + 18 large caps (averaging_ladder_gex.TICKERS). Days 2026-01-02 .. 2026-12-17.
  Decision  10:00 ET, from the 09:30-09:55 bars, pre-market 04:00-09:30, prior-day GEX levels.
  Votes (+1 bull / -1 bear / 0):
    market   SPY prior close vs its 20d SMA  +  SPY at 10:00 vs its open   (sign of the sum)
    trend    stock prior close vs its 20d SMA
    premkt   price at 10:00 above the pre-market high (+1) / below the pre-market low (-1)
    gex      price at 10:00 above / below the gamma flip (proxy GEX from Alpaca option volume, prior day)
    flow     09:30-10:00 signed volume: sum(volume * (close-open)/(high-low)); |net| >= 20% of volume
  Trade     |score| >= 3, one per ticker-day, direction = sign(score).
  Structure negative gamma and |score| >= 4 -> long ATM call/put ("naked" long)
            positive gamma                -> credit spread: short the first OTM strike against the move,
                                             long 2 listed strikes further out
            otherwise                     -> debit spread: long ATM, short 2 listed strikes out
  Expiry    the first listed expiry >= 2 calendar days out (weeklies).
  Exit      stock 5-min close beyond the opening 30-min range (low for bulls, high for bears) -> next bar;
            else 15:45. Option prices are Alpaca 5-min trade bars (entry = first trade from 10:00, within 15
            min); a leg with no trade -> the trade is dropped and counted.
  Costs     per leg per side max($0.02, 2% of price) + $0.65 per contract.
  Result    $ per 1 contract / 1 spread; 2026 split at Jun 4 (Jan 2-Jun 3 / Jun 4-Dec 17).
Not testable here: LLM news (look-ahead) and real tick order flow - those go into the live paper book.
"""
from __future__ import annotations

import sys
from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))
import market_db as mdb  # noqa: E402

TICKERS = ["SPY", "QQQ", "AAPL", "AMD", "AMZN", "AVGO", "COST", "GOOGL", "JPM", "LLY", "MA", "META", "MSFT", "NFLX",
           "NVDA", "ORCL", "TSLA", "V", "WMT", "XOM"]
START, END, SPLIT = date(2026, 1, 2), date(2026, 12, 17), date(2026, 6, 4)
FEE = 0.65
OUT = REPO / "results"


def slip(px: float) -> float:
    return max(0.02, 0.02 * px)


# ------------------------------------------------------------------ data
def stock_bars(t: str) -> pd.DataFrame:
    df = mdb.bars_5m(t, date(2025, 11, 1), END, regular_only=False)
    df["d"] = df.index.date
    df["m"] = df.index.hour * 60 + df.index.minute
    return df


def daily_from(df: pd.DataFrame) -> pd.DataFrame:
    r = df[(df.m >= 570) & (df.m < 960)]
    g = r.groupby("d").agg(open=("Open", "first"), close=("Close", "last"))
    g["sma20"] = g.close.rolling(20).mean()
    g["prev_close"] = g.close.shift(1)
    g["prev_sma20"] = g.sma20.shift(1)
    return g


def contracts(t: str) -> pd.DataFrame:
    fs = sorted((REPO / "data/gex_cache").glob(f"{t}_*.parquet"))
    c = pd.concat([pd.read_parquet(f, columns=["symbol", "expiry", "strike", "put_call"]) for f in fs])
    c = c.drop_duplicates("symbol")
    c["expiry"] = pd.to_datetime(c.expiry).dt.date
    return c


# ------------------------------------------------------------------ signals
def signals() -> pd.DataFrame:
    gex = pd.read_csv(REPO / "results/averaging_ladder_gex_levels.csv", parse_dates=["date"])
    gex["d"] = gex.date.dt.date
    gex = gex.set_index(["sym", "d"])
    spy = stock_bars("SPY")
    spy_d = daily_from(spy)
    spy10 = spy[spy.m == 595].set_index("d").Close            # 09:55 bar close = price at 10:00
    rows = []
    for t in TICKERS:
        b = stock_bars(t)
        dd = daily_from(b)
        for d, day in b.groupby("d"):
            if not (START <= d <= END) or d not in dd.index or pd.isna(dd.loc[d, "prev_sma20"]):
                continue
            pm = day[(day.m >= 240) & (day.m < 570)]
            op = day[(day.m >= 570) & (day.m < 600)]
            if len(op) < 6 or pm.empty or d not in spy_d.index or d not in spy10.index:
                continue
            px = float(op.Close.iloc[-1])
            mk = np.sign(np.sign(spy_d.loc[d, "prev_close"] - spy_d.loc[d, "prev_sma20"])
                         + np.sign(spy10.loc[d] - spy_d.loc[d, "open"]))
            tr = np.sign(dd.loc[d, "prev_close"] - dd.loc[d, "prev_sma20"])
            pmv = 1 if px > pm.High.max() else -1 if px < pm.Low.min() else 0
            g = gex.loc[(t, d)] if (t, d) in gex.index else None
            gx = 0 if g is None or pd.isna(g.flip) else (1 if px > g.flip else -1)
            rng = (op.High - op.Low).replace(0, np.nan)
            delta = float(np.nansum(op.Volume * (op.Close - op.Open) / rng))
            fl = 0 if abs(delta) < 0.2 * op.Volume.sum() else int(np.sign(delta))
            score = int(mk + tr + pmv + gx + fl)
            rows.append(dict(t=t, d=d, px=px, score=score, mkt=int(mk), trend=int(tr), premkt=pmv, gex=gx, flow=fl,
                             net_gex=None if g is None else g.net_gex, gap=dd.loc[d, "open"] / dd.loc[d, "prev_close"] - 1,
                             or_hi=float(op.High.max()), or_lo=float(op.Low.min())))
    return pd.DataFrame(rows)


def legs_for(s, cons: pd.DataFrame):
    side = "C" if s.score > 0 else "P"
    exps = sorted(e for e in cons.expiry.unique() if e >= s.d + timedelta(days=2))
    if not exps:
        return None
    ch = cons[(cons.expiry == exps[0]) & (cons.put_call == side)].sort_values("strike")
    ks = ch.strike.tolist()
    if len(ks) < 5:
        return None
    sym = dict(zip(ch.strike, ch.symbol))
    atm = min(ks, key=lambda k: abs(k - s.px))
    i = ks.index(atm)
    up = 1 if side == "C" else -1                                  # "further out" for this option type
    neg = s.net_gex is not None and s.net_gex < 0
    if neg and abs(s.score) >= 4:
        return "long", [(sym[atm], +1)]
    if s.net_gex is not None and s.net_gex > 0:
        # credit: sell against the move. Bull -> put spread below spot; bear -> call spread above.
        cs = "P" if side == "C" else "C"
        ch2 = cons[(cons.expiry == exps[0]) & (cons.put_call == cs)].sort_values("strike")
        k2 = ch2.strike.tolist()
        sym2 = dict(zip(ch2.strike, ch2.symbol))
        otm = [k for k in k2 if (k < s.px if cs == "P" else k > s.px)]
        if len(otm) < 3:
            return None
        short = otm[-1] if cs == "P" else otm[0]
        j = k2.index(short) + (-2 if cs == "P" else 2)
        if not 0 <= j < len(k2):
            return None
        return "credit", [(sym2[short], -1), (sym2[k2[j]], +1)]
    j = i + 2 * up
    if not 0 <= j < len(ks):
        return None
    return "debit", [(sym[atm], +1), (sym[ks[j]], -1)]


# ------------------------------------------------------------------ pricing
def run():
    sig = signals()
    sig.to_csv(OUT / "top20_confluence_signals.csv", index=False)
    trades = sig[sig.score.abs() >= 3].copy()
    print(f"{len(sig)} ticker-days, {len(trades)} with |score|>=3", flush=True)
    cons = {t: contracts(t) for t in TICKERS}
    plan = []
    for s in trades.itertuples():
        lg = legs_for(s, cons[s.t])
        if lg:
            plan.append((s, *lg))
    print(f"{len(plan)} trades with listed legs; fetching option bars by day", flush=True)
    h = mdb.alpaca_headers()
    by_day: dict[date, set] = {}
    for s, _, legs in plan:
        by_day.setdefault(s.d, set()).update(x for x, _ in legs)
    for k, (d, syms) in enumerate(sorted(by_day.items())):
        syms = sorted(syms)
        cids = mdb._cids(syms)
        q = f"SELECT COUNT(*) FROM option_days WHERE date=? AND cid IN ({','.join('?' * len(cids))})"
        if mdb.connect().execute(q, [d.isoformat(), *cids.values()]).fetchone()[0] < len(syms):
            for i in range(0, len(syms), 100):
                mdb.fetch_options(syms[i:i + 100], d, d, h)
        if k % 25 == 0:
            print(f"  {d} ({k + 1}/{len(by_day)})", flush=True)
    stocks = {t: stock_bars(t) for t in TICKERS}
    out, dropped = [], 0
    for s, kind, legs in plan:
        day = stocks[s.t][stocks[s.t].d == s.d]
        after = day[(day.m >= 600) & (day.m < 945)]
        bull = s.score > 0
        hit = after[(after.Close < s.or_lo) if bull else (after.Close > s.or_hi)]
        exit_m = int(hit.m.iloc[0]) + 5 if len(hit) else 945
        reason = "STOP" if len(hit) else "TIME"
        px_in, px_out = [], []
        for sym, _ in legs:
            ob = mdb.option_bars(sym, pd.Timestamp.combine(s.d, time(9, 30)).tz_localize(mdb.ET),
                                 pd.Timestamp.combine(s.d, time(16, 0)).tz_localize(mdb.ET), h)
            if ob.empty:
                break
            m = ob.index.hour * 60 + ob.index.minute
            e = ob[(m >= 600) & (m <= 615)]
            x = ob[(m >= exit_m) & (m <= exit_m + 15)] if reason == "STOP" else ob[(m >= 915) & (m < 945)]
            if e.empty or x.empty:
                break
            px_in.append(float(e.o.iloc[0]))
            px_out.append(float(x.o.iloc[0]) if reason == "STOP" else float(x.c.iloc[-1]))
        if len(px_in) < len(legs):
            dropped += 1
            continue
        pnl = 0.0
        for (sym, q), a, b in zip(legs, px_in, px_out):
            pnl += q * ((b - slip(b) * np.sign(q)) - (a + slip(a) * np.sign(q))) * 100 - 2 * FEE
        cost = sum((slip(a) + slip(b)) * 100 + 2 * FEE for a, b in zip(px_in, px_out))
        net_in = sum(-q * a for (_, q), a in zip(legs, px_in))        # >0 credit received, <0 debit paid
        out.append(dict(t=s.t, d=s.d, score=s.score, kind=kind, side="bull" if bull else "bear", legs=len(legs),
                        net_in=round(net_in, 2), cost=round(cost, 2), gross=round(pnl + cost, 2), reason=reason, exit_m=exit_m, pnl=round(pnl, 2),
                        mkt=s.mkt, trend=s.trend, premkt=s.premkt, gex=s.gex, flow=s.flow,
                        idx=s.t in ("SPY", "QQQ")))
    res = pd.DataFrame(out)
    res.to_csv(OUT / "top20_confluence_trades.csv", index=False)
    print(f"priced {len(res)} trades, dropped {dropped} (a leg had no trade at entry/exit)\n")
    report(res, sig)


def report(res: pd.DataFrame, sig: pd.DataFrame):
    res["half"] = np.where(pd.to_datetime(res.d).dt.date < SPLIT, "Jan2-Jun3", "Jun4-Dec17")

    def tab(by):
        g = res.groupby(by + ["half"]).pnl.agg(n="size", total="sum", avg="mean", win=lambda x: (x > 0).mean() * 100)
        return g.round(1).unstack("half")
    print("=== all trades (pnl after costs; gross = before costs) ===")
    print(res.groupby("half").agg(n=("pnl", "size"), total=("pnl", "sum"), avg=("pnl", "mean"),
                                  win=("pnl", lambda x: (x > 0).mean() * 100), gross=("gross", "sum"),
                                  costs=("cost", "sum")).round(1))
    print(res.groupby(["kind", "half"]).agg(n=("pnl", "size"), net=("pnl", "sum"), gross=("gross", "sum")).round(0))
    for by in (["kind"], ["side"], ["idx"], ["score"], ["reason"]):
        print(f"\n=== by {by[0]} ==="); print(tab(by).to_string())
    print("\n=== by ticker (both halves) ===")
    print(res.pivot_table(index="t", columns="half", values="pnl", aggfunc="sum").round(0).to_string())
    # does each vote help? avg pnl when the vote agrees with the trade vs not
    print("\n=== vote agreement (avg $ per trade) ===")
    for v in ("mkt", "trend", "premkt", "gex", "flow"):
        agree = np.sign(res[v]) == np.where(res.side == "bull", 1, -1)
        print(f"{v:7s} agrees: {res[agree].pnl.mean():7.1f} (n={agree.sum()})   not: {res[~agree].pnl.mean():7.1f} "
              f"(n={(~agree).sum()})")


if __name__ == "__main__":
    run()
