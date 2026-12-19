"""Tastytrade-style (Tom Sosnoff) iron condors on SPY and QQQ with real Alpaca option prices, Feb 2024 -> Dec 2026.

Entry   first session of each week, at the close.  Expiry = monthly (3rd Friday) expiry closest to 45 days (30-65),
        as tastytrade does; several weekly entries share a monthly expiry.
        Short strikes ~16 delta: K = S * exp(-/+ sigma sqrt(T) + sigma^2 T / 2), sigma = VIX (SPY) / VXN (QQQ) close,
        snapped to listed strikes; long wings $W further out (W = 5).
        Filter variants: all = every week;  ivr30 = only when VIX/VXN IV rank (vs prior 252 sessions) >= 30.
Prices  Alpaca DAILY option bars (trade prints).  A leg that printed today is marked at its close (entry day: always
        repriced from IV so all legs share the close); otherwise the latest implied vol is repriced at today's close
        and time (Black-Scholes, r = 0): its own if it printed in the last 3 sessions, else the other leg on the same
        side's (no skew between them).  No usable IV at entry -> entry moves to the next session (up to 3 tries).
        Costs: half-spread c per leg per fill (c = $0.03 base, $0.06 stress) + $0.02/contract/leg fees.
Manage  tasty    : close at 50% of the credit or at 21 days to expiry, whichever first (daily closes).
        tasty_2x : same, plus a stop when the loss reaches 2x the credit.
        expiry   : hold to expiry; settle at intrinsic value (ITM legs pay the half-spread).
Sizing  max loss per condor = (W - credit) x 100; condors = floor(equity x 5% / max loss) (equity = realised);
        total open max loss <= 50% of equity; < 1 condor -> skip.
Windows 2024 (Feb-Dec), 2025, 2026 Jan 2-Jun 3, 2026 Jun 4-Dec 18, each from the starting equity ($10k and $20k).
        Positions still open at a window's end are closed at that day's mark.  Drawdown is on daily
        mark-to-market equity.
"""
import sqlite3
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, "src")
import market_db as m  # noqa: E402

DB = "data/marketdb/market_data.db"
YEAR = 365.0
FEE = 0.02
WIDTH = 5.0
LAST = m._last_session()
WINDOWS = [("2024", date(2024, 2, 1), date(2024, 12, 31)), ("2025", date(2025, 1, 1), date(2025, 12, 31)),
           ("2026 Jan2-Jun3", date(2026, 1, 2), date(2026, 6, 3)), ("2026 Jun4-Dec18", date(2026, 6, 4), date(2026, 12, 18))]


def bs(s, k, iv, t, call):
    sd = iv * np.sqrt(t)
    d1 = (np.log(s / k) + 0.5 * sd * sd) / sd
    c = s * ndtr(d1) - k * ndtr(d1 - sd)
    return c if call else c - s + k


def ivol(p, s, k, t, call):
    lo, hi = 0.01, 3.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if bs(s, k, mid, t, call) > p:
            hi = mid
        else:
            lo = mid
    iv = (lo + hi) / 2
    intr = max(s - k, 0) if call else max(k - s, 0)
    return iv if p > intr + 0.005 and 0.011 < iv < 2.95 else np.nan


# ------------------------------------------------------------------------------------- daily option bars (cached)
def con():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS option_1d (symbol TEXT, date TEXT, c REAL, v REAL, PRIMARY KEY (symbol, date))"
              " WITHOUT ROWID")
    c.execute("CREATE TABLE IF NOT EXISTS option_1d_done (symbol TEXT, d0 TEXT, d1 TEXT, PRIMARY KEY (symbol, d0, d1))"
              " WITHOUT ROWID")
    return c


def fetch_daily(syms, d0, d1, cx, h):
    d1 = min(d1, LAST)                                  # the free data plan rejects anything newer than 15 min
    todo = [s for s in syms if not cx.execute("SELECT 1 FROM option_1d_done WHERE symbol=? AND d0<=? AND d1>=?",
                                             (s, d0.isoformat(), d1.isoformat())).fetchone()]
    if todo:
        params = {"symbols": ",".join(todo), "timeframe": "1Day", "start": d0.isoformat(),
                  "end": min(pd.Timestamp(d1 + timedelta(days=1), tz="UTC"),
                                                 pd.Timestamp.now(tz="UTC") - timedelta(minutes=16)).isoformat(), "limit": 10000}
        while True:
            js = m._get(m.OPT_URL, h, params)
            rows = [(s, b["t"][:10], b["c"], b["v"]) for s, bars in (js.get("bars") or {}).items() for b in bars]
            cx.executemany("INSERT OR REPLACE INTO option_1d VALUES (?,?,?,?)", rows)
            if not js.get("next_page_token"):
                break
            params["page_token"] = js["next_page_token"]
        cx.executemany("INSERT OR IGNORE INTO option_1d_done VALUES (?,?,?)",
                       [(s, d0.isoformat(), d1.isoformat()) for s in todo])
        cx.commit()
    q = f"SELECT symbol, date, c FROM option_1d WHERE symbol IN ({','.join('?' * len(syms))}) AND date BETWEEN ? AND ?"
    df = pd.read_sql(q, cx, params=[*syms, d0.isoformat(), d1.isoformat()])
    return {s: dict(zip(pd.to_datetime(g.date).dt.date, g.c)) for s, g in df.groupby("symbol")}


def occ(t, exp, cp, k):
    return f"{t}{exp:%y%m%d}{cp}{int(round(k * 1000)):08d}"


# ---------------------------------------------------------------------------------------------- build trades
def build(ticker, cx, h):
    """Every weekly condor candidate with its daily marks; sizing/management are applied later."""
    d = pd.read_sql("SELECT date, close FROM daily WHERE symbol=? AND date>='2023-01-01' ORDER BY date", cx,
                    params=(ticker,))
    d["date"] = pd.to_datetime(d.date).dt.date
    px = dict(zip(d.date, d.close))
    sessions = [x for x in d.date if x >= date(2024, 2, 1)]
    vsym = "^VIX" if ticker == "SPY" else "^VXN"
    v = pd.read_sql("SELECT date, close FROM daily WHERE symbol=? ORDER BY date", cx, params=(vsym,))
    v["date"] = pd.to_datetime(v.date).dt.date
    vs = v.set_index("date").close
    ivr = ((vs - vs.rolling(252).min().shift(1)) / (vs.rolling(252).max().shift(1) - vs.rolling(252).min().shift(1)))
    lst = m.listings(ticker)
    weeks = pd.Series(sessions, index=pd.to_datetime(sessions)).groupby(pd.Grouper(freq="W-FRI")).first().dropna()
    out = []
    for first in weeks:
        k0 = sessions.index(first)
        for tries in range(3):
            if k0 + tries >= len(sessions):
                break
            day = sessions[k0 + tries]
            exps = [e for e in lst if e.weekday() == 4 and 15 <= e.day <= 21 and 30 <= (e - day).days <= 65]
            if not exps or day not in vs.index:
                continue
            exp = min(exps, key=lambda e: abs((e - day).days - 45))
            S, sig = px[day], vs[day] / 100
            T = (exp - day).days / YEAR
            ks = lst[exp]
            snap = lambda x: float(ks[np.abs(ks - x).argmin()])  # noqa: E731
            ksp = snap(S * np.exp(-sig * np.sqrt(T) + 0.5 * sig * sig * T))
            ksc = snap(S * np.exp(sig * np.sqrt(T) + 0.5 * sig * sig * T))
            lo_k, hi_k = ks[ks <= ksp - 4], ks[ks >= ksc + 4]     # wing = nearest listed strike ~$5 out
            if not len(lo_k) or not len(hi_k):
                continue
            klp = float(lo_k[np.abs(lo_k - (ksp - WIDTH)).argmin()])
            klc = float(hi_k[np.abs(hi_k - (ksc + WIDTH)).argmin()])
            if ksp - klp > 7.5 or klc - ksc > 7.5:
                continue
            legs = [("P", ksp, -1), ("C", ksc, -1), ("P", klp, 1), ("C", klc, 1)]
            syms = [occ(ticker, exp, cp, k) for cp, k, _ in legs]
            look0 = sessions[max(k0 + tries - 3, 0)]
            bars = fetch_daily(syms, look0, exp, cx, h)
            # every session from entry to expiry: mark each leg.  IV of a leg = its own latest print's IV; a leg with
            # no print in the last 3 sessions borrows the latest IV of the other leg on the same side (no skew).
            span = [x for x in sessions if day <= x <= exp]
            hist = [y for y in sessions if look0 <= y <= exp]
            ivs = {}
            for s_, (cp, k, _) in zip(syms, legs):
                b = bars.get(s_, {})
                ser = {}
                for x in hist:
                    if x in b and x in px:
                        iv = ivol(b[x], px[x], k, max((exp - x).days, 0.25) / YEAR, cp == "C")
                        if not np.isnan(iv):
                            ser[x] = iv
                ivs[s_] = pd.Series(ser, dtype=float)
            sib = {syms[0]: syms[2], syms[2]: syms[0], syms[1]: syms[3], syms[3]: syms[1]}
            marks = {s_: {} for s_ in syms}
            ok = True
            for s_, (cp, k, _) in zip(syms, legs):
                b = bars.get(s_, {})
                for x in span:
                    t_ = max((exp - x).days, 0.25) / YEAR
                    if x == exp:
                        marks[s_][x] = max(px[x] - k, 0) if cp == "C" else max(k - px[x], 0)
                        continue
                    if x in b and x != day:
                        marks[s_][x] = b[x]
                        continue
                    best = None
                    for src in (s_, sib[s_]):
                        prior = ivs[src][ivs[src].index <= x]
                        if len(prior) and sessions.index(x) - sessions.index(prior.index[-1]) <= 3:
                            best = prior.iloc[-1]
                            break
                    if best is None:
                        prior = ivs[s_][ivs[s_].index <= x]
                        best = prior.iloc[-1] if len(prior) else None
                    if best is None:
                        if x == day:
                            ok = False
                        continue
                    marks[s_][x] = b[x] if x in b else bs(px[x], k, best, t_, cp == "C")
            if not ok or any(day not in marks[s_] for s_ in syms):
                continue
            val = pd.DataFrame(marks).reindex(span).ffill()
            ic = -(val[syms[0]] + val[syms[1]]) + (val[syms[2]] + val[syms[3]])     # value of the short condor (<0)
            out.append(dict(ticker=ticker, entry=day, exp=exp, S=S, sig=sig, ivr=ivr.get(day, np.nan),
                            width=min(ksp - klp, klc - ksc),
                            ksp=ksp, ksc=ksc, cost_to_close=-ic, spot=pd.Series({x: px[x] for x in span}), legs=val,
                            syms=syms))
            break
    return out


def manage(c, mode, cpx):
    """Exit day and per-condor P&L ($ per 1 condor) for one candidate."""
    credit = -c["legs"].iloc[0][c["syms"][2:]].sum() + c["legs"].iloc[0][c["syms"][:2]].sum() - 4 * cpx
    if credit <= 0.05:
        return None
    ctc = c["cost_to_close"]
    for x, v in ctc.iloc[1:].items():
        dte = (c["exp"] - x).days
        close_cost = v + 4 * cpx
        if x == c["exp"]:
            itm = (c["legs"].loc[x] > 0).sum()
            close_cost = v + itm * cpx
            return x, credit, (credit - close_cost) * 100 - FEE * (4 + itm), "expiry"
        if mode in ("tasty", "tasty_2x") and credit - close_cost >= 0.5 * credit:
            return x, credit, (credit - close_cost) * 100 - FEE * 8, "50pct"
        if mode == "tasty_2x" and credit - close_cost <= -2 * credit:
            return x, credit, (credit - close_cost) * 100 - FEE * 8, "stop2x"
        if mode in ("tasty", "tasty_2x") and dte <= 21:
            return x, credit, (credit - close_cost) * 100 - FEE * 8, "21dte"
    return None


def simulate(cands, mode, filt, cpx, start_eq, d0, d1):
    cs = [c for c in cands if d0 <= c["entry"] <= d1 and (filt == "all" or c["ivr"] >= 0.30)]
    cs.sort(key=lambda c: c["entry"])
    eq, opened, trades = start_eq, [], []
    days = sorted({x for c in cs for x in c["cost_to_close"].index if x <= d1} | {d1})
    for day in days:
        for o in list(opened):                              # exits
            if o["exit"] <= day:
                eq += o["pnl"]
                trades.append(o)
                opened.remove(o)
        for c in [c for c in cs if c["entry"] == day]:      # entries
            r = manage(c, mode, cpx)
            if r is None:
                continue
            ex, credit, pnl1, why = r
            maxloss = (c["width"] - credit) * 100
            n = int(np.floor(eq * 0.05 / maxloss))
            if n < 1 or sum(o["maxloss"] for o in opened) + n * maxloss > 0.5 * eq:
                continue
            if ex > d1:                                     # window ends first: close at that day's mark
                v = c["cost_to_close"].get(d1, c["cost_to_close"][c["cost_to_close"].index <= d1].iloc[-1])
                ex, pnl1, why = d1, (credit - v - 4 * cpx) * 100 - FEE * 8, "window_end"
            opened.append(dict(ticker=c["ticker"], entry=c["entry"], exp=c["exp"], exit=ex, n=n, credit=credit,
                               pnl=pnl1 * n, maxloss=n * maxloss, why=why, ivr=c["ivr"], ksp=c["ksp"], ksc=c["ksc"],
                               S=c["S"], ctc=c["cost_to_close"], cpx=cpx))
    for o in opened:
        eq += o["pnl"]; trades.append(o)
    t = pd.DataFrame(trades)
    # daily mark-to-market equity for drawdown
    mtm = []
    for day in days:
        real = start_eq + sum(o["pnl"] for o in trades if o["exit"] <= day)
        unreal = sum(((o["credit"] - o["ctc"].get(day, np.nan) - 4 * o["cpx"]) * 100 * o["n"])
                     for o in trades if o["entry"] <= day < o["exit"] and day in o["ctc"].index)
        mtm.append(real + unreal)
    mtm = pd.Series(mtm, days)
    return t, mtm


def main():
    cx = con()
    h = m.alpaca_headers()
    cands = []
    for tk in ("SPY", "QQQ"):
        c = build(tk, cx, h)
        print(tk, len(c), "condor candidates", flush=True)
        cands += c
    rows, allt = [], []
    for start_eq in (10_000, 20_000):
        for scope in ("SPY", "QQQ", "SPY+QQQ"):
            cs = [c for c in cands if c["ticker"] in scope.split("+")]
            for mode in ("tasty", "tasty_2x", "expiry"):
                for filt in ("all", "ivr30"):
                    for cpx in (0.03, 0.06):
                        for wname, d0, d1 in WINDOWS:
                            t, mtm = simulate(cs, mode, filt, cpx, start_eq, d0, d1)
                            r = dict(start=start_eq, scope=scope, mode=mode, filt=filt, cost=cpx, window=wname,
                                     trades=len(t))
                            if len(t):
                                r.update(win=(t.pnl > 0).mean(), pnl=t.pnl.sum(), ret=t.pnl.sum() / start_eq,
                                         max_dd=(mtm / mtm.cummax() - 1).min(), worst=t.pnl.min(),
                                         avg_credit=t.credit.mean(), exits=t.why.value_counts().to_dict())
                                allt.append(t.drop(columns=["ctc"]).assign(start=start_eq, scope=scope, mode=mode,
                                                                           filt=filt, cost=cpx, window=wname))
                            rows.append(r)
        print("done", start_eq, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("results/iron_condor_summary.csv", index=False)
    pd.concat(allt).to_csv("results/iron_condor_trades.csv", index=False)
    print(res[(res.cost == 0.03) & (res.scope == "SPY+QQQ")].drop(columns=["exits"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
