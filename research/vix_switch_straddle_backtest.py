"""Dual-regime VIX-switched 0DTE strategy (3-layer straddle/ITM-exhaustion fade + momentum breakout), SPY & QQQ.

Adapted from the NIFTY "OPTION TAMIL TRADER" idea to our data (data/marketdb, Alpaca 5-min option trade bars,
$1 strikes +-12 around the open, 0DTE only).  Window: Jun 4 2026 -> last stored session, one $10k account,
compounding, SPY + QQQ share the account (max 2 open positions in total).

Layer 1  anchor at the 09:30 bar close (= 09:35 ET): K_atm = nearest $1 strike, synth = K + CE0 - PE0,
         straddle = CE0 + PE0, R1/R2/S1/S2 = synth +- 0.5/1.0 x straddle.  Bias: spot > synth bullish.
Layer 2  CE(K_atm)/PE(K_atm) meet within 3% -> dominant leg = the larger one.  K_opp = farthest opposite-side ITM
         strike the dominant ATM leg has crossed (CE(K_atm) >= PE(K_opp)).  itm_pts = |K_opp - K_atm| / 2
         (put-call parity: that crossing happens when spot ~ (K+K_opp)/2, so itm_pts ~ the move from K_atm).
         When the move runs past the stored strikes the crossing can't be seen; we then use |spot - K_atm|
         (logged as proxy).  EXHAUSTION when itm_pts >= tier x ADR14 (prior 14 sessions' mean high-low).
Layer 3  premium levels for the dominant/lagging leg = multiples of P0 (anchor: straddle/2, or meet: the
         premium where CE/PE met).  Fade entry: exhaustion (this bar or last 3) AND
           (a) dominant reached >= R2 in the last 3 bars, this bar closes lower, lagging >= S2 and closes higher, or
           (b) dominant closed >= R2 but fell back below within 2 closed bars (failed hold).
         Upside exhaustion -> buy ATM put, downside -> buy ATM call (ATM at the signal bar).
         DECAY_CHOP_LOCKOUT: lagging <= S2 while dominant >= mid_high and dominant made no new high for 3 bars
         -> no more fades in that ticker today.
Regime   VIX <= 20 -> fade stream, VIX > 20 -> momentum stream: dominant leg closes >= R2 for 2 bars, bias agrees,
         no reversal wick on the underlying (wick against the move <= 1/3 of the bar range) -> buy the ATM option
         in the direction of the move.  (The spec's bearish "PE >= prem_S2" is made symmetric: PE >= R2.)
         vix_anchor PREV_CLOSE = prior session's VIX close; OPEN_0935 = today's VIX open (daily open as proxy).
Sizing   risk = 2.5% x equity, max notional = risk / 30%, contracts = floor(max_notional / (fill x 100)),
         < 1 contract -> skip (INSUFFICIENT_RISK_BUDGET).
Exits    stop -30% of the debit; structural break (fade: dominant leg closes 5% above its pre-entry high;
         momentum: dominant closes < 90% of R2) -> next bar open; at +25% peak gain a trailing stop keeps 50% of
         peak gain; flat at 15:45.  Signals on closed bars, fills at the next bar's open.
Costs    half-spread max($0.01, 1%) per fill, $0.02/contract fees per side.  Prices are trade prints (no bid/ask
         history); bars with no print carry the last close.
"""
from dataclasses import dataclass, replace
from datetime import time
import itertools
import sqlite3
import sys

import numpy as np
import pandas as pd

DB = "data/marketdb/market_data.db"
ET = "America/New_York"
START = pd.Timestamp("2026-06-04")
GRID = [time((570 + 5 * i) // 60, (570 + 5 * i) % 60) for i in range(78)]          # bar start times 09:30..15:55


@dataclass(frozen=True)
class P:
    stream: str = "switch"          # switch | fade | momentum | inverse
    vix_mode: str = "PREV_CLOSE"    # PREV_CLOSE | OPEN_0935
    vix_cut: float = 20.0
    tier: float = 0.6
    levels: str = "anchor"          # anchor | meet
    mult: tuple = (2.0, 1.5, 1.2, 0.8, 0.5, 0.3)   # R2, R1, mid_high, mid_low, S1, S2  (x P0)
    meet_tol: float = 0.03
    risk_pct: float = 0.025
    stop_pct: float = 0.30
    trail_on: float = 0.25
    trail_keep: float = 0.50
    max_open: int = 2
    max_trades_day: int = 2         # per ticker
    flip: bool = False              # placebo: same signals, opposite option
    entry_strike: str = "atm"       # atm = nearest strike at the signal | anchor = the 09:35 K_atm strike


def hs(p):
    return max(0.01, 0.01 * p)


FEE = 0.02


# ----------------------------------------------------------------------------------------------- data
def load(con, sym):
    a = int(START.tz_localize(ET).timestamp())
    u = pd.read_sql("SELECT ts, open, high, low, close FROM bars_5m WHERE symbol=? AND ts>=?", con, params=(sym, a))
    u["t"] = pd.to_datetime(u.ts, unit="s", utc=True).dt.tz_convert(ET)
    u = u[(u.t.dt.time >= time(9, 30)) & (u.t.dt.time < time(16, 0))]
    u["day"], u["tod"] = u.t.dt.date, u.t.dt.time
    o = pd.read_sql("SELECT c.cp, c.strike, c.expiry, o.ts, o.o, o.h, o.l, o.c FROM option_5m o "
                    "JOIN contracts c ON c.id=o.cid WHERE c.underlying=? AND c.expiry>=? AND o.ts>=?",
                    con, params=(sym, START.date().isoformat(), a))
    o["t"] = pd.to_datetime(o.ts, unit="s", utc=True).dt.tz_convert(ET)
    o["day"], o["tod"] = o.t.dt.date, o.t.dt.time
    o = o[o.expiry >= o.day.astype(str)]
    o = o[o.expiry == o.groupby("day").expiry.transform("min")]          # nearest expiry (0DTE where listed)
    d = pd.read_sql("SELECT date, high, low FROM daily WHERE symbol=? ORDER BY date", con, params=(sym,))
    d["adr"] = (d.high - d.low).rolling(14).mean().shift(1)
    adr = dict(zip(pd.to_datetime(d.date).dt.date, d.adr))
    days = {}
    for day, ug in u.groupby("day"):
        og = o[o.day == day]
        if og.empty or len(ug) < 70 or day not in adr:
            continue
        ug = ug.set_index("tod").reindex(GRID)
        if ug.close.isna().any():
            ug = ug.ffill()
        panel = {}
        for (cp, k), g in og.groupby(["cp", "strike"]):
            g = g.set_index("tod").reindex(GRID)
            c = g.c.ffill()
            panel[(cp, k)] = np.vstack([g.o.values, g.h.fillna(c).values, g.l.fillna(c).values, c.values])
        days[day] = dict(u=ug[["open", "high", "low", "close"]].values, opt=panel, adr=adr[day])
    return days


def vix_table(con):
    v = pd.read_sql("SELECT date, open, close FROM daily WHERE symbol='^VIX' ORDER BY date", con)
    v["prev"] = v.close.shift(1)
    v["date"] = pd.to_datetime(v.date).dt.date
    return v.set_index("date")


# --------------------------------------------------------------------------------------------- signals
def day_signals(sym, day, D, p, regime):
    """Walk one ticker-day bar by bar; returns entry signals [(bar_idx, right, stream, invalidation)] + log."""
    U, opt = D["u"], D["opt"]
    i0 = 0                                                     # 09:30 bar, closes 09:35
    spot0 = U[i0, 3]
    both = [k for (cp, k) in opt if cp == "C" and ("P", k) in opt]
    if not both:
        return [], {"skip": "no_atm"}
    K = min(both, key=lambda k: abs(k - spot0))
    if ("C", K) not in opt or ("P", K) not in opt:
        return [], {"skip": "no_atm"}
    ce, pe = opt[("C", K)], opt[("P", K)]
    ce0, pe0 = ce[3, i0], pe[3, i0]
    if not (ce0 > 0 and pe0 > 0):
        return [], {"skip": "no_anchor_px"}
    synth, P0 = K + ce0 - pe0, (ce0 + pe0) / 2
    strikes = sorted({k for (_, k) in opt})
    log = {"meet": None, "exh": 0, "lockout": None, "proxy": 0}
    met, Pm, lock = False, None, False
    sigs, last_hi_bar, hist = [], {}, []
    for i in range(i0, 78):
        tod = GRID[i]
        c_, p_ = ce[3, i], pe[3, i]
        if np.isnan(c_) or np.isnan(p_):
            continue
        if not met:
            if abs(c_ - p_) / ((c_ + p_) / 2) <= p.meet_tol:
                met, Pm, log["meet"] = True, (c_ + p_) / 2, tod.strftime("%H:%M")
            else:
                continue
        base = P0 if p.levels == "anchor" else Pm
        R2, R1, MH, ML, S1, S2 = (m * base for m in p.mult)
        dom = "C" if c_ > p_ else "P"
        Dg, Lg = (ce, pe) if dom == "C" else (pe, ce)
        spot = U[i, 3]
        # Layer 2: K_opp crossing
        if dom == "C":
            opp = [k for k in strikes if k > K and ("P", k) in opt and opt[("P", k)][3, i] <= c_]
            kopp = max(opp) if opp else K
            edge = kopp >= strikes[-1]
        else:
            opp = [k for k in strikes if k < K and ("C", k) in opt and opt[("C", k)][3, i] <= p_]
            kopp = min(opp) if opp else K
            edge = kopp <= strikes[0]
        itm = abs(kopp - K) / 2
        if edge:
            itm, log["proxy"] = max(itm, abs(spot - K)), log["proxy"] + 1
        exh = itm >= p.tier * D["adr"]
        hist.append(dict(i=i, dom=dom, d=Dg[3, i], dh=Dg[1, i], l=Lg[3, i], exh=exh))
        log["exh"] += exh
        h = hist[-4:]
        # lockout: lagging decayed below S2 while dominant is capped above mid_high with no new high for 3 bars
        if len(hist) >= 4 and Lg[3, i] <= S2 and Dg[3, i] >= MH and max(x["dh"] for x in hist[-3:]) <= hist[-4]["dh"] \
                and all(x["dom"] == dom for x in hist[-4:]):
            if not lock:
                log["lockout"] = tod.strftime("%H:%M")
            lock = True
        if tod < time(9, 35) or tod >= time(15, 0) or len(h) < 3:      # signal bar must close 09:40..15:00
            continue
        same = all(x["dom"] == dom for x in h)
        if regime == "fade" and not lock and same and any(x["exh"] for x in h):
            a = (max(x["dh"] for x in h[-3:]) >= R2 and h[-1]["d"] < h[-2]["d"]
                 and h[-1]["l"] >= S2 and h[-1]["l"] > h[-2]["l"])
            b = h[-3]["d"] >= R2 and (h[-2]["d"] < R2 or h[-1]["d"] < R2)
            if a or b:
                right = "P" if dom == "C" else "C"
                sigs.append((i, right, "fade", dict(dom=dom, hi=max(x["dh"] for x in hist), K=K)))
        if regime == "momentum" and len(h) >= 2:
            up = dom == "C" and spot > synth
            dn = dom == "P" and spot < synth
            two = h[-1]["d"] >= R2 and h[-2]["d"] >= R2 and h[-1]["dom"] == h[-2]["dom"] == dom
            if two and (up or dn):
                ok = True
                for j in (i - 1, i):
                    o_, hi, lo, cl = U[j]
                    rng = max(hi - lo, 1e-9)
                    wick = (hi - cl) if up else (cl - lo)
                    ok &= wick <= rng / 3
                if ok:
                    sigs.append((i, "C" if up else "P", "momentum", dict(dom=dom, R2=R2, K=K)))
    return sigs, log


# ------------------------------------------------------------------------------------------- simulation
def simulate(data, vix, p, sigfun=None):
    """sigfun(sym, day, D, regime) -> [(bar, right, stream, inv)] replaces the video signals when given."""
    eq, trades, skips = 10_000.0, [], []
    days = sorted({d for s in data for d in data[s]})
    for day in days:
        if day not in vix.index:
            continue
        v = vix.loc[day, "prev" if p.vix_mode == "PREV_CLOSE" else "open"]
        low = v <= p.vix_cut
        regime = {"switch": "fade" if low else "momentum", "fade": "fade", "momentum": "momentum",
                  "inverse": "momentum" if low else "fade"}[p.stream]
        cand = []
        for s in data:
            if day in data[s]:
                sg = sigfun(s, day, data[s][day], regime) if sigfun else day_signals(s, day, data[s][day], p, regime)[0]
                cand += [(i, s, r, st, inv) for (i, r, st, inv) in sg]
        cand.sort(key=lambda x: (x[0], x[1]))
        open_pos, n_day = [], {}
        events = sorted(set(x[0] for x in cand))
        # bar-by-bar walk: exits first, then entries (fill at next bar open)
        for i in range(0, 78):
            for pos in list(open_pos):
                D = data[pos["sym"]][day]
                bar = D["opt"][(pos["right"], pos["k"])][:, i]
                if i < pos["fill_i"]:
                    continue
                o_, hi, lo, cl = bar
                o_ = cl if np.isnan(o_) else o_
                px, why = None, None
                if GRID[i] >= time(15, 45):
                    px, why = o_, "flat_1545"
                elif pos["inval_next"]:
                    px, why = o_, "structural"
                else:
                    stop = pos["entry"] * (1 - p.stop_pct)
                    if pos["peak"] >= pos["entry"] * (1 + p.trail_on):
                        stop = max(stop, pos["entry"] + p.trail_keep * (pos["peak"] - pos["entry"]))
                    if lo <= stop:
                        px, why = min(o_, stop), "trail" if stop > pos["entry"] * (1 - p.stop_pct) else "stop"
                if px is None:
                    pos["peak"] = max(pos["peak"], hi)
                    iv = pos["inv"]
                    if "und_stop" in iv:                      # underlying closed back through the zone
                        cu = D["u"][i, 3]
                        if (pos["right"] == "P" and cu > iv["und_stop"]) or (pos["right"] == "C" and cu < iv["und_stop"]):
                            pos["inval_next"] = True
                    else:
                        dg = D["opt"][(iv["dom"], iv["K"])][3, i]
                        if pos["stream"] == "fade" and dg > iv["hi"] * 1.05:
                            pos["inval_next"] = True
                        if pos["stream"] == "momentum" and dg < iv["R2"] * 0.90:
                            pos["inval_next"] = True
                    continue
                exitp = max(px - hs(px), 0.0)
                pnl = (exitp - pos["entry"]) * 100 * pos["n"] - FEE * 2 * pos["n"]
                eq += pnl
                trades.append(dict(pos, exit=exitp, why=why, pnl=pnl, exit_t=GRID[i].strftime("%H:%M"), equity=eq))
                open_pos.remove(pos)
            for (si, s, r, st, inv) in [c for c in cand if c[0] == i - 1]:
                if p.flip:
                    r = "C" if r == "P" else "P"
                if len(open_pos) >= p.max_open or n_day.get(s, 0) >= p.max_trades_day \
                        or any(x["sym"] == s for x in open_pos):
                    continue
                D = data[s][day]
                spot = D["u"][si, 3]
                k = float(round(spot)) if p.entry_strike == "atm" or "K" not in inv else inv["K"]
                if (r, k) not in D["opt"]:
                    continue
                ob = D["opt"][(r, k)]
                px = ob[0, i] if not np.isnan(ob[0, i]) else ob[3, i - 1]
                if not px or np.isnan(px) or px <= 0.05:
                    continue
                fill = px + hs(px)
                n = int(np.floor(eq * p.risk_pct / p.stop_pct / (fill * 100)))
                if n < 1:
                    skips.append(dict(day=day, sym=s, why="INSUFFICIENT_RISK_BUDGET", px=fill))
                    continue
                n_day[s] = n_day.get(s, 0) + 1
                open_pos.append(dict(day=day, sym=s, right=r, k=k, stream=st, vix=v, n=n, entry=fill,
                                     peak=fill, fill_i=i, entry_t=GRID[i].strftime("%H:%M"), inv=inv,
                                     inval_next=False))
        assert not open_pos, open_pos
    return pd.DataFrame(trades), pd.DataFrame(skips)


def stats(t, label):
    if t.empty:
        return dict(variant=label, trades=0, end_eq=10_000.0)
    eqc = pd.concat([pd.Series([10_000.0]), t.equity])
    dd = (eqc / eqc.cummax() - 1).min()
    return dict(variant=label, trades=len(t), win=(t.pnl > 0).mean(), avg_pnl=t.pnl.mean(),
                avg_ret=((t.exit - t.entry) / t.entry).mean(), pf=t.pnl[t.pnl > 0].sum() / max(-t.pnl[t.pnl < 0].sum(), 1e-9),
                end_eq=t.equity.iloc[-1], ret=t.equity.iloc[-1] / 1e4 - 1, max_dd=dd)


def main():
    con = sqlite3.connect(DB)
    data = {s: load(con, s) for s in ("SPY", "QQQ")}
    vix = vix_table(con)
    days = sorted({d for s in data for d in data[s]})
    print(f"sessions {days[0]} -> {days[-1]}: SPY {len(data['SPY'])}, QQQ {len(data['QQQ'])}", flush=True)
    rows, all_trades = [], []
    for stream, mode, tier, lv, flip in itertools.product(
            ("switch", "fade", "momentum", "inverse"), ("PREV_CLOSE", "OPEN_0935"), (0.6, 0.8, 1.0),
            ("anchor", "meet"), (False, True)):
        p = P(stream=stream, vix_mode=mode, tier=tier, levels=lv, flip=flip)
        t, sk = simulate(data, vix, p)
        lab = f"{stream}|{mode}|t{tier}|{lv}|{'FLIP' if flip else 'real'}"
        r = stats(t, lab)
        r.update(stream=stream, vix_mode=mode, tier=tier, levels=lv, flip=flip, skips=len(sk))
        if not t.empty:
            for st in ("fade", "momentum"):
                x = t[t.stream == st]
                r[f"{st}_n"], r[f"{st}_pnl"] = len(x), x.pnl.sum()
            t = t.assign(variant=lab)
            all_trades.append(t)
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("variant", "trades", "win", "avg_ret", "end_eq", "max_dd", "skips")}, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("results/vix_switch_straddle_summary.csv", index=False)
    if all_trades:
        tt = pd.concat(all_trades)
        tt.drop(columns=["inv"]).to_csv("results/vix_switch_straddle_trades.csv", index=False)
    # layer diagnostics on the default setup
    diag = []
    for s in data:
        for day, D in data[s].items():
            _, lg = day_signals(s, day, D, P(), "fade")
            diag.append(dict(sym=s, day=day, **lg))
    pd.DataFrame(diag).to_csv("results/vix_switch_straddle_daylog.csv", index=False)


if __name__ == "__main__":
    main()
