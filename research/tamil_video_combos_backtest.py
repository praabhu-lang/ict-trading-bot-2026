"""The video fade combined with GEX and with VRZ zones (30-min zones -> 5-min trigger), SPY + QQQ 0DTE, Jun 4 2026 on.

Same option engine, sizing (2.5% risk / 30% stop), +25% -> 50% trail, 15:45 flat, costs as
research/vix_switch_straddle_backtest.py.  Every variant also runs flipped (same signal, opposite option) as a placebo.

GEX   pre-open proxy levels per day (results/averaging_ladder_gex_levels.csv, built by src/backtest/gex_history.py
      before the open, no look-ahead): net GEX sign, gamma flip, put wall, call wall.
VRZ   the bot's zone rule (src/strategy/vrz.py) on 30-minute bars: supply = [body low, high] of the 30-min candle that
      made the prior session's high and of today's first 30-min candle (known at 10:00); demand mirrored; min width
      0.25 x the prior session's mean 30-min range.  A zone dies when a CLOSED 30-min bar closes through its far edge.
      Trigger on a closed 5-min bar: bear = high into a live supply zone, close below it, red bar -> buy ATM put;
      bull mirrored -> buy ATM call.  Structural stop = underlying closes back beyond the zone's far edge.

Variants
  video            the video fade (spec default: tier 0.6, R2 2.0x, meet 3%)
  video_best       the one corner of the 80-setting sweep that made money (tier 0.3, R2 1.5x, meet 3%)
  video+gexpos     video fade only on positive-GEX days (dealers long gamma -> mean reversion)
  video+walls      put fade only when spot is at/above the call wall (within 0.15 x ADR), call fade at the put wall
  video+vrz        video fade only if a same-direction VRZ 30m->5m trigger fired in the last 3 bars
  gex_switch       positive GEX -> video fade, negative GEX -> video momentum stream (GEX replaces VIX)
  vrz              VRZ 30m->5m alone
  vrz+gexpos       VRZ only on positive-GEX days
  vrz+exh          VRZ only when the video's Layer-2 exhaustion is on (move >= 0.3 x ADR from the 09:35 strike)
  vrz+walls        VRZ bear only at/above the call wall, bull only at/below the put wall
"""
import sqlite3
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, "research")
import vix_switch_straddle_backtest as b  # noqa: E402

GEX = pd.read_csv("results/averaging_ladder_gex_levels.csv")
GEX["date"] = pd.to_datetime(GEX.date).dt.date
GEX = GEX.set_index(["sym", "date"])
BASE = b.P(stream="fade")
BEST = b.P(stream="fade", tier=0.3, mult=(1.5, 1.25, 1.2, 0.8, 0.5, 0.3))


def gex(sym, day):
    try:
        return GEX.loc[(sym, day)]
    except KeyError:
        return None


def to30(u):
    """78 x 5-min (o,h,l,c) -> 13 x 30-min; row j covers 5-min bars 6j..6j+5, closes at bar 6j+5."""
    x = u.reshape(13, 6, 4)
    return np.column_stack([x[:, 0, 0], x[:, :, 1].max(1), x[:, :, 2].min(1), x[:, -1, 3]])


def zone(kind, bar, width):
    o, h, l, c = bar
    if kind == "supply":
        lo, hi = min(o, c), h
        lo = min(lo, hi - width)
    else:
        lo, hi = l, max(o, c)
        hi = max(hi, lo + width)
    return lo, hi


def vrz_triggers(D, prev):
    """[(5-min bar idx, 'bull'|'bear', far_edge)] for one ticker-day."""
    if prev is None:
        return []
    p30, t30 = to30(prev["u"]), to30(D["u"])
    width = 0.25 * float(np.mean(p30[:, 1] - p30[:, 2]))
    zones = []   # [kind, lo, hi, live_from_5m_bar, alive]
    zones.append(["supply", *zone("supply", p30[p30[:, 1].argmax()], width), 0, True])
    zones.append(["demand", *zone("demand", p30[p30[:, 2].argmin()], width), 0, True])
    zones.append(["supply", *zone("supply", t30[0], width), 6, True])      # today's first 30 min, usable from 10:00
    zones.append(["demand", *zone("demand", t30[0], width), 6, True])
    U, out = D["u"], []
    for i in range(1, 78):
        if i % 6 == 0:                                   # a 30-min bar just closed (ended at bar i's start)
            c30 = t30[i // 6 - 1, 3]
            for z in zones:
                if i > z[3]:
                    if z[0] == "supply" and c30 > z[2]:
                        z[4] = False
                    if z[0] == "demand" and c30 < z[1]:
                        z[4] = False
        o, h, l, c = U[i]
        bear = [z for z in zones if z[4] and z[0] == "supply" and i >= z[3] and h >= z[1] and c < z[1] and c < o]
        bull = [z for z in zones if z[4] and z[0] == "demand" and i >= z[3] and l <= z[2] and c > z[2] and c > o]
        if bear and not bull:
            out.append((i, "bear", max(z[2] for z in bear)))
        if bull and not bear:
            out.append((i, "bull", min(z[1] for z in bull)))
    return out


def in_window(i):
    return b.time(9, 35) <= b.GRID[i] < b.time(15, 0)


def make(variant, data):
    prevs = {s: dict(zip(sorted(data[s])[1:], sorted(data[s])[:-1])) for s in data}

    def vrz_sigs(s, day, D):
        prev = data[s].get(prevs[s].get(day))
        return [(i, "P" if d == "bear" else "C", "vrz", {"und_stop": edge}) for i, d, edge in vrz_triggers(D, prev)
                if in_window(i)]

    def exh_bars(s, day, D, tier=0.3):
        K = float(round(D["u"][0, 3]))
        return {i for i in range(78) if abs(D["u"][i, 3] - K) >= tier * D["adr"]}

    def near_wall(s, day, D, i, right):
        g = gex(s, day)
        if g is None:
            return False
        spot, tol = D["u"][i, 3], 0.15 * D["adr"]
        if right == "P":                                  # fading up: at/above the call wall
            return not np.isnan(g.call_wall) and spot >= g.call_wall - tol
        return not np.isnan(g.put_wall) and spot <= g.put_wall + tol

    def pos_gex(s, day):
        g = gex(s, day)
        return g is not None and g.net_gex > 0

    def f(s, day, D, regime):
        if variant == "video":
            return b.day_signals(s, day, D, BASE, "fade")[0]
        if variant == "video_best":
            return b.day_signals(s, day, D, BEST, "fade")[0]
        if variant == "video+gexpos":
            return b.day_signals(s, day, D, BASE, "fade")[0] if pos_gex(s, day) else []
        if variant == "video_best+gexpos":
            return b.day_signals(s, day, D, BEST, "fade")[0] if pos_gex(s, day) else []
        if variant in ("video+walls", "video_best+walls"):
            p = BASE if variant == "video+walls" else BEST
            return [x for x in b.day_signals(s, day, D, p, "fade")[0] if near_wall(s, day, D, x[0], x[1])]
        if variant in ("video+vrz", "video_best+vrz"):
            p = BASE if variant == "video+vrz" else BEST
            v = vrz_sigs(s, day, D)
            return [x for x in b.day_signals(s, day, D, p, "fade")[0]
                    if any(r == x[1] and x[0] - 3 <= j <= x[0] for j, r, _, _ in v)]
        if variant == "gex_switch":
            g = gex(s, day)
            if g is None:
                return []
            return b.day_signals(s, day, D, BASE, "fade" if g.net_gex > 0 else "momentum")[0]
        if variant == "vrz":
            return vrz_sigs(s, day, D)
        if variant == "vrz+gexpos":
            return vrz_sigs(s, day, D) if pos_gex(s, day) else []
        if variant == "vrz+gexneg":
            g = gex(s, day)
            return vrz_sigs(s, day, D) if g is not None and g.net_gex < 0 else []
        if variant == "vrz+exh":
            e = exh_bars(s, day, D)
            return [x for x in vrz_sigs(s, day, D) if x[0] in e]
        if variant == "vrz+walls":
            return [x for x in vrz_sigs(s, day, D) if near_wall(s, day, D, x[0], x[1])]
        raise ValueError(variant)
    return f


VARIANTS = ["video", "video_best", "video+gexpos", "video_best+gexpos", "video+walls", "video_best+walls",
            "video+vrz", "video_best+vrz", "gex_switch", "vrz", "vrz+gexpos", "vrz+gexneg", "vrz+exh", "vrz+walls"]


def main():
    con = sqlite3.connect(b.DB)
    data = {s: b.load(con, s) for s in ("SPY", "QQQ")}
    vix = b.vix_table(con)
    rows, tr = [], []
    for v in VARIANTS:
        for flip in (False, True):
            p = replace(BASE, flip=flip)
            t, sk = b.simulate(data, vix, p, sigfun=make(v, data))
            r = b.stats(t, v)
            r.update(flip=flip, skips=len(sk))
            if not t.empty:
                r["spy_pnl"], r["qqq_pnl"] = t[t.sym == "SPY"].pnl.sum(), t[t.sym == "QQQ"].pnl.sum()
                d = pd.to_datetime(t.day)
                r["pnl_jun_aug"] = t[d < "2026-09-01"].pnl.sum()
                r["pnl_sep_oct"] = t[(d >= "2026-09-01") & (d < "2026-11-01")].pnl.sum()
                r["pnl_nov_dec"] = t[d >= "2026-11-01"].pnl.sum()
                tr.append(t.drop(columns=["inv"]).assign(variant=v, flip=flip))
            rows.append(r)
            print(v, flip, r.get("trades"), round(r.get("ret", 0), 3), flush=True)
    pd.DataFrame(rows).to_csv("results/tamil_video_combos_summary.csv", index=False)
    pd.concat(tr).to_csv("results/tamil_video_combos_trades.csv", index=False)


if __name__ == "__main__":
    main()
