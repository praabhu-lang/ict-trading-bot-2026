"""The video fade signal traded as a ~14-day $2 / $3 debit spread on SPY and QQQ (instead of a same-day option).

Signal  research/vix_switch_straddle_backtest.py day_signals, fade stream only (Layers 1-3 on the nearest-expiry chain,
        as in the video).  Upside exhaustion -> put debit spread, downside -> call debit spread.
        spec = the video's settings (tier 0.6, R2 2x);  best = the only profitable corner of the 0DTE sweep (0.3, 1.5x).
Trade   expiry = listed expiry closest to 14 calendar days (>= 7).  Long the ATM strike, short the strike $W further
        OTM (W = 2 or 3).  Entry at the next bar's open.
Marks   14-day contracts print only every few bars and the two legs print at different moments, so raw last prints
        make a $1 spread jump +-50%.  Instead one implied vol is solved from the latest trade print of either leg
        (spot and time at the print) and both legs are repriced with it at the current spot and time (Black-Scholes,
        r=0, no skew across the $2-3 width).
        Fills pay a fixed half-spread per leg (c = $0.02 base, $0.05 stress) + $0.02/contract/leg fees.
Exits   stop: spread mark <= 70% of the debit; trail: after +25%, exit below entry + 50% of the peak gain;
        hold intraday (flat 15:45) or swing (up to 5 sessions, flat 15:45 on the 5th; never past expiry).
Leg-out (user idea, Dec 19): when the spread is losing (mark <= 85% of debit) and a VRZ sweep-and-reject fires in
        the trade's direction (bear trigger for a put spread, bull for a call spread; 30-min zones, 5-min trigger),
        buy back the short leg and keep the long alone for the retracement: long stop = 70% of its mark at the
        leg-out, same +25% / 50% trail on the long, same hold end.
Sizing  risk 2.5% of equity, notional = risk / 30%, spreads = floor(notional / (debit x 100)), < 1 -> skip.
        Max 2 open, one per ticker.  $10k compounding.  Jun 4 2026 -> last session.  flip = placebo (same signal,
        opposite direction).
"""
import sqlite3
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, "research")
sys.path.insert(0, "src")
import vix_switch_straddle_backtest as b  # noqa: E402
import market_db as m  # noqa: E402
from tamil_video_combos_backtest import vrz_triggers  # noqa: E402

TICKERS = ["SPY", "QQQ"]
SPEC = b.P(stream="fade")
BEST = b.P(stream="fade", tier=0.3, mult=(1.5, 1.25, 1.2, 0.8, 0.5, 0.3))
YEAR = 365 * 24 * 3600.0
FEE = 0.02
_cache = {}


def bs(spot, k, iv, t, call):
    sd = iv * np.sqrt(t)
    d1 = (np.log(spot / k) + 0.5 * sd * sd) / sd
    c = spot * ndtr(d1) - k * ndtr(d1 - sd)
    return np.where(call, c, c - spot + k)


def ivol(price, spot, k, t, call):
    lo, hi = np.full(len(price), 0.01), np.full(len(price), 3.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        above = bs(spot, k, mid, t, call) > price
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    iv = (lo + hi) / 2
    intr = np.where(call, np.maximum(spot - k, 0), np.maximum(k - spot, 0))
    return np.where((price > intr + 0.005) & (iv < 2.95) & (iv > 0.011), iv, np.nan)


def occ(t, exp, cp, k):
    return f"{t}{exp:%y%m%d}{cp}{int(round(k * 1000)):08d}"


def prints(sym, d0, d1):
    key = (sym, d0, d1)
    if key not in _cache:
        df = m.option_bars(sym, pd.Timestamp(d0, tz=b.ET), pd.Timestamp(d1, tz=b.ET) + timedelta(hours=23))
        s = df["c"].copy() if not df.empty else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz=b.ET))
        s.index = s.index + timedelta(minutes=5)              # known when the bar closes
        _cache[key] = s
    return _cache[key]


def pick(t, day, spot, width, right):
    lst = m.listings(t)
    exps = [e for e in lst if (e - day).days >= 7]
    if not exps:
        return None
    exp = min(exps, key=lambda e: abs((e - day).days - 14))
    ks = lst[exp]
    kl = float(ks[np.abs(ks - spot).argmin()])
    ksh = kl - width if right == "P" else kl + width
    return (exp, kl, ksh) if np.isclose(ks, ksh).any() else None


class Path:
    """Underlying closes over the held sessions, keyed by bar END time; VRZ triggers by bar end."""

    def __init__(self, data, t, days):
        ts, spot, self.vrz = [], [], {}
        sess = sorted(data[t])
        for d in days:
            D = data[t][d]
            k = sess.index(d)
            prev = data[t][sess[k - 1]] if k > 0 else None
            trig = {i: dr for i, dr, _ in vrz_triggers(D, prev)}
            for j in range(78):
                te = pd.Timestamp.combine(d, b.GRID[j]).tz_localize(b.ET) + timedelta(minutes=5)
                ts.append(te)
                spot.append(D["u"][j, 3])
                if j in trig:
                    self.vrz[te] = trig[j]
        self.ts = pd.DatetimeIndex(ts)
        self.spot = pd.Series(spot, self.ts)


def leg_iv(sym, k, call, exp, path, d0, d1):
    """Implied vol of each trade print of one leg (spot and time at the print), indexed by print-known time."""
    p = prints(sym, d0, d1)
    if p.empty:
        return pd.Series(dtype=float)
    exp_t = pd.Timestamp.combine(exp, b.time(16)).tz_localize(b.ET)
    sp = path.spot.reindex(path.spot.index.union(p.index)).ffill().reindex(p.index)
    tt = ((exp_t - p.index).total_seconds() / YEAR).values
    return pd.Series(ivol(p.values, sp.values, k, tt, call), p.index).dropna()


def spread_marks(t, exp, right, kl, ksh, path, d0, d1):
    """Both legs marked with ONE implied vol: the latest print of either leg (no skew; $2-3 wide).
    Returns (long mark, short mark, age of the vol) per path time."""
    call = right == "C"
    iv = pd.concat([leg_iv(occ(t, exp, right, kl), kl, call, exp, path, d0, d1),
                    leg_iv(occ(t, exp, right, ksh), ksh, call, exp, path, d0, d1)]).sort_index()
    if iv.empty:
        return None
    iv = iv[~iv.index.duplicated(keep="last")]
    u = iv.index.union(path.ts)
    ivg = iv.reindex(u).ffill().reindex(path.ts)
    age = pd.Series(iv.index, iv.index).reindex(u).ffill().reindex(path.ts)
    exp_t = pd.Timestamp.combine(exp, b.time(16)).tz_localize(b.ET)
    tg = ((exp_t - path.ts).total_seconds() / YEAR).values
    lm = pd.Series(bs(path.spot.values, kl, ivg.values, tg, call), path.ts)
    sm = pd.Series(bs(path.spot.values, ksh, ivg.values, tg, call), path.ts)
    return lm, sm, age, ivg


def run(data, sig_p, hold, c, width, flip=False, legout=False):
    eq, trades = 10_000.0, []
    sess = {t: sorted(data[t]) for t in data}
    sigs = []
    for t in data:
        for day in sess[t]:
            for (i, right, st, inv) in b.day_signals(t, day, data[t][day], sig_p, "fade")[0]:
                sigs.append((day, i, t, ("C" if right == "P" else "P") if flip else right))
    sigs.sort(key=lambda x: (x[0], x[1], x[2]))
    busy = {}
    for day, i, t, right in sigs:
        if i + 1 >= 78:
            continue
        t_in = pd.Timestamp.combine(day, b.GRID[i + 1]).tz_localize(b.ET)          # next bar open = signal bar end
        if busy.get(t, t_in) > t_in or sum(v > t_in for v in busy.values()) >= 2:
            continue
        D = data[t][day]
        spot_in = D["u"][i + 1, 0]
        pk = pick(t, day, spot_in, width, right)
        if pk is None:
            continue
        exp, kl, ksh = pk
        k0 = sess[t].index(day)
        days = [d for d in sess[t][k0:k0 + (5 if hold == "swing" else 1)] if d <= exp]
        path = Path(data, t, days)
        call = right == "C"
        M = spread_marks(t, exp, right, kl, ksh, path, day, days[-1])
        if M is None:
            continue
        lm, sm, age, ivg = M
        if t_in not in lm.index or pd.isna(age[t_in]) or t_in - age[t_in] > timedelta(minutes=30):
            continue                                     # no print on either leg in the 30 min before entry
        exp_t = pd.Timestamp.combine(exp, b.time(16)).tz_localize(b.ET)
        tt = (exp_t - t_in).total_seconds() / YEAR
        l0 = float(bs(spot_in, kl, ivg[t_in], tt, call))
        s0 = float(bs(spot_in, ksh, ivg[t_in], tt, call))
        debit = (l0 + c) - (s0 - c)
        if debit <= 0.05 or debit >= width:
            continue
        n = int(np.floor(eq * b.P().risk_pct / b.P().stop_pct / (debit * 100)))
        if n < 1:
            continue
        mk = (lm - sm)[path.ts > t_in]
        peak, why, cash = debit, "end", None
        legged = False
        end_ts = pd.Timestamp.combine(days[-1], b.time(15, 45)).tz_localize(b.ET)
        exit_ts = end_ts
        for ts, v in mk.items():
            if np.isnan(v):
                continue
            last = ts >= end_ts
            if not legged:
                if legout and v <= debit * 0.85 and path.vrz.get(ts) == ("bear" if right == "P" else "bull") and not last:
                    legged = True
                    short_cost = sm[ts] + c                      # buy back the short, keep the long
                    lbase = lpeak = lm[ts]
                    continue
                stop = debit * 0.70
                if peak >= debit * 1.25:
                    stop = max(stop, debit + 0.5 * (peak - debit))
                if v <= stop or last:
                    why = "end" if v > stop else ("trail" if stop > debit * 0.70 else "stop")
                    cash = (lm[ts] - c) - (sm[ts] + c)
                    exit_ts = ts
                    break
                peak = max(peak, v)
            else:
                lv = lm[ts]
                stop = lbase * 0.70
                if lpeak >= lbase * 1.25:
                    stop = max(stop, lbase + 0.5 * (lpeak - lbase))
                if lv <= stop or last:
                    why = "legout_end" if lv > stop else ("legout_trail" if stop > lbase * 0.70 else "legout_stop")
                    cash = (lv - c) - short_cost
                    exit_ts = ts
                    break
                lpeak = max(lpeak, lv)
        if cash is None:
            continue
        pnl = (cash - debit) * 100 * n - FEE * 4 * n
        eq += pnl
        busy[t] = exit_ts
        trades.append(dict(day=day, sym=t, right=right, exp=exp, kl=kl, ks=ksh, n=n, debit=debit, cash=cash,
                           why=why, entry_t=t_in, exit_t=exit_ts, pnl=pnl, equity=eq, ret=(cash - debit) / debit,
                           move=path.spot.get(exit_ts, np.nan) - spot_in))
    return pd.DataFrame(trades)


def summarize(t):
    if t.empty:
        return dict(trades=0, end_eq=10_000.0, ret=0.0)
    eqc = pd.concat([pd.Series([10_000.0]), t.equity])
    return dict(trades=len(t), win=(t.pnl > 0).mean(), avg_ret=t.ret.mean(), med_ret=t.ret.median(),
                end_eq=t.equity.iloc[-1], ret=t.equity.iloc[-1] / 1e4 - 1, max_dd=(eqc / eqc.cummax() - 1).min(),
                **{f"{x.lower()}_pnl": t[t.sym == x].pnl.sum() for x in sorted(t.sym.unique())},
                **{f"{x.lower()}_n": int((t.sym == x).sum()) for x in sorted(t.sym.unique())},
                legouts=int(t.why.str.startswith("legout").sum()))


def main():
    """python research/tamil_video_spread14_backtest.py [GLD,USO] [suffix] [costs] [widths]
    e.g.  ... GLD gld 0.03,0.08 2,3,5"""
    tick = sys.argv[1].split(",") if len(sys.argv) > 1 else TICKERS
    suffix = f"_{sys.argv[2]}" if len(sys.argv) > 2 else ""
    costs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.02, 0.05]
    widths = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2, 3]
    con = sqlite3.connect(b.DB)
    data = {s: b.load(con, s) for s in tick}
    print({s: len(v) for s, v in data.items()}, flush=True)
    rows, allt = [], []
    for name, sp in (("spec", SPEC), ("best", BEST)):
        for hold in ("intraday", "swing"):
            for c in costs:
                for width in widths:
                    for legout in (False, True):
                        for flip in (False, True):
                            t = run(data, sp, hold, c, width, flip, legout)
                            r = dict(signal=name, hold=hold, cost=c, width=width, legout=legout, flip=flip,
                                     **summarize(t))
                            rows.append(r)
                            if not t.empty:
                                allt.append(t.assign(signal=name, hold=hold, cost=c, width=width, legout=legout,
                                                     flip=flip))
                            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                   if k in ("signal", "hold", "cost", "width", "legout", "flip", "trades", "win",
                                            "med_ret", "ret", "max_dd", "legouts")}, flush=True)
    pd.DataFrame(rows).to_csv(f"results/tamil_video_spread14{suffix}_summary.csv", index=False)
    if allt:
        pd.concat(allt).to_csv(f"results/tamil_video_spread14{suffix}_trades.csv", index=False)


if __name__ == "__main__":
    main()
