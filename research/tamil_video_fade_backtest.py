"""The video strategy alone (Option Tamil Trader 3-layer fade), no VIX switch, no momentum stream.
SPY + QQQ 0DTE, Jun 4 2026 -> last session, $10k compounding; engine = vix_switch_straddle_backtest.py.
Sweep: exhaustion tier x level base x R2 multiple x CE/PE meet tolerance x entry strike, each with a flipped placebo."""
import itertools
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, "research")
import vix_switch_straddle_backtest as b  # noqa: E402


def main():
    con = sqlite3.connect(b.DB)
    data = {s: b.load(con, s) for s in ("SPY", "QQQ")}
    vix = b.vix_table(con)
    rows, tr = [], []
    for tier, lv, r2, tol, ek, flip in itertools.product(
            (0.3, 0.4, 0.5, 0.6, 0.8), ("anchor", "meet"), (1.5, 2.0), (0.03, 0.10), ("atm", "anchor"), (False, True)):
        mult = (r2, (1 + r2) / 2, 1.2, 0.8, 0.5, 0.3)
        p = b.P(stream="fade", tier=tier, levels=lv, mult=mult, meet_tol=tol, entry_strike=ek, flip=flip)
        t, sk = b.simulate(data, vix, p)
        r = b.stats(t, "")
        r.update(tier=tier, levels=lv, R2=r2, meet_tol=tol, entry=ek, flip=flip, skips=len(sk))
        if not t.empty:
            r["spy_pnl"], r["qqq_pnl"] = t[t.sym == "SPY"].pnl.sum(), t[t.sym == "QQQ"].pnl.sum()
            tr.append(t.drop(columns=["inv"]).assign(tier=tier, levels=lv, R2=r2, meet_tol=tol, entry_k=ek, flip=flip))
        rows.append(r)
        print({k: v for k, v in r.items() if k in ("tier", "levels", "R2", "meet_tol", "entry", "flip", "trades", "ret")},
              flush=True)
    pd.DataFrame(rows).to_csv("results/tamil_video_fade_summary.csv", index=False)
    pd.concat(tr).to_csv("results/tamil_video_fade_trades.csv", index=False)


if __name__ == "__main__":
    main()
