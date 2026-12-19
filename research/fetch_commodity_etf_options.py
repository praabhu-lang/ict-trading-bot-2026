"""Download 5-min bars for GLD / USO: the underlying, daily bars, and each session's nearest-expiry options
(+-12 listed strikes around the 09:30 open) into data/marketdb.  Jun 4 2026 -> last session."""
import sys
from datetime import date

import numpy as np

sys.path.insert(0, "src")
import market_db as m  # noqa: E402

TICKERS = sys.argv[1:] or ["GLD", "USO"]
START = date(2026, 6, 1)

m.update_daily(tuple(TICKERS) + ("^GVZ", "^OVX"), start="2025-01-01")
m.update_bars(tuple(TICKERS), start=START)
h, con = m.alpaca_headers(), m.connect()
for t in TICKERS:
    px = m.bars_5m(t, START, m._last_session())
    opens = px.groupby(px.index.date)["Open"].first()
    lst = m.listings(t)
    total = 0
    for d, o in opens.items():
        if d < date(2026, 6, 4):
            continue
        exp = min((e for e in lst if e >= d), default=None)
        if exp is None:
            continue
        ks = lst[exp]
        ks = ks[np.argsort(np.abs(ks - o))[:25]]
        syms = [f"{t}{exp:%y%m%d}{cp}{int(round(k * 1000)):08d}" for cp in "CP" for k in sorted(ks)]
        cids = m._cids(syms)
        q = f"SELECT COUNT(*) FROM option_days WHERE date=? AND cid IN ({','.join('?' * len(cids))})"
        if con.execute(q, [d.isoformat(), *cids.values()]).fetchone()[0] == len(syms):
            continue
        total += m.fetch_options(syms, d, d, h)
    print(f"{t}: {total:,} option bars", flush=True)
