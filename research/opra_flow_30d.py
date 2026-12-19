"""OPRA multi-leg flow over the last 30 days (SPY, QQQ): does the classified package flow say anything?

collect: for each session, every SPY/QQQ option trade (+-20 strikes around the prior close, 0DTE + next expiry) from
  Alpaca -> packages (src/data/opra_flow.py) -> src/strategy/flow_filter.py.  Alpaca has no historical option quotes,
  so a proxy NBBO is used for side inference: bid = lowest / ask = highest of the contract's last 5 single-leg prints
  in the 2 minutes before the package (never after).  Slim rows -> scratch flow30.db (table pk); packages >= $25k also
  in full (flow_packages) for the dashboard preview.
analyze: coverage, then three tests against SPY/QQQ 5-minute bars (market DB):
  1. directional flow: signed premium of BULLISH/BEARISH packages in each 30-min bucket vs the NEXT 30-min return
     (and vs the same bucket's return: does flow just follow price?)
  2. morning flow 9:30-12:00 vs 12:00->close
  3. strike magnet: the 0DTE strike with the most package premium by 12:00 vs where price goes by the close

usage: python research/opra_flow_30d.py collect [days=30] | analyze
"""
from __future__ import annotations

import bisect
import json
import sqlite3
import sys
import time as _time
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import market_db as m  # noqa: E402
from src.core.clock import ET, is_trading_day, market_close_dt, market_open_dt  # noqa: E402
from src.data import opra_flow as flow  # noqa: E402
from src.strategy import flow_filter as ff  # noqa: E402

OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "/tmp/claude-1000/s/292091870844/scratchpad/flow30.db")
TICKERS = ("SPY", "QQQ")
LAST = date(2026, 12, 18)
SLIM = """CREATE TABLE IF NOT EXISTS pk (day TEXT, ticker TEXT, ts TEXT, structure TEXT, bias TEXT, conf TEXT,
  bucket TEXT, legs INTEGER, notional REAL, code TEXT, strikes TEXT);
CREATE TABLE IF NOT EXISTS done (day TEXT, ticker TEXT, trades INTEGER, PRIMARY KEY (day, ticker));"""


def proxy_book(trades: list[flow.OptionTrade], packages: list[ff.Package]) -> ff.QuoteBook:
    singles: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for t in trades:                                   # sorted by time
        if t.condition not in ff.MULTI_LEG_CODES:
            ts, px = singles[t.symbol]
            ts.append(t.timestamp)
            px.append(t.price)
    book = ff.QuoteBook()
    for p in packages:
        for lg in p.legs:
            ts, px = singles.get(lg.symbol, ([], []))
            i = bisect.bisect_left(ts, lg.timestamp)          # strictly before the package
            j = bisect.bisect_left(ts, lg.timestamp - timedelta(minutes=2))
            recent = px[max(j, i - 5):i]
            if len(recent) >= 2 and max(recent) > min(recent):
                book.add(lg.contract_key, ff.Quote(lg.timestamp - timedelta(microseconds=1), min(recent),
                                                   max(recent)))
    return book


def collect(days: int = 30) -> None:
    con = sqlite3.connect(OUT)
    con.executescript(SLIM)
    ff.ensure_schema(con)
    http = requests.Session()
    src = flow.AlpacaOptionTrades(http, m.alpaca_headers())
    mdb = m.connect()
    d = LAST - timedelta(days=days)
    while d <= LAST:
        if not is_trading_day(d):
            d += timedelta(days=1)
            continue
        for tk in TICKERS:
            if con.execute("SELECT 1 FROM done WHERE day=? AND ticker=?", (d.isoformat(), tk)).fetchone():
                continue
            spot = mdb.execute("SELECT close FROM daily WHERE symbol=? AND date<? ORDER BY date DESC LIMIT 1",
                               (tk, d.isoformat())).fetchone()[0]
            t0 = _time.time()
            start, end = market_open_dt(d), market_close_dt(d) + timedelta(minutes=15)
            trades = sorted(src.option_trades(flow.contracts(tk, spot, d, 20, 2), start, end),
                            key=lambda t: t.ts_raw)
            pks = flow.group_packages(trades, tk, ff.MULTI_LEG_CODES)
            book = proxy_book(trades, pks)
            out = [ff.classify_package(p, book=book) for p in pks]
            out = [c for c in out if c.leg_count >= 2]
            con.executemany("INSERT INTO pk VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
                (d.isoformat(), tk, c.timestamp.isoformat(), c.structure_type.value, c.directional_bias.value,
                 c.side_confidence.value, c.bucket, c.leg_count, c.total_notional, ",".join(sorted(c.opra_codes)),
                 json.dumps([[a.leg.strike, a.leg.right, a.leg.expiry.isoformat(), a.leg.size * a.leg.price * 100]
                             for a in c.legs]))
                for c in out])
            ff.save_packages(con, [c for c in out if c.total_notional >= 25_000])
            con.execute("INSERT INTO done VALUES (?,?,?)", (d.isoformat(), tk, len(trades)))
            con.commit()
            print(f"{d} {tk}: {len(trades):,} trades, {len(out):,} multi-leg packages, {_time.time() - t0:.0f}s",
                  flush=True)
        d += timedelta(days=1)


def bars(tk: str) -> pd.Series:
    df = pd.read_sql("SELECT ts, close FROM bars_5m WHERE symbol=? AND ts>=?", m.connect(),
                     params=(tk, int(datetime(2026, 11, 1).timestamp())))
    idx = pd.to_datetime(df.ts, unit="s", utc=True).dt.tz_convert(ET)
    return pd.Series(df.close.values, index=pd.DatetimeIndex(idx)).sort_index()


def px_at(s: pd.Series, when: datetime) -> float | None:
    """Close of the last 5-min bar that ENDED at or before `when`."""
    sub = s[s.index <= when - timedelta(minutes=5)]
    return float(sub.iloc[-1]) if len(sub) else None


def analyze() -> None:
    con = sqlite3.connect(OUT)
    pk = pd.read_sql("SELECT * FROM pk", con)
    pk["t"] = pd.to_datetime(pk.ts, utc=True).dt.tz_convert(ET)
    print(f"sessions: {pk.day.nunique()}  ({pk.day.min()} .. {pk.day.max()})")
    for floor in (0, 25_000):
        x = pk[pk.notional >= floor]
        print(f"\npackages >= ${floor:,}: {len(x):,} ({len(x) / pk.day.nunique() / 2:,.0f} per ticker-day); side known "
              f"(HIGH/MEDIUM) {x.conf.isin(['HIGH', 'MEDIUM']).mean():.0%}; directional bias "
              f"{x.bias.isin(['BULLISH', 'BEARISH']).mean():.0%}")
    print("\nstructure mix (>= $25k, share of premium):")
    big = pk[pk.notional >= 25_000]
    print((big.groupby("structure").notional.sum() / big.notional.sum()).sort_values(ascending=False)
          .head(10).map("{:.0%}".format).to_string())

    rows, morning, magnet = [], [], []
    for tk in TICKERS:
        s = bars(tk)
        for day, g in pk[pk.ticker == tk].groupby("day"):
            d = date.fromisoformat(day)
            o, c = market_open_dt(d), market_close_dt(d)
            sign = g.bias.map({"BULLISH": 1, "BEARISH": -1}).fillna(0)
            for floor in (0, 25_000):
                gg = g[g.notional >= floor]
                sg = (gg.notional * sign[gg.index])
                t = o
                while t + timedelta(minutes=60) <= c:
                    w = (gg.t >= t) & (gg.t < t + timedelta(minutes=30))
                    p0, p1, p2 = px_at(s, t), px_at(s, t + timedelta(minutes=30)), px_at(s, t + timedelta(minutes=60))
                    if p0 and p1 and p2:
                        rows.append({"tk": tk, "day": day, "floor": floor, "t": t, "flow": sg[w].sum(),
                                     "gross": gg.notional[w].sum(), "same": p1 / p0 - 1, "next": p2 / p1 - 1})
                    t += timedelta(minutes=30)
                noon = datetime.combine(d, time(12), tzinfo=ET)
                p12, pc = px_at(s, noon), px_at(s, c)
                am = gg.t < noon
                if p12 and pc:
                    morning.append({"tk": tk, "day": day, "floor": floor, "flow": sg[am].sum(),
                                    "gross": gg.notional[am].sum(), "pm": pc / p12 - 1,
                                    "am": p12 / px_at(s, o + timedelta(minutes=5)) - 1})
            # magnet: 0DTE strike with the most package premium (>= $25k packages) before noon
            noon = datetime.combine(d, time(12), tzinfo=ET)
            p12, pc = px_at(s, noon), px_at(s, c)
            prem: dict[float, float] = defaultdict(float)
            for legs in g[(g.notional >= 25_000) & (g.t < noon)].strikes:
                for k, _, exp, n in json.loads(legs):
                    if exp == day:
                        prem[k] += n
            if prem and p12 and pc:
                k = max(prem, key=prem.get)
                magnet.append({"tk": tk, "day": day, "K": k, "p12": p12, "close": pc,
                               "toward": np.sign(pc - p12) == np.sign(k - p12) if abs(k - p12) >= 1 else None,
                               "closer": abs(pc - k) < abs(p12 - k), "dist12": abs(p12 - k), "distc": abs(pc - k)})

    r = pd.DataFrame(rows)
    print("\n1. 30-min directional flow (signed premium of BULLISH/BEARISH packages) vs returns")
    for (floor, tk), x in r.groupby(["floor", "tk"]):
        x = x[x.flow != 0]
        hit = (np.sign(x.flow) == np.sign(x.next)).mean()
        print(f"   >= ${floor:>6,} {tk}: n={len(x):3}  next-30m hit {hit:.0%}  corr(flow,next) "
              f"{x.flow.corr(x.next):+.2f}  corr(flow,same 30m) {x.flow.corr(x.same):+.2f}  "
              f"next-30m ret when flow>0 {x.next[x.flow > 0].mean() * 1e4:+.1f}bp / <0 {x.next[x.flow < 0].mean() * 1e4:+.1f}bp")
    mo = pd.DataFrame(morning)
    print("\n2. morning flow (9:30-12:00) vs 12:00 -> close")
    for (floor, tk), x in mo.groupby(["floor", "tk"]):
        x = x[x.flow != 0]
        print(f"   >= ${floor:>6,} {tk}: days={len(x)}  hit {(np.sign(x.flow) == np.sign(x.pm)).mean():.0%}  "
              f"corr {x.flow.corr(x.pm):+.2f}  (flow vs the morning's own move: hit "
              f"{(np.sign(x.flow) == np.sign(x.am)).mean():.0%})")
    mg = pd.DataFrame(magnet)
    print("\n3. strike magnet: top 0DTE package strike by noon")
    for tk, x in mg.groupby("tk"):
        t = x.toward.dropna().astype(bool)
        print(f"   {tk}: days={len(x)}  price moved toward it {t.mean():.0%} (n={len(t)})  closed nearer than at noon "
              f"{x.closer.mean():.0%}  median distance noon ${x.dist12.median():.2f} -> close ${x.distc.median():.2f}")
    r.to_csv(ROOT / "results/opra_flow_30d_buckets.csv", index=False)
    mo.to_csv(ROOT / "results/opra_flow_30d_morning.csv", index=False)
    mg.to_csv(ROOT / "results/opra_flow_30d_magnet.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    else:
        analyze()
