"""Strategy sleeves (src/strategy/sleeves.py): each Alpaca strategy trades its own $10k."""
from datetime import date

from src.strategy import sleeves as sl


def tr(notes, pnl=None, status="CLOSED", underlying="SPY", d="2026-12-22", closed="2026-12-22T20:00:00+00:00"):
    return {"notes": notes, "realized_pnl": pnl, "status": status, "underlying": underlying, "trade_date": d,
            "closed_at": closed if status == "CLOSED" else None, "opened_at": f"{d}T15:00:00+00:00"}


def test_sleeve_of_by_notes_prefix():
    assert sl.sleeve_of(tr("first_candle|delta 0.3")) == sl.FC
    assert sl.sleeve_of(tr("gex_idea|x", underlying="QQQ")) == sl.GEX_INDEX
    assert sl.sleeve_of(tr("gex_idea|x", underlying="NVDA")) == sl.GEX_STOCK
    assert sl.sleeve_of(tr("cspread|long=X")) == sl.CS and sl.sleeve_of(tr("cs_assign|from=1")) == sl.CS
    assert sl.sleeve_of(tr("vp_sweep|side=long")) == sl.VPS and sl.sleeve_of(tr("top20|book=base")) == sl.TOP20
    assert sl.sleeve_of(tr("imported|manual")) is None and sl.sleeve_of(tr("debate|x")) is None


def test_equity_counts_only_its_own_closed_trades_since_the_start():
    trades = [tr("vp_sweep|a", 150), tr("vp_sweep|b", -50), tr("vp_sweep|c", None, status="OPEN"),
              tr("vp_sweep|old", -999, d="2026-12-18"), tr("top20|x", -400)]
    assert sl.equity(trades, sl.VPS, 10_000, "2026-12-21") == 10_100
    assert sl.equity(trades, sl.TOP20, 10_000, "2026-12-21") == 9_600
    assert sl.equity(trades, sl.FC, 10_000, "2026-12-21") == 10_000
    assert sl.equity([tr("top20|x", -20_000)], sl.TOP20, 10_000, "2026-12-21") == 0.0


def test_contracts_fit_the_budget():
    assert sl.contracts(300, 145) == 2 and sl.contracts(300, 301) == 0 and sl.contracts(300, 0) == 0
    assert sl.contracts(1000, 100, cap=3) == 3


def test_summary_return_drawdown_and_today():
    trades = [tr("cspread|a", 300, closed="2026-12-22T20:00:00+00:00"),
              tr("cspread|b", -600, closed="2026-12-23T20:00:00+00:00", d="2026-12-23"),
              tr("cspread|c", 100, closed="2026-12-23T21:00:00+00:00", d="2026-12-23"),
              tr("cspread|d", None, status="OPEN", d="2026-12-23")]
    row = next(r for r in sl.summary(trades, 10_000, "2026-12-21", date(2026, 12, 23)) if r.key == sl.CS)
    assert row.pnl == -200 and row.equity == 9_800 and row.return_pct == -2.0
    assert row.trades == 3 and row.wins == 2 and row.open == 1 and row.today_pnl == -500
    assert row.max_drawdown_pct == round(100 * -600 / 10_300, 2)
    assert [r.key for r in sl.summary([], 10_000, "2026-12-21", date(2026, 12, 23))] == list(sl.ORDER)
