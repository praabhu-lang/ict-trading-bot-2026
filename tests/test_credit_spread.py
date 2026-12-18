"""SPY 0DTE call credit spread (src/strategy/credit_spread.py) and its engine path on the paper broker."""
from dataclasses import replace
from datetime import timedelta

import pandas as pd
import pytest

from src.core.ledger import Ledger
from src.strategy import credit_spread as cs
from src.strategy.gex import GexResult
from src.strategy import gex_plan as gp
from tests.helpers import TODAY, make_chain
from tests.test_engine import S, at, make_engine


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(str(tmp_path / "ledger.db"))
    yield led
    led.close()


def prof(spot=100.1, cw=102.0, net=-1e6, d=TODAY):
    return gp.Profile("SPY", spot, d, 0, GexResult(net, "NEGATIVE" if net < 0 else "POSITIVE", cw, 98.0, 101.0),
                      {}, {}, {}, {}, 1.0, 0.6)


def test_signal_needs_negative_gamma_a_down_day_and_a_wall_above():
    now = at(10, 5)
    assert cs.signal(prof(), 101.0, now) == ""
    assert cs.signal(prof(net=1e6), 101.0, now) == "positive gamma"
    assert "below today's open" in cs.signal(prof(), 100.0, now)
    assert "call wall" in cs.signal(prof(cw=100.0), 101.0, now)
    assert "0DTE" in cs.signal(prof(d=TODAY + timedelta(days=1)), 101.0, now)
    assert cs.slot(at(10, 5)) == 10 and cs.slot(at(10, 20)) is None and cs.slot(at(15, 5)) is None


def test_pick_qty_credit_and_settlement():
    sp = cs.pick(make_chain(100.1), 102.0, 2.0, TODAY)
    assert (sp.short_k, sp.long_k) == (102.0, 104.0) and "C00102000" in sp.short and "C00104000" in sp.long
    assert cs.pick(make_chain(100.1), 104.0, 2.0, TODAY) is None          # 106 not listed
    assert cs.est_credit((0.60, 0.62), (0.20, 0.22)) == pytest.approx(0.36)
    assert cs.qty(10_000, 0.08, 2.0, 0.40, 10) == 5                        # $800 / $160
    assert cs.qty(10_000, 0.08, 2.0, 0.40, 3) == 3
    assert cs.settle_value(101.0, 102.0, 2.0) == 0.0 and cs.settle_value(105.0, 102.0, 2.0) == 2.0
    f = cs.parse(cs.notes(sp, "|long_px=0.2"))
    assert f["long"] == sp.long and f["short_k"] == 102.0 and f["width"] == 2.0 and f["exp"] == TODAY


def _setup(ledger, now=None):
    engine, broker, notifier = make_engine(ledger, now or at(10, 5), settings=S(cs_broker=True))
    chain = make_chain(100.1)
    sp = cs.pick(chain, 102.0, 2.0, TODAY)
    engine.market.option_quotes = {sp.short: (0.60, 0.62), sp.long: (0.20, 0.22)}
    broker.quotes.update(engine.market.option_quotes)
    bars = pd.DataFrame({"open": [101.0], "close": [100.1]}, index=[pd.Timestamp(at(9, 30))])
    results = [("SPY", {"profile": prof(), "mtf": {"today": bars}, "chain": chain})]
    engine.status = {"errors": []}
    return engine, broker, notifier, sp, results


def test_entry_buys_the_long_call_first_then_sells_the_short_and_books_one_row(ledger):
    engine, broker, notifier, sp, results = _setup(ledger)
    assert engine._cs_enter(results, at(10, 5)) is True
    legs = [(o["symbol"], o["side"]) for o in broker.submitted]
    assert legs[0] == (sp.long, "buy") and legs[-1] == (sp.short, "sell")
    t = ledger.open_trades()[0]
    assert t["symbol"] == sp.short and cs.is_cs(t) and t["qty"] == 4 and 0.3 < t["entry_price"] < 0.45
    assert broker.pos[sp.short].qty == -4 and broker.pos[sp.long].qty == 4
    assert any("call credit spread" in s for s in notifier.sent)
    assert engine._cs_enter(results, at(10, 6)) is False                  # this hour already checked
    assert engine._cs_enter(results, at(11, 5)) is False                  # one spread a day
    engine.reconcile()                                                     # both legs are the bot's: no alert
    assert not engine.status.get("unmanaged_positions") and ledger.open_trades()


def test_no_signal_is_logged_and_sends_nothing(ledger):
    engine, broker, _, _, results = _setup(ledger)
    results[0][1]["profile"] = prof(net=1e6)
    assert engine._cs_enter(results, at(10, 5)) is False
    assert not broker.submitted and ledger.get_kv("cs_log")[-1]["why"] == "positive gamma"


def test_short_leg_failure_sells_back_the_long_call(ledger, monkeypatch):
    engine, broker, _, sp, results = _setup(ledger)
    real = engine.execution.sell_option
    monkeypatch.setattr(engine.execution, "sell_option",
                        lambda sym, q, b, a, urgent: real(sym, 0, b, a, urgent) if sym == sp.short
                        else real(sym, q, b, a, urgent))
    assert engine._cs_enter(results, at(10, 5)) is False
    assert sp.long not in broker.pos and not ledger.open_trades()


def test_held_to_expiry_when_far_then_settled_next_day_from_the_close(ledger, monkeypatch):
    engine, broker, _, sp, results = _setup(ledger)
    engine._cs_enter(results, at(10, 5))
    t = ledger.open_trades()[0]
    monkeypatch.setattr(engine, "_spy_now", lambda now, br: 99.5)         # far below 102 - 1
    engine.manage_exits(at(15, 50))
    assert ledger.open_trades() and len(broker.submitted) == 2            # nothing sent
    broker.pos.clear()                                                    # both legs expired worthless overnight
    closes = pd.DataFrame({"close": [99.6]}, index=[pd.Timestamp(at(15, 55))])
    monkeypatch.setattr(engine.market, "bars", lambda sym, now, days=6: closes)
    engine.clock.now = lambda: at(10, 0) + timedelta(days=1)
    engine.reconcile()
    row = ledger.trade(t["id"])
    assert row["status"] == "CLOSED" and row["exit_price"] == 0.0
    assert row["realized_pnl"] == pytest.approx(row["entry_price"] * row["qty"] * 100)


def test_near_the_strike_at_the_flatten_time_it_buys_back_short_first(ledger, monkeypatch):
    engine, broker, _, sp, results = _setup(ledger)
    engine._cs_enter(results, at(10, 5))
    t = ledger.open_trades()[0]
    engine.market.option_quotes = {sp.short: (1.20, 1.24), sp.long: (0.30, 0.32)}
    broker.quotes.update(engine.market.option_quotes)
    monkeypatch.setattr(engine, "_spy_now", lambda now, br: 101.5)        # within $1 of 102
    engine.manage_exits(at(15, 50))
    closes = [o for o in broker.submitted[2:]]
    assert closes[0]["symbol"] == sp.short and closes[0]["side"] == "buy"
    assert closes[-1]["symbol"] == sp.long and closes[-1]["side"] == "sell"
    row = ledger.trade(t["id"])
    assert row["status"] == "CLOSED" and row["exit_reason"] == "NEAR_STRIKE_CLOSE"
    assert row["realized_pnl"] == pytest.approx((row["entry_price"] - row["exit_price"]) * row["qty"] * 100)
    assert row["realized_pnl"] < 0 and not broker.pos


def test_missing_long_leg_is_flagged_as_a_naked_short(ledger):
    engine, broker, _, sp, results = _setup(ledger)
    engine._cs_enter(results, at(10, 5))
    broker.pos.pop(sp.long)
    engine.reconcile()
    assert any("naked" in e for e in engine.status["errors"])
    assert ledger.open_trades()


def test_paper_only_and_off_switch(ledger):
    engine, broker, _, _, results = _setup(ledger)
    broker.is_paper = False
    assert engine._cs_enter(results, at(10, 5)) is False and not broker.submitted
    engine, broker, _, _, results = _setup(ledger)
    engine.s = replace(engine.s, cs_broker=False)
    engine.gex_ideas(at(10, 5), scan=True)
    assert not broker.submitted



# ---------------------------------------------------------------- late rule: 15:15 ATM / +3, 1 a day
from src.brokers.base import Position  # noqa: E402


def test_late_window_and_atm_pick():
    assert cs.late_slot(at(15, 15)) and cs.late_slot(at(15, 24)) and not cs.late_slot(at(15, 25))
    assert not cs.late_slot(at(15, 14))
    sp = cs.pick_atm(make_chain(100.1), 100.1, 3.0, TODAY)
    assert (sp.short_k, sp.long_k) == (100.0, 103.0)
    assert cs.pick_atm(make_chain(100.1), 104.0, 3.0, TODAY) is None     # 107 not listed


def _late(ledger, monkeypatch, spot=100.1):
    engine, broker, notifier = make_engine(ledger, at(15, 16), settings=S(cs_late=True))
    chain = make_chain(100.1)
    sp = cs.pick_atm(chain, spot, 3.0, TODAY)
    engine.market.option_quotes = {sp.short: (0.60, 0.62), sp.long: (0.10, 0.12)}
    broker.quotes.update(engine.market.option_quotes)
    monkeypatch.setattr(engine.market, "chain", lambda *a, **k: chain)
    monkeypatch.setattr(engine, "_spy_now", lambda now, br: spot)
    engine.status = {"errors": []}
    return engine, broker, notifier, sp


def test_late_entry_books_one_late_spread_a_day(ledger, monkeypatch):
    engine, broker, notifier, sp = _late(ledger, monkeypatch)
    assert engine.cs_late(at(15, 10)) is False and not broker.submitted    # before the window
    assert engine.cs_late(at(15, 16)) is True
    legs = [(o["symbol"], o["side"]) for o in broker.submitted]
    assert legs[0] == (sp.long, "buy") and legs[-1] == (sp.short, "sell")
    t = ledger.open_trades()[0]
    assert cs.is_late(t) and t["qty"] == 1 and cs.parse(t["notes"])["width"] == 3.0
    assert engine.cs_late(at(15, 18)) is False                            # one a day
    assert any("late call credit spread" in s for s in notifier.sent)


def test_late_buys_back_only_at_or_above_the_short_strike(ledger, monkeypatch):
    engine, broker, _, sp = _late(ledger, monkeypatch)
    engine.cs_late(at(15, 16))
    t = ledger.open_trades()[0]
    monkeypatch.setattr(engine, "_spy_now", lambda now, br: 99.9)        # below 100: left to expire
    engine.manage_exits(at(15, 46))
    assert ledger.open_trades() and len(broker.submitted) == 2
    monkeypatch.setattr(engine, "_spy_now", lambda now, br: 100.05)      # at/above 100 later on: bought back
    engine.manage_exits(at(15, 52))
    assert ledger.trade(t["id"])["exit_reason"] == "NEAR_STRIKE_CLOSE"
    assert broker.submitted[2]["symbol"] == sp.short and broker.submitted[2]["side"] == "buy"


def test_assignment_between_the_strikes_is_covered_at_the_next_open(ledger, monkeypatch):
    engine, broker, notifier, sp = _late(ledger, monkeypatch)
    engine.cs_late(at(15, 16))
    t = ledger.open_trades()[0]
    # overnight: SPY closed 101.0, between 100 and 103 -> short call assigned, long expired
    broker.pos.clear()
    broker.pos["SPY"] = Position("SPY", -100, 100.0, 101.0, 0.0, "stock")
    broker.quotes["SPY"] = (101.4, 101.5)
    closes = pd.DataFrame({"close": [101.0]}, index=[pd.Timestamp(at(15, 55))])
    monkeypatch.setattr(engine.market, "bars", lambda sym, now, days=6: closes)
    engine.clock.now = lambda: at(9, 31) + timedelta(days=1)
    engine.reconcile()                                                    # settles the spread, queues the cover
    row = ledger.trade(t["id"])
    assert row["status"] == "CLOSED" and row["exit_price"] == pytest.approx(1.0)
    assert ledger.get_kv("cs_assign_pending")[0]["qty"] == 100
    assert not engine.status.get("unmanaged_positions")                   # not flagged as an accidental short
    engine.reconcile()                                                    # next cycle: buys the 100 shares back
    assert "SPY" not in broker.pos and not ledger.get_kv("cs_assign_pending")
    cover = [x for x in ledger.trades() if (x["notes"] or "").startswith(cs.ASSIGN_TAG)][0]
    assert cover["status"] == "CLOSED" and cover["qty"] == 100
    assert cover["realized_pnl"] == pytest.approx((101.0 - 101.5) * 100)   # short at the close, covered at the ask
    assert any("assigned SPY" in s for s in notifier.sent)


def test_late_rule_paper_only_and_off_switch(ledger, monkeypatch):
    engine, broker, _, _ = _late(ledger, monkeypatch)
    broker.is_paper = False
    assert engine.cs_late(at(15, 16)) is False and not broker.submitted
    engine, broker, _, _ = _late(ledger, monkeypatch)
    engine.s = replace(engine.s, cs_late=False)
    assert engine.cs_late(at(15, 16)) is False and not broker.submitted
