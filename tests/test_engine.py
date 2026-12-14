from dataclasses import replace
from datetime import datetime, time, timedelta

import pytest

from src.agents.execution_agent import ExecutionAgent, choose_option
from src.agents.orchestrator import TradingEngine
from src.brokers.base import Position
from src.core.clock import ET, FixedClock
from src.core.ledger import Ledger
from src.core.settings import Settings
from src.data.models import OptionChain
from tests.helpers import TODAY, FakeBroker, FakeMarket, FakeNews, FakeNotifier, bear_setup_bars, make_chain


def S(**kw):
    """The bear fixture is SPY itself trading above its VWAP, so SPY alignment is off here (tested separately).
    Its score is 75 (VRZ 30 + volume 20 + trend 15 + GEX call wall 10), so the tiers are set to 75."""
    return Settings(**{"universe": ["SPY"], "require_spy_align": False, "min_convergence": 75,
                       "option_min_score": 75, **BOOKS_ON, **kw})


# Paper books and GEX setups switched off by default on 2026-12-14 (losing since Jun 4); tests still exercise them.
BOOKS_ON = {"bio_paper": True, "l45_paper": True, "vrz_paper": True, "debate_mode": "paper", "gex_paper_off": [],
            "qf_now_books": True}


def at(hh, mm, ss=0, d=TODAY):
    return datetime.combine(d, time(hh, mm, ss), tzinfo=ET)


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(str(tmp_path / "ledger.db"))
    yield led
    led.close()


def make_engine(ledger, now, *, settings=None, chain=None, market_fail=False, broker=None, news=None):
    bars = bear_setup_bars()
    chains = {"SPY": chain if chain is not None else make_chain(101.6, dtes=(0, 14))}
    market = FakeMarket({"SPY": bars}, chains, fail=market_fail)
    broker = broker or FakeBroker()
    s = settings or S()
    notifier = FakeNotifier()
    engine = TradingEngine(s, ledger, broker, market, news or FakeNews(), notifier, FixedClock(now),
                           ExecutionAgent(broker, wait_seconds=0, poll_seconds=0, sleep=lambda _: None))
    return engine, broker, notifier


def test_high_convergence_signal_buys_two_week_put_sized_to_risk(ledger):
    engine, broker, notifier = make_engine(ledger, at(11, 0, 30))
    engine.run_cycle(scan=True)
    trades = ledger.open_trades()
    assert len(trades) == 1, engine.status
    t = trades[0]
    assert t["asset_class"] == "option" and t["direction"] == "bear" and "P" in t["symbol"][-9:]
    assert t["symbol"].startswith("SPY261021")                      # 14 days out, not the 0DTE contract
    premium = t["entry_price"]
    assert t["qty"] * premium * 100 * 0.5 <= 10_000 * 0.05 + 1e-6   # <= 5% at the -50% stop
    assert t["qty"] * premium * 100 <= 10_000 * 0.20 + 1e-6         # <= 20% options pool
    assert t["underlying_stop"] > 102.5
    assert any("OPENED" in s for s in notifier.sent)
    assert ledger.signals_on(TODAY)[0]["action"] == "TRADED_OPTION"


def test_stock_fallback_with_bracket_stop_when_no_option_fits(ledger):
    chain = make_chain(101.6)
    for o in chain.options:          # every contract too wide to trade -> option not feasible
        o.bid, o.ask = 0.50, 1.50
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), chain=chain)
    broker.quotes["SPY"] = (101.58, 101.62)
    engine.run_cycle(scan=True)
    t = ledger.open_trades()[0]
    assert t["asset_class"] == "stock" and t["direction"] == "bear"
    bracket = [o for o in broker.submitted if o.get("bracket")][0]
    assert bracket["side"] == "sell" and bracket["stop"] > 102.5 and bracket["target"] < 101.6
    risk = abs(t["entry_price"] - t["stop_price"]) * t["qty"]
    assert risk <= 10_000 * 0.05 + 1


def test_stock_fallback_skipped_when_price_ran_away(ledger):
    chain = make_chain(101.6)
    for o in chain.options:
        o.bid, o.ask = 0.50, 1.50
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), chain=chain)
    broker.quotes["SPY"] = (102.6, 102.7)     # already through the stop
    engine.run_cycle(scan=True)
    assert ledger.open_trades() == []
    assert "moved too far" in ledger.signals_on(TODAY)[0]["reason"]


def test_event_blackout_blocks_entry_but_records_signal(ledger):
    s = S(custom_events=[{"date": TODAY.isoformat(), "time": "11:15", "name": "Fed speech"}])
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), settings=s)
    engine.run_cycle(scan=True)
    assert ledger.open_trades() == []
    sig = ledger.signals_on(TODAY)[0]
    assert sig["action"] == "BLOCKED" and "Fed speech" in sig["reason"]


def test_first_15_minutes_never_trades(ledger):
    engine, broker, _ = make_engine(ledger, at(9, 40, 30))
    engine.run_cycle(scan=True)
    assert broker.submitted == []


def test_data_outage_fails_closed_and_alerts(ledger):
    engine, broker, notifier = make_engine(ledger, at(11, 0, 30), market_fail=True)
    engine.run_cycle(scan=True)
    assert broker.submitted == []
    assert any("Market data down" in s for s in notifier.sent)


def _open_option(ledger, broker, symbol="SPY261007P00102000", entry=2.0, qty=4):
    broker.pos[symbol] = __import__("src.brokers.base", fromlist=["Position"]).Position(
        symbol, qty, entry, entry, 0.0, "option")
    return ledger.open_trade(trade_date=TODAY.isoformat(), broker="alpaca_paper", underlying="SPY", symbol=symbol,
                             asset_class="option", direction="bear", qty=qty, entry_price=entry, stop_price=1.0,
                             target_price=3.0, underlying_stop=110.0, underlying_target=99.0)


def test_stop_loss_is_managed_even_when_paused(ledger):
    engine, broker, notifier = make_engine(ledger, at(12, 0), settings=S(paused=True))
    tid = _open_option(ledger, broker)
    broker.quotes["SPY261007P00102000"] = (0.85, 0.95)        # -55%
    engine.run_cycle(scan=True)
    t = ledger.trade(tid)
    assert t["status"] == "CLOSED" and t["exit_reason"] == "STOP_LOSS"
    assert t["realized_pnl"] < 0
    assert "SPY261007P00102000" not in broker.pos


def test_eod_flatten_closes_0dte(ledger):
    engine, broker, _ = make_engine(ledger, at(15, 45, 5))
    tid = _open_option(ledger, broker)
    broker.quotes["SPY261007P00102000"] = (2.10, 2.20)
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["exit_reason"] == "EOD_FLATTEN"


def test_trailing_stop_after_run_up(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0), settings=S(trailing_stop=True))
    tid = _open_option(ledger, broker)
    ledger.update_trade(tid, high_water=2.8)                    # was +40%
    broker.quotes["SPY261007P00102000"] = (2.28, 2.32)          # now +15%
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["exit_reason"] == "TRAILING_STOP"


def test_reconcile_books_bracket_exit_done_at_broker(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    from src.brokers.base import OrderStatus

    broker.orders["leg-sl"] = OrderStatus("leg-sl", "filled", 10, 102.6, order_type="stop")
    tid = ledger.open_trade(trade_date=TODAY.isoformat(), broker="alpaca_paper", underlying="SPY", symbol="SPY",
                            asset_class="stock", direction="bear", qty=10, entry_price=101.6, stop_price=102.6,
                            target_price=99.5, exit_order_ids=["leg-tp", "leg-sl"])
    engine.run_cycle(scan=False)
    t = ledger.trade(tid)
    assert t["status"] == "CLOSED" and t["exit_reason"] == "STOP_LOSS (broker)"
    assert t["realized_pnl"] == pytest.approx(-10.0)


def test_one_position_per_underlying_and_daily_trade_cap(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30))
    _open_option(ledger, broker, entry=1.0, qty=1)
    broker.quotes["SPY261007P00102000"] = (1.0, 1.04)
    engine.run_cycle(scan=True)
    assert len(ledger.open_trades()) == 1
    assert ledger.signals_on(TODAY)[0]["action"] == "BLOCKED"


def test_sizing_uses_trading_capital_not_whole_account(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), broker=FakeBroker(equity=99_000))
    engine.run_cycle(scan=True)
    t = ledger.open_trades()[0]
    assert t["qty"] * t["entry_price"] * 100 * 0.5 <= 500 + 1e-6    # 5% of $10k, not of $99k


def test_profits_compound_into_trading_capital():
    s = Settings()
    assert s.trading_equity(99_000, 0) == 10_000
    assert s.trading_equity(99_000, 2_500) == 12_500
    assert s.trading_equity(11_000, 2_500) == 11_000                 # never above the real account
    assert Settings(starting_capital=0).trading_equity(99_000, 0) == 99_000


def test_option_entry_places_broker_stop_and_email_says_so(ledger):
    engine, broker, notifier = make_engine(ledger, at(11, 0, 30))
    engine.run_cycle(scan=True)
    t = ledger.open_trades()[0]
    assert t["broker_stop_id"] in broker.stops
    s = broker.stops[t["broker_stop_id"]]
    assert s["side"] == "sell" and s["qty"] == t["qty"] and s["stop"] == pytest.approx(t["entry_price"] * 0.5, abs=0.01)
    assert any("OPENED" in x for x in notifier.sent)


def test_broker_rejecting_stop_sends_alert(ledger):
    b = FakeBroker()
    b.reject_stops = True
    engine, broker, notifier = make_engine(ledger, at(11, 0, 30), broker=b)
    engine.run_cycle(scan=True)
    assert ledger.open_trades()[0]["broker_stop_id"] is None
    assert any("No broker-side stop" in x for x in notifier.sent)


def test_engine_exit_cancels_broker_stop_before_selling(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)
    sid = engine._protect_option(tid, "SPY261007P00102000", 4, 1.0)
    broker.quotes["SPY261007P00102000"] = (4.05, 4.15)            # +105% -> target
    engine.run_cycle(scan=False)
    assert broker.orders[sid].status == "canceled"
    assert ledger.trade(tid)["exit_reason"] == "TARGET"


def test_broker_stop_fill_is_booked_by_reconcile(ledger):
    engine, broker, notifier = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)
    sid = engine._protect_option(tid, "SPY261007P00102000", 4, 1.0)
    broker.trigger_stop(sid, 0.98)                                   # engine was down; broker stop fired
    engine.run_cycle(scan=False)
    t = ledger.trade(tid)
    assert t["exit_reason"] == "STOP_LOSS (broker)" and t["exit_price"] == 0.98
    assert t["realized_pnl"] == pytest.approx((0.98 - 2.0) * 4 * 100)
    assert any("🛑" in x for x in notifier.sent)


def test_reconcile_uses_the_broker_fill_of_a_close_placed_by_hand(ledger):
    engine, broker, notifier = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)                              # 4 puts @ 2.00, no stop / exit ids on file
    broker.close_outside("SPY261007P00102000", 7.12)                # sold in the broker's app (Nov 5 2026 case)
    engine.run_cycle(scan=False)
    t = ledger.trade(tid)
    assert t["exit_price"] == 7.12 and t["exit_reason"].startswith("CLOSED_AT_BROKER (outside order")
    assert t["realized_pnl"] == pytest.approx((7.12 - 2.0) * 4 * 100)


def test_reconcile_short_stock_closed_by_hand_looks_for_a_buy(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    broker.pos["SPY"] = Position("SPY", -10, 101.6, 101.6, 0.0, "stock")
    tid = ledger.open_trade(trade_date=TODAY.isoformat(), broker="alpaca_paper", underlying="SPY", symbol="SPY",
                            asset_class="stock", direction="bear", qty=10, entry_price=101.6, stop_price=102.6,
                            target_price=99.5)
    broker.close_outside("SPY", 100.6)
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["realized_pnl"] == pytest.approx(10.0)


def test_reconcile_without_any_fill_keeps_the_unknown_price_booking(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)
    broker.pos.pop("SPY261007P00102000")                            # gone, and no fill anywhere
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["exit_reason"] == "CLOSED_AT_BROKER (price unknown - check broker)"


def test_trailing_ratchets_broker_stop_up(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0), settings=S(trailing_stop=True))
    tid = _open_option(ledger, broker)
    engine._protect_option(tid, "SPY261007P00102000", 4, 1.0)
    broker.quotes["SPY261007P00102000"] = (2.78, 2.82)            # +40%: trail active, below +100% target
    engine.run_cycle(scan=False)
    t = ledger.trade(tid)
    assert t["status"] == "OPEN"
    assert t["broker_stop_price"] == pytest.approx(2.0 * (1 + 0.40 - 0.15), abs=0.02)   # ~2.50, was 1.00
    assert broker.stops[t["broker_stop_id"]]["stop"] == t["broker_stop_price"]


def test_partial_exit_pnl_is_kept_in_final_total(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)
    from src.agents.execution_agent import Fill

    engine._record_exit(ledger.trade(tid), Fill(1, 3.0, ["x"]), "TARGET", 100.0)       # sold 1 of 4 @ +1.00
    engine._record_exit(ledger.trade(tid), Fill(3, 2.5, ["y"]), "TARGET", 100.0)       # rest @ +0.50
    assert ledger.trade(tid)["realized_pnl"] == pytest.approx(100 + 150)


def test_forced_scan_refreshes_levels_without_orders_or_schwab(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), settings=S(min_convergence=65))   # no GEX -> 65
    engine.market._chains.clear()                                   # Schwab chains unavailable
    n = engine.scan_and_trade(at(11, 0, 30), trade=False)
    assert n == 1 and broker.submitted == []
    lv = ledger.levels_on(TODAY)
    assert lv and lv[0]["gex_regime"] is None                       # shown as GEX n/a
    assert ledger.signals_on(TODAY)[0]["action"] == "SCAN_ONLY"


def test_forced_scan_works_with_no_broker(ledger):
    engine, _, _ = make_engine(ledger, at(11, 0, 30))
    engine.broker = None
    assert engine.scan_and_trade(at(11, 0, 30), trade=False) == 1


def test_premarket_levels_kept_separate(ledger):
    ledger.upsert_levels(TODAY, "SPY", table="premarket_levels", spot=100.0)
    assert ledger.levels_on(TODAY) == []
    assert ledger.levels_on(TODAY, table="premarket_levels")[0]["spot"] == 100.0


def test_trailing_stop_is_off_by_default(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid = _open_option(ledger, broker)
    ledger.update_trade(tid, high_water=2.8)                    # was +40%
    broker.quotes["SPY261007P00102000"] = (2.28, 2.32)          # now +15%: would have trailed out
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["status"] == "OPEN"


def test_below_options_tier_trades_stock_with_vrz_stop(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), settings=S(option_min_score=90))
    broker.quotes["SPY"] = (101.58, 101.62)
    engine.run_cycle(scan=True)
    t = ledger.open_trades()[0]
    assert t["asset_class"] == "stock" and t["stop_price"] > 102.5
    assert "A+ options tier" in t["notes"]


def test_spy_alignment_filter_blocks_signal(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), settings=S(require_spy_align=True))
    engine.run_cycle(scan=True)
    assert ledger.open_trades() == [] and broker.submitted == []


def test_total_risk_cap_limits_new_position(ledger):
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), settings=S(option_min_score=101, max_total_risk_pct=0.025))
    ledger.open_trade(trade_date=TODAY.isoformat(), broker="fake", underlying="AAPL", symbol="AAPL", asset_class="stock",
                      direction="bull", qty=100, entry_price=200.0, stop_price=198.0, target_price=204.0,
                      underlying_stop=198.0, underlying_target=204.0, signal_score=80)   # $200 already at risk
    broker.quotes["SPY"] = (101.58, 101.62)
    engine.run_cycle(scan=True)
    t = [x for x in ledger.open_trades() if x["underlying"] == "SPY"][0]
    assert abs(t["entry_price"] - t["stop_price"]) * t["qty"] <= 10_000 * 0.025 - 200 + 1   # only $50 left


def test_choose_option_uses_dte_window():
    chain = make_chain(101.6, dtes=(0, 7, 14, 21))
    assert choose_option(chain, "bear", S(), TODAY).expiry == TODAY + timedelta(days=14)
    assert choose_option(chain, "bear", S(option_min_dte=0, option_max_dte=0), TODAY).expiry == TODAY
    assert choose_option(make_chain(101.6), "bear", S(), TODAY) is None      # only 0DTE listed -> no contract


def test_choose_option_falls_back_to_next_expiry_and_prefers_45_50_delta():
    chain = make_chain(101.6, dtes=(0, 28))                       # nothing 14-21 days out
    o = choose_option(chain, "bear", S(), TODAY)
    assert o.expiry == TODAY + timedelta(days=28)
    assert o.strike == 101.0                                       # |delta| 0.43: nearest to 0.45-0.50 (0.55 is farther)
    o.delta = -0.47                                                # one inside the band wins outright
    chain.options.append(replace(o, strike=100.5, delta=-0.52, symbol="X"))
    assert choose_option(chain, "bear", S(), TODAY).strike == 101.0


def test_options_only_index_never_falls_back_to_stock(ledger, monkeypatch):
    import src.agents.orchestrator as orch
    monkeypatch.setattr(orch, "OPTIONS_ONLY", ("SPY",))       # treat the SPY fixture as an index like XSP
    chain = make_chain(101.6, dtes=(0, 14))
    for o in chain.options:                                  # nothing tradable -> would normally buy stock
        o.bid, o.ask = 0.50, 1.50
    engine, broker, _ = make_engine(ledger, at(11, 0, 30), chain=chain)
    engine.run_cycle(scan=True)
    assert ledger.open_trades() == [] and broker.submitted == []
    assert "index options only" in ledger.signals_on(TODAY)[0]["reason"]


def test_separate_option_and_stock_pools():
    s = Settings(starting_capital=9_288, stock_capital=10_000)
    assert s.trading_equity(99_288, -44) == 9_244 and s.stock_equity(99_288, 120) == 10_120
    assert Settings(stock_capital=0).stock_equity(99_288, 0) == 99_288
    assert s.trading_equity(5_000, 0) == 5_000                          # never more than the account


def test_reserve_caps_both_pools_and_counts_every_broker_position():
    from src.agents.risk_agent import reserve_room
    from src.brokers.base import Position
    s = Settings(starting_capital=9_288, stock_capital=10_000, reserve_capital=80_000)
    assert s.trading_equity(99_288, 0) == 9_288 and s.stock_equity(99_288, 0) == 10_000
    assert s.trading_equity(85_000, 0) == 5_000 and s.stock_equity(85_000, 0) == 5_000   # losses shrink, reserve holds
    pos = [Position("MPC", 6, 478.0, 480.0, 12.0, "stock"), Position("QQQ261019P00700000", 2, 1.0, 1.5, 100.0, "option")]
    assert reserve_room(s, 99_288, pos) == 99_288 - 80_000 - 2_880 - 300


BULLISH = {"sentiment": 0.8, "risk": "caution", "reason": "upgrade", "model": "m"}


def test_llm_veto_blocks_trade_against_the_news_and_logs_it(ledger):
    engine, _, _ = make_engine(ledger, at(11, 0, 30), settings=S(news_llm_mode="veto"), news=FakeNews(llm=BULLISH))
    engine.run_cycle(scan=True)
    assert not ledger.open_trades()
    entry = ledger.get_kv("news_llm_log")[-1]
    assert entry["ticker"] == "SPY" and entry["direction"] == "bear" and entry["blocked"]


def test_llm_shadow_mode_trades_and_records_what_it_would_block(ledger):
    engine, _, _ = make_engine(ledger, at(11, 0, 30), news=FakeNews(llm=BULLISH))
    engine.run_cycle(scan=True)
    assert len(ledger.open_trades()) == 1
    entry = ledger.get_kv("news_llm_log")[-1]
    assert entry["mode"] == "shadow" and entry["would_block"] and not entry["blocked"]


def test_engine_records_gex_levels_each_scan(ledger):
    engine, _, _ = make_engine(ledger, at(11, 0, 30))
    engine.run_cycle(scan=True)
    rows = ledger.gex_levels_before(TODAY + timedelta(days=1))
    assert [r["ticker"] for r in rows] == ["SPY"] and rows[0]["put_wall"] and rows[0]["idea"]
    assert not engine.status["errors"]


def _open_swing(ledger, broker, notes="swing: adopted"):
    broker._fill("VLO", 6, "buy", 448.51)
    sid = broker.submit_stop("VLO", 6, "sell", 422.47)
    tid = ledger.open_trade(trade_date="2026-10-16", broker="alpaca_paper", underlying="VLO", symbol="VLO",
                            asset_class="stock", direction="bull", qty=6, entry_price=448.51, stop_price=422.47,
                            target_price=489.18, broker_stop_id=sid, broker_stop_price=422.47, notes=notes)
    return tid, sid


def test_swing_stock_is_not_flattened_and_not_counted_as_open(ledger):
    engine, broker, _ = make_engine(ledger, at(15, 50))
    tid, _ = _open_swing(ledger, broker)
    broker.quotes["VLO"] = (432.30, 432.40)
    status = engine.run_cycle(scan=False)
    assert ledger.trade(tid)["status"] == "OPEN" and "VLO" in broker.pos
    assert status["open_trades"] == 0 and status["unmanaged_positions"] == []


def test_intraday_stock_is_still_flattened(ledger):
    engine, broker, _ = make_engine(ledger, at(15, 50))
    tid, _ = _open_swing(ledger, broker, notes="stock fallback")
    broker.quotes["VLO"] = (432.30, 432.40)
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["exit_reason"] == "EOD_FLATTEN"


def test_swing_target_cancels_the_broker_stop_first(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid, sid = _open_swing(ledger, broker)
    broker.quotes["VLO"] = (489.50, 489.60)
    engine.run_cycle(scan=False)
    assert ledger.trade(tid)["exit_reason"] == "TARGET"
    assert broker.orders[sid].status == "canceled"


def test_swing_broker_stop_fill_is_booked(ledger):
    engine, broker, _ = make_engine(ledger, at(12, 0))
    tid, sid = _open_swing(ledger, broker)
    broker.trigger_stop(sid, 422.40)
    engine.run_cycle(scan=False)
    t = ledger.trade(tid)
    assert t["exit_reason"] == "STOP_LOSS (broker)" and t["realized_pnl"] == pytest.approx(-156.66)


def test_unmanaged_short_gets_an_urgent_alert(ledger):
    engine, broker, notifier = make_engine(ledger, at(10, 0))
    broker._fill("VLO", 6, "sell", 421.90)  # a stray sell stop with no shares behind it
    status = engine.run_cycle(scan=False)
    assert status["unmanaged_positions"] == ["VLO"]
    assert "⚠️ Unmanaged SHORT position: VLO" in notifier.sent and "VLO" in broker.pos


def test_unmanaged_long_keeps_the_info_alert(ledger):
    engine, broker, notifier = make_engine(ledger, at(10, 0))
    broker._fill("XOM", 10, "buy", 110.0)
    engine.run_cycle(scan=False)
    assert "ℹ️ Positions not managed by the bot" in notifier.sent
