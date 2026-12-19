"""SPY/QQQ volume-profile sweep + VWAP + absorption (paper only): signal, exits, and the engine's simulated 0DTE."""
from datetime import date, datetime, time, timedelta

import pytest

from src.agents.execution_agent import ExecutionAgent
from src.agents.orchestrator import TradingEngine
from src.core.clock import ET, FixedClock
from src.core.settings import Settings
from src.data.models import occ_symbol
from src.strategy import vp_sweep as vp
from tests.helpers import FakeBroker, FakeMarket, FakeNews, FakeNotifier, frame, make_chain
from tests.test_first_candle import ledger  # noqa: F401 - fixture

PRIOR = date(2026, 10, 26)
DAY = date(2026, 10, 27)


def at(hh, mm, ss=0, d=DAY):
    return datetime.combine(d, time(hh, mm, ss), tzinfo=ET)


def bar(ts, o, h, l, c, v=1000.0):
    return {"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": v}


def two_days(sweep_low=None, reclaim=None, after=101.05):
    """Prior day traded 99.9-100.1 (its profile levels sit there). Today opens at 101 and chops +/-0.1 until the
    11:10 bar sweeps under the levels and closes back over them near its low (sellers absorbed); the 11:15 bar
    trades back up to `after` (VWAP is ~101)."""
    rows = [bar(at(9, 30, d=PRIOR) + timedelta(minutes=5 * i), 100.0, 100.1, 99.9, 100.0) for i in range(78)]
    vah = vp.profile(frame(rows), 0.05)[1]
    lo = vah - 0.15 if sweep_low is None else sweep_low
    cl = vah + 0.05 if reclaim is None else reclaim
    for i in range(78):
        ts = at(9, 30) + timedelta(minutes=5 * i)
        if i == 20:
            rows.append(bar(ts, 100.9, 100.95, lo, cl))
        elif i == 21:
            rows.append(bar(ts, cl, after, cl - 0.02, after - 0.02))
        elif i > 21:
            rows.append(bar(ts, after, after + 0.05, after - 0.05, after))
        else:
            rows.append(bar(ts, 101.0, 101.1, 100.9, 101.0))
    return frame(rows), vah


def test_profile_levels_and_the_long_sweep_signal():
    bars, vah = two_days()
    poc, vah2, val = vp.profile(bars[bars.index.date == PRIOR], 0.05)
    assert vah2 == vah and val < poc < vah
    sigs = vp.signals(bars[bars.index <= at(11, 10)], DAY)
    assert {s["level"] for s in sigs} >= {"pVAH"} and all(s["bar"] == at(11, 10).isoformat() for s in sigs)
    s = next(s for s in sigs if s["level"] == "pVAH")
    assert s["side"] == "long" and s["entry"] == round(vah + 0.05, 2) and s["flow"] < 0
    assert s["stop"] < s["wick"] == round(vah - 0.15, 2) and s["vwap"] > s["entry"] + s["risk"]
    assert vp.signals(bars[bars.index < at(11, 10)], DAY) == []       # nothing before the sweep


def test_no_signal_without_reclaim_or_when_the_bar_closes_strong():
    bars, vah = two_days(reclaim=None)
    no_reclaim, _ = two_days(reclaim=vah - 0.30, sweep_low=vah - 0.35)   # closes under every level
    nr = no_reclaim.copy()
    nr.loc[at(11, 15):, ["open", "high", "low", "close"]] = vah - 0.30   # and stays there
    assert vp.signals(nr, DAY) == []
    strong = bars.copy()                                                  # close at the bar's high: buyers, not
    strong.loc[at(11, 10), "high"] = round(vah + 0.05, 2)                 # absorption -> no signal
    assert vp.signals(strong[strong.index <= at(11, 10)], DAY) == []


def test_underlying_exit_vwap_stop_and_r():
    bars, vah = two_days()
    s = next(x for x in vp.signals(bars, DAY) if x["level"] == "pVAH")
    pos = dict(s, signal_bar=s["bar"])
    day = bars[bars.index.date == DAY]
    why, px = vp.underlying_exit(pos, day[day.index <= at(11, 15)])
    assert why == "VWAP" and vp.r_multiple(pos, px) > 1
    assert vp.underlying_exit(pos, day[day.index <= at(11, 10)]) is None
    stopped = day.copy()
    stopped.loc[at(11, 15), "low"] = pos["stop"] - 0.01
    assert vp.underlying_exit(pos, stopped)[0] == "STOP"               # stop first when a bar touches both
    assert vp.r_multiple(pos, pos["stop"]) == -1.0
    assert vp.option_strike([99, 100, 101], 100.1, "long") == 100 and vp.option_strike([99, 100, 101], 100.1, "short") == 101
    assert vp.nearest_expiry([DAY, date(2026, 10, 28)], DAY) == DAY


def engine(ledger, bars, settings=None):  # noqa: F811
    chain = make_chain(100.1, today=DAY, underlying="SPY", dtes=(0, 1))
    market = FakeMarket({"SPY": bars}, {"SPY": chain})
    market.option_quotes = {o.symbol: (o.bid, o.ask) for o in chain.options}
    broker, notifier = FakeBroker(), FakeNotifier()
    eng = TradingEngine(settings or Settings(vps_broker=False), ledger, broker, market, FakeNews(), notifier, FixedClock(at(11, 0)),
                        ExecutionAgent(broker, wait_seconds=0, poll_seconds=0, sleep=lambda _: None))
    return eng, broker, market, notifier


CALL = occ_symbol("SPY", DAY, "C", 100)


def test_engine_paper_trades_and_exits_at_vwap_without_the_broker(ledger):  # noqa: F811
    bars, vah = two_days()
    eng, broker, market, notifier = engine(ledger, bars)
    eng.vp_sweep_paper(at(11, 15, 10))                                # inside the settle window: waits
    assert not (ledger.get_kv(f"vps_paper:{DAY}") or {}).get("signals")
    eng.vp_sweep_paper(at(11, 15, 30))
    pos = ledger.get_kv("vps_paper_open")["SPY"]
    assert pos["symbol"] == CALL and pos["fill"] > 0 and pos["qty"] == 1 and pos["side"] == "long"
    sigs = ledger.get_kv(f"vps_paper:{DAY}")["signals"]
    assert [s["status"] for s in sigs].count("ENTERED") == 1          # one position per ticker
    assert all(s["status"] in ("ENTERED", "SKIPPED") for s in sigs)

    market.option_quotes[CALL] = (1.40, 1.44)
    eng.vp_sweep_paper(at(11, 20, 30))                                # 11:15 bar touched VWAP
    assert not ledger.get_kv("vps_paper_open")["SPY"]
    log = ledger.get_kv("vps_paper_log")
    assert len(log) == 1 and log[0]["exit_reason"] == "VWAP" and log[0]["r"] > 1
    assert log[0]["pnl"] == pytest.approx((log[0]["exit"] - pos["fill"]) * 100 - 2 * 0.65)
    assert broker.submitted == [] and ledger.open_trades() == []
    assert any("PAPER VP sweep SPY closed (VWAP)" in m for m in notifier.sent)


def test_engine_option_stop_time_exit_and_off(ledger):  # noqa: F811
    _, vah = two_days()
    bars, _ = two_days(after=round(vah + 0.10, 2))                    # never reaches VWAP, never stops
    eng, broker, market, _ = engine(ledger, bars)
    eng.vp_sweep_paper(at(11, 15, 30))
    fill = ledger.get_kv("vps_paper_open")["SPY"]["fill"]
    market.option_quotes[CALL] = (round(fill * 0.49, 2), round(fill * 0.52, 2))
    eng.vp_sweep_paper(at(11, 30, 30))
    assert ledger.get_kv("vps_paper_log")[0]["exit_reason"] == "OPTION_STOP"

    eng2, *_ = engine(ledger, bars)
    ledger.set_kv(f"vps_paper:{DAY}", None)
    eng2.vp_sweep_paper(at(11, 15, 30))
    eng2.market.option_quotes[CALL] = (1.0, 1.05)
    eng2.vp_sweep_paper(at(15, 55, 30))
    assert ledger.get_kv("vps_paper_log")[-1]["exit_reason"] == "TIME"

    eng3, *_ = engine(ledger, bars, settings=Settings(vps_paper=False, vps_broker=False))
    ledger.set_kv(f"vps_paper:{DAY}", None)
    eng3.vp_sweep_paper(at(11, 15, 30))
    assert not any((ledger.get_kv("vps_paper_open") or {}).values()) and broker.submitted == []


# ------------------------------------------------- real orders on the Alpaca paper account (Dec 19 2026)
def test_broker_mode_buys_on_the_paper_account_sized_from_its_sleeve_and_exits_at_vwap(ledger):  # noqa: F811
    bars, _ = two_days()
    eng, broker, market, notifier = engine(ledger, bars, settings=Settings())
    eng.vp_sweep_paper(at(11, 15, 30))
    t = ledger.open_trades()[0]
    ask = market.option_quotes[CALL][1]
    assert t["symbol"] == CALL and t["notes"].startswith("vp_sweep|side=long") and t["underlying"] == "SPY"
    assert t["qty"] == int(300 // (ask * 100))                       # 3% of the $10k sleeve
    assert broker.submitted and broker.submitted[0]["side"] == "buy"
    assert not any((ledger.get_kv("vps_paper_open") or {}).values())   # no simulated position
    sigs = ledger.get_kv(f"vps_paper:{DAY}")["signals"]
    assert [x["status"] for x in sigs].count("ENTERED") == 1
    eng.vp_sweep_paper(at(11, 16, 30))                                # same ticker: no second order
    assert len(ledger.open_trades()) == 1

    market.option_quotes[CALL] = (1.40, 1.44)
    broker.quotes[CALL] = (1.40, 1.44)
    eng.manage_exits(at(11, 20, 30))                                  # the 11:15 bar touched VWAP
    c = ledger.trades()[0]
    assert c["status"] == "CLOSED" and c["exit_reason"] == "TARGET_VWAP" and broker.submitted[-1]["side"] == "sell"
    assert CALL not in broker.pos
    assert any("OPENED" in m and "VP sweep" in m for m in notifier.sent)


def test_broker_mode_option_stop_and_time_exit(ledger):  # noqa: F811
    _, vah = two_days()
    bars, _ = two_days(after=round(vah + 0.10, 2))
    eng, broker, market, _ = engine(ledger, bars, settings=Settings())
    eng.vp_sweep_paper(at(11, 15, 30))
    entry = ledger.open_trades()[0]["entry_price"]
    market.option_quotes[CALL] = broker.quotes[CALL] = (round(entry * 0.49, 2), round(entry * 0.52, 2))
    eng.manage_exits(at(11, 30, 30))
    assert ledger.trades()[0]["exit_reason"] == "OPTION_STOP"
    assert eng._vps_broker_exit({"notes": "vp_sweep|side=long|stop=1", "trade_date": DAY.isoformat(),
                                 "entry_price": 1.0}, at(15, 55, 30), None, 0.9, at(15, 50)) == "TIME_EXIT"


def test_broker_mode_needs_the_paper_account_and_auto_trade(ledger):  # noqa: F811
    bars, _ = two_days()
    eng, broker, *_ = engine(ledger, bars, settings=Settings(auto_trade=False))
    eng.vp_sweep_paper(at(11, 15, 30))
    assert not broker.submitted and not ledger.open_trades()
    assert any("auto trade off" in (x.get("reason") or "") for x in ledger.get_kv(f"vps_paper:{DAY}")["signals"])


def test_app_close_request_closes_only_that_trade_in_market_hours(ledger):  # noqa: F811
    bars, _ = two_days()
    eng, broker, market, _ = engine(ledger, bars, settings=Settings())
    eng.vp_sweep_paper(at(11, 15, 30))
    tid = ledger.open_trades()[0]["id"]
    eng.clock = FixedClock(at(11, 16))
    assert eng.close_requested(tid) == "done"
    t = ledger.trade(tid)
    assert t["status"] == "CLOSED" and t["exit_reason"] == "MANUAL_CLOSE" and broker.submitted[-1]["side"] == "sell"
    assert eng.close_requested(tid) == "done" and eng.close_requested(99_999) == "done"


def test_app_close_request_waits_for_the_market(ledger):  # noqa: F811
    bars, _ = two_days()
    eng, broker, *_ = engine(ledger, bars, settings=Settings())
    eng.vp_sweep_paper(at(11, 15, 30))
    tid = ledger.open_trades()[0]["id"]
    eng.clock = FixedClock(at(16, 30))
    assert eng.close_requested(tid) == "waiting" and ledger.trade(tid)["status"] == "OPEN"
