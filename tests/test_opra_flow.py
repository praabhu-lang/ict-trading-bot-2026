"""OPRA multi-leg flow wiring: Alpaca trades -> packages -> flow_filter -> ledger; engine step and nightly catch-up."""
from datetime import timedelta, timezone

import pytest

from src.core.clock import FixedClock, market_close_dt
from src.core.ledger import Ledger
from src.core.settings import Settings
from src.data import opra_flow as flow
from src.nightly import flow_catch_up
from src.strategy import flow_filter as ff
from tests.helpers import TODAY, FakeBroker, FakeNotifier
from tests.test_engine import at


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(str(tmp_path / "ledger.db"))
    yield led
    led.close()


def raw(h, m, s=0, ns="651170564"):
    t = at(h, m).astimezone(timezone.utc)
    return f"{t:%Y-%m-%dT%H:%M}:{s:02d}.{ns}Z"


def trade(sym, h, m, cond, px, size=10, exch="C", s=0, ns="651170564"):
    r = raw(h, m, s, ns)
    return flow.OptionTrade(sym, r, flow.parse_ts(r), exch, cond, px, size)


C = lambda k: f"SPY{TODAY:%y%m%d}C{k * 1000:08d}"   # noqa: E731
P = lambda k: f"SPY{TODAY:%y%m%d}P{k * 1000:08d}"   # noqa: E731


class Source:
    def __init__(self, trades):
        self.trades, self.calls = trades, []

    def option_trades(self, symbols, start, end):
        self.calls.append((len(symbols), start, end))
        return [t for t in self.trades if t.symbol in symbols]


def test_parse_ts_cuts_nanoseconds_to_et():
    ts = flow.parse_ts("2026-12-18T15:00:20.651170564Z")
    assert (ts.hour, ts.minute, ts.second, ts.microsecond) == (10, 0, 20, 651170)


def test_contracts_cover_two_sessions_calls_and_puts():
    syms = flow.contracts("SPY", 600.4, TODAY, strikes=2, expiries=2)
    assert len(syms) == 2 * 2 * 5
    assert C(598) in syms and P(602) in syms


def test_group_by_exact_timestamp_exchange_and_code():
    trades = [trade(C(600), 10, 0, "f", 2.0), trade(C(605), 10, 0, "f", 0.5),       # one vertical
              trade(C(600), 10, 0, "f", 2.0, ns="000000001"),                       # other ns -> other package
              trade(C(610), 10, 0, "f", 0.2, exch="X"),                             # other exchange
              trade(C(600), 10, 0, "I", 2.0)]                                       # single-leg condition: out
    pk = flow.group_packages(trades, "SPY", ff.MULTI_LEG_CODES)
    assert sorted(len(p.legs) for p in pk) == [1, 1, 2]
    two = next(p for p in pk if len(p.legs) == 2)
    assert two.opra_codes == frozenset({"f"}) and two.exchange_id == "C"
    assert ff.classify_package(two).structure_type is ff.Structure.VERTICAL_CALL


def test_collect_window_stores_condor_and_respects_codes(ledger):
    trades = [trade(P(590), 10, 5, "g", 0.3), trade(P(595), 10, 5, "g", 0.6),
              trade(C(605), 10, 5, "g", 0.6), trade(C(610), 10, 5, "g", 0.3),
              trade(C(600), 10, 6, "f", 1.0), trade(P(600), 10, 6, "f", 1.1)]        # straddle, electronic
    start, end = at(10, 0), at(10, 10)
    got = flow.collect_window(ledger.conn, Source(trades), ["SPY"], lambda t: 600.0, TODAY, start, end,
                              codes=set("mptgh"))
    assert got == {"SPY": 1}
    rows = ff.summarize_institutional_flow(TODAY, "SPY", ledger.conn)
    assert [r.structure_type for r in rows] == ["IRON_CONDOR"]
    flow.collect_window(ledger.conn, Source(trades), ["SPY"], lambda t: 600.0, TODAY, start, end)
    assert {r.structure_type for r in ff.summarize_institutional_flow(TODAY, "SPY", ledger.conn)} == \
        {"IRON_CONDOR", "STRADDLE"}


def test_collect_window_keeps_only_big_multi_leg_packages(ledger):
    trades = [trade(C(600), 10, 1, "f", 1.0, size=200), trade(C(605), 10, 1, "f", 0.3, size=200),   # $26k vertical
              trade(C(600), 10, 2, "f", 1.0, size=10), trade(C(605), 10, 2, "f", 0.3, size=10),     # $1.3k
              trade(C(600), 10, 3, "g", 5.0, size=500)]                                             # lone leg
    got = flow.collect_window(ledger.conn, Source(trades), ["SPY"], lambda t: 600.0, TODAY, at(10, 0), at(10, 5),
                              min_notional=25_000)
    assert got == {"SPY": 1}


def test_collect_window_drops_trades_outside_the_window_and_no_spot(ledger):
    src = Source([trade(C(600), 9, 59, "f", 1.0), trade(C(601), 9, 59, "f", 0.8)])
    assert flow.collect_window(ledger.conn, src, ["SPY", "QQQ"], lambda t: 600.0 if t == "SPY" else None, TODAY,
                               at(10, 0), at(10, 5)) == {"SPY": 0}


class Market:
    def __init__(self, src):
        self.src = src

    def option_trades_source(self):
        return self.src

    def live_prices(self, symbols):
        return {s: {"price": 600.0} for s in symbols}


def engine(ledger, src, now):
    from src.agents.execution_agent import ExecutionAgent
    from src.agents.orchestrator import TradingEngine
    broker = FakeBroker()
    e = TradingEngine(Settings(universe=["SPY"], flow_min_notional=0), ledger, broker, Market(src), None, FakeNotifier(), FixedClock(now),
                      ExecutionAgent(broker, wait_seconds=0, poll_seconds=0, sleep=lambda _: None))
    e.status = {"errors": []}
    return e, broker


def test_engine_step_reads_delayed_windows_and_never_orders(ledger):
    src = Source([trade(C(600), 9, 40, "j", 1.0), trade(C(605), 9, 40, "j", 0.4)])
    e, broker = engine(ledger, src, at(9, 50))
    assert e.flow_watch(at(9, 50)) is None                   # 9:34 delayed end: < 5 min since the open
    assert e.flow_watch(at(10, 0)) == {"SPY": 1, "QQQ": 0}   # 9:30 -> 9:44
    assert src.calls[-1][1:] == (at(9, 30), at(10, 0) - flow.FREE_PLAN_DELAY)
    assert e.flow_watch(at(10, 2)) is None                   # next window not 5 min long yet
    e.flow_watch(at(10, 10))
    assert src.calls[-1][1] == at(10, 0) - flow.FREE_PLAN_DELAY
    assert ledger.get_kv(f"flow_cursor:{TODAY}") == (at(10, 10) - flow.FREE_PLAN_DELAY).isoformat()
    e.flow_watch(at(14, 0))                                  # far behind: catches up 30 min per cycle
    assert src.calls[-1][2] - src.calls[-1][1] == timedelta(minutes=30)
    assert broker.submitted == [] and broker.orders == {}


def test_engine_step_off_or_without_alpaca(ledger):
    e, _ = engine(ledger, None, at(11, 0))
    assert e.flow_watch(at(11, 0)) is None and e.status["flow"] == "no Alpaca option data"
    e, _ = engine(ledger, Source([]), at(11, 0))
    e.s.flow_watch = False
    assert e.flow_watch(at(11, 0)) is None


def test_nightly_catch_up_finishes_the_day_and_prunes(ledger):
    old = ff.Package(timestamp=at(10, 0) - timedelta(days=30), underlying="SPY",
                     legs=(ff.Leg(TODAY, "C", 600, 1, 1.0, at(10, 0)),), opra_codes=frozenset({"g"}))
    ff.save_packages(ledger.conn, [ff.classify_package(old)])
    ledger.set_kv(f"flow_cursor:{TODAY - timedelta(days=30)}", "x")
    ledger.set_kv(f"flow_cursor:{TODAY}", at(15, 0).isoformat())
    src = Source([trade(C(600), 15, 55, "g", 1.0), trade(P(600), 15, 55, "g", 1.0)])
    out = flow_catch_up(Market(src), lambda fn: fn(ledger), TODAY, Settings(flow_min_notional=0))
    assert out == {"stored": {"SPY": 1, "QQQ": 0}, "pruned": 1}
    assert src.calls[0][1:] == (at(15, 0), market_close_dt(TODAY) + timedelta(minutes=15))
    assert ledger.get_kv(f"flow_cursor:{TODAY - timedelta(days=30)}") is None
