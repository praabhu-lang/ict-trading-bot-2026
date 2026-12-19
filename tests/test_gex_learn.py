import sqlite3
from datetime import datetime, time, timedelta

import pandas as pd
import pytest

from src.agents.orchestrator import _close_gex
from src.core.clock import ET
from src.core.ledger import Ledger
from src.strategy import gex_learn as gl
from tests.helpers import TODAY, FakeNotifier
from tests.test_engine import at, make_engine


def test_risk_sizing_normalises_spx_against_spy():
    spy = gl.risk_per_contract(spot=768.0, stop=767.0, delta=0.40, bid=1.05, ask=1.07)      # 1 pt x .4 + .02
    spx = gl.risk_per_contract(spot=7700.0, stop=7710.0, delta=0.40, bid=7.0, ask=7.2)      # 10 pts x .4 + .2
    assert spy == 42.0 and spx == 420.0
    assert gl.contracts(100.0, spy) == 2 and gl.contracts(100.0, spx) == 0
    assert gl.risk_per_contract(100.0, 99.0, None, None, 1.5) == 150.0     # no delta: the whole premium


def test_close_records_r_best_worst_and_sized_pnl():
    rec = {"entry": 1.00, "risk_1c": 50.0, "qty": 2, "hi": 1.60, "lo": 0.70}
    out = _close_gex(rec, at(11, 0), 1.40, 101.0, "TARGET")
    assert out["pnl"] == 40.0 and out["R"] == 0.8 and out["pnl_sized"] == 80.0
    assert out["best_R"] == 1.2 and out["worst_R"] == -0.6
    old = _close_gex({"entry": 1.00}, at(11, 0), 0.5, 101.0, "STOP")       # opened before sizing
    assert old["R"] is None and old["pnl_sized"] == -50.0


def _rows(setup, rs, grade="A", src="replay"):
    return [{"date": f"2026-10-{1 + i // 10:02d}", "time": "10:30", "setup": setup, "grade": grade, "R": r,
             "opt_R": r, "src": src} for i, r in enumerate(rs)]


def test_gate_switches_off_a_losing_setup_and_back_on():
    flip = "Rejected at gamma flip (negative gamma)"
    wall = "Put-wall bounce (positive gamma)"
    rep = pd.DataFrame(_rows(flip, [-1.0] * 30) + _rows(wall, [0.5, -0.4] * 15) + _rows("Gamma-flip reclaim", [-1.0] * 5))
    df = gl.results([], rep)
    g = gl.gate(df)
    assert g[flip]["on"] is False and g[wall]["on"] is True
    assert "Gamma-flip reclaim" not in g                          # under GATE_MIN_N: no opinion
    assert gl.verdict(g, flip, "A").startswith(flip) and gl.verdict(g, wall, "A") == ""
    recovered = pd.DataFrame(_rows(flip, [-1.0] * 30 + [1.5] * 30))
    assert gl.gate(gl.results([], recovered))[flip]["on"] is True   # judged on the last GATE_WINDOW only


def test_results_prefers_option_r_and_merges_live():
    rep = pd.DataFrame([{"date": "2026-10-14", "time": "10:00", "setup": "X (positive gamma)", "grade": "B", "R": 1.0,
                         "opt_R": -0.5},
                        {"date": "2026-10-14", "time": "11:30", "setup": "X (positive gamma)", "grade": "B", "R": 0.7,
                         "opt_R": None}])
    live = [{"date": "2026-10-19", "tod": "14:45", "setup": "Y (negative gamma)", "grade": "A", "R": -2.1},
            {"date": "2026-10-19", "opened": "2026-10-19T10:00:00", "setup": "Y (negative gamma)", "grade": "A"}]
    df = gl.results(live, rep)
    assert list(df["R"]) == [-0.5, 0.7, -2.1] and list(df["src"]) == ["replay", "replay", "live"]
    assert list(df["regime"]) == ["positive", "positive", "negative"] and df["tod"].iloc[2] == "14:30-close"
    sc = gl.scorecard(df)
    assert sc["n"] == 3 and {r["regime"] for r in sc["by_regime"]} == {"positive", "negative"}


def test_replay_table_gains_new_columns(tmp_path):
    from src import backtest_gex_ideas as bt

    db = tmp_path / "m.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE gex_replay (date TEXT, ticker TEXT, kind TEXT, setup TEXT, R REAL, "
                "PRIMARY KEY (date, ticker, kind, setup)) WITHOUT ROWID")
    bt._schema(con)
    cols = {r[1] for r in con.execute("PRAGMA table_info(gex_replay)")}
    assert {"risk_1c", "opt_R", "pnl"} <= cols


class BodyNotifier(FakeNotifier):
    def __init__(self):
        super().__init__()
        self.bodies = []

    def send(self, subject, body, dedupe_key=None):
        self.bodies.append(body)
        return super().send(subject, body, dedupe_key)


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(str(tmp_path / "ledger.db"))
    yield led
    led.close()


def test_day_summary_shows_sized_gex_and_no_stray_none(ledger):
    engine, _, _ = make_engine(ledger, at(16, 5))
    engine.notifier = BodyNotifier()
    d = TODAY.isoformat()
    ledger.set_kv("gex_ideas_log", [
        {"date": d, "ticker": "SPY", "side": "CALL", "contract": "SPY C", "setup": "Put-wall bounce (positive gamma)",
         "grade": "B", "entry": 1.07, "exit": 1.64, "reason": "TARGET", "pnl": 57.0, "R": 1.36, "qty": 2,
         "pnl_sized": 114.0, "gate": ""},
        {"date": d, "ticker": "SPX", "side": "PUT", "contract": "SPXW P", "setup": "Rejected at gamma flip (negative gamma)",
         "grade": "A", "entry": 7.2, "exit": 0.3, "reason": "STOP", "pnl": -690.0, "R": -1.64, "qty": 0,
         "pnl_sized": 0.0, "gate": "Rejected at gamma flip (negative gamma): last 30 avg -0.80R"}])
    engine.daily_summary(datetime.combine(TODAY, time(16, 5), tzinfo=ET))
    body = engine.notifier.bodies[-1]
    assert "<i>None</i>" not in body and "No bot trades today." in body
    assert "Sized P&amp;L" in body or "Sized P&L" in body
    assert "+114.00" in body and "-633.00" in body and "gate (shadow) flags 1" in body


def test_engine_opens_sized_idea_with_snapshot_and_shadow_gate(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import prof
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(10, 35), settings=S(gex_risk_per_idea=100.0, gex_gate_mode="shadow"))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "C" and x.bid > 0)
    p = prof()
    setup = "Put-wall bounce (positive gamma)"
    idea = gp.Idea("SPY", "ACTIVE", side="CALL", setup=setup, level=p.spot - 0.1, stop=p.spot - 1.0, target=p.spot + 1.0,
                   contract=o.symbol, mid=1.0, ask=1.05, delta=0.4, grade="A", rate=80)
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {"idea": idea, "profile": p} if t == "SPY" else {})
    ledger.set_kv("gex_gate", {"gates": {setup: {"on": False, "n": 40, "exp_R": -0.3}}})
    engine.gex_ideas(at(10, 35), scan=True)
    rec = ledger.get_kv("gex_ideas_open")[0]
    assert rec["risk_1c"] == 50.0 and rec["qty"] == 2 and rec["regime"] == "positive" and rec["rate"] == 80
    assert rec["gate"].startswith(setup) and rec["gate_mode"] == "shadow"      # shadow: flagged, still sized

    engine.s.gex_gate_mode = "enforce"
    ledger.set_kv("gex_ideas_open", [])
    monkeypatch.setattr(ledger, "alert_once", lambda key: True)
    engine.gex_ideas(at(10, 40), scan=True)
    assert ledger.get_kv("gex_ideas_open")[0]["qty"] == 0                      # enforce: tracked at 0 contracts


def test_flip_rules_shadow_tracks_strict_aside_and_strict_mode_swaps_it_in(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import prof
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(10, 35), settings=S(gex_flip_rules="shadow"))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "P" and x.bid > 0)
    p = prof()
    kw = dict(side="PUT", level=100.0, stop=100.5, target=99.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4,
              grade="B", rate=60)
    classic = gp.Idea("SPY", "ACTIVE", setup=gp.CLASSIC_FLIP[0], **kw)
    strict = gp.Idea("SPY", "ACTIVE", setup=gp.STRICT_PUT, **kw)
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {"idea": classic, "profile": p, "strict": strict}
                        if t == "SPY" else {})
    engine.gex_ideas(at(10, 35), scan=True)
    assert [r["setup"] for r in ledger.get_kv("gex_ideas_open")] == [gp.CLASSIC_FLIP[0]]
    assert [r["setup"] for r in ledger.get_kv("gex_strict_open")] == [gp.STRICT_PUT]

    ledger.set_kv("gex_ideas_open", [])
    ledger.set_kv("gex_strict_open", [])
    engine.s.gex_flip_rules = "strict"
    engine.gex_ideas(at(10, 40), scan=True)
    assert [r["setup"] for r in ledger.get_kv("gex_ideas_open")] == [gp.STRICT_PUT]     # classic flip dropped
    assert ledger.get_kv("gex_strict_open") == []


def test_confirm_rules_shadow_tracks_confirmed_aside_and_enforce_drops_unconfirmed(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import bars, prof
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(12, 0), settings=S(gex_confirm_rules="shadow", gex_flip_rules="classic"))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "P" and x.bid > 0)
    p = prof(spot=98.5, flip=99.0, net=-1e6, em=1.0)
    idea = gp.Idea("SPY", "ACTIVE", side="PUT", setup=gp.CLASSIC_FLIP[0], level=99.0, stop=99.25, target=98.0,
                   contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60)
    regime = {"SPY": p, "QQQ": p, "SPX": p}
    b = {"today": bars([99.3, 99.2, 99.1, 98.8, 98.5], start=99.4)}
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {
        "idea": idea if t == "SPY" else gp.Idea(t, "WAIT"), "profile": regime[t], "mtf": b} if t in regime else {})
    engine.gex_ideas(at(12, 0), scan=True)
    assert ledger.get_kv("gex_ideas_open")[0]["confirm"] == ""
    assert [r["setup"] for r in ledger.get_kv("gex_confirm_open")] == [gp.CLASSIC_FLIP[0]]

    regime["SPX"] = prof(spot=7650.0, flip=7600.0)                   # SPX above its flip: indexes disagree
    for k in ("gex_ideas_open", "gex_confirm_open"):
        ledger.set_kv(k, [])
    monkeypatch.setattr(ledger, "alert_once", lambda key: True)
    engine.gex_ideas(at(12, 5), scan=True)
    assert "SPX positive" in ledger.get_kv("gex_ideas_open")[0]["confirm"]   # shadow: traded, verdict recorded
    assert ledger.get_kv("gex_confirm_open") == []

    engine.s.gex_confirm_rules = "enforce"
    ledger.set_kv("gex_ideas_open", [])
    engine.gex_ideas(at(12, 10), scan=True)
    assert ledger.get_kv("gex_ideas_open") == []                     # enforce: unconfirmed flip idea not opened


def test_gex_broker_sends_only_the_confirmed_spy_qqq_put_slice_and_exits_on_the_underlying(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import bars, prof
    from src.strategy import gex_plan as gp

    engine, broker, notifier = make_engine(ledger, at(12, 0), settings=S(gex_broker=True, gex_flip_rules="classic"))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "P" and x.expiry == TODAY and x.bid > 0)
    p = prof(spot=98.5, flip=99.0, net=-1e6, em=1.0)
    idea = gp.Idea("SPY", "ACTIVE", side="PUT", setup=gp.CLASSIC_FLIP[0], level=99.0, stop=99.25, target=98.0,
                   contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60, expiry=TODAY, dte=0)
    regime = {"SPY": p, "QQQ": p, "SPX": p}
    b = {"today": bars([99.3, 99.2, 99.1, 98.8, 98.5], start=99.4)}
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {
        "idea": idea if t == "SPY" else gp.Idea(t, "WAIT"), "profile": regime[t], "mtf": b} if t in regime else {})

    assert gp.broker_filter(idea, p, at(11, 0), "").startswith("outside")
    assert "paper only" in gp.broker_filter(gp.replace(idea, ticker="NVDA"), p, at(12, 0), "")
    assert "paper only" in gp.broker_filter(gp.replace(idea, setup="Put-wall bounce (positive gamma)"), p, at(12, 0), "")
    assert "1DTE" in gp.broker_filter(idea, gp.replace(p, trade_expiry=TODAY + timedelta(days=1), trade_dte=1),
                                      at(12, 0), "")
    assert gp.broker_filter(idea, p, at(12, 0), "x").startswith("not confirmed")

    engine.gex_ideas(at(12, 0), scan=True)
    t = ledger.open_trades()[0]
    assert t["symbol"] == o.symbol and t["notes"].startswith("gex_idea|") and t["qty"] == 2   # 3% of the $10k sleeve / $150
    assert t["direction"] == "bear" and t["underlying_stop"] == 99.25 and t["underlying_target"] == 98.0
    assert [x["side"] for x in broker.submitted] == ["buy"]
    engine.gex_ideas(at(12, 5), scan=True)                           # one broker trade per ticker per day
    assert len(ledger.open_trades()) == 1

    flat = engine.clock.now().replace(hour=15, minute=45)
    assert engine._gex_broker_exit(t, at(12, 10), flat, 98.7) is None
    assert engine._gex_broker_exit(t, at(12, 10), flat, 99.3) == "STOP_LOSS"
    assert engine._gex_broker_exit(t, at(12, 10), flat, 97.9) == "TARGET"
    assert engine._gex_broker_exit(t, flat, flat, 98.7) == "EOD_FLATTEN"

    broker.is_paper = False                                          # never on a live account
    assert engine._gex_broker_enter(gp.replace(idea, ticker="QQQ"), at(12, 15)) is False


def test_gex_broker_off_by_default_sends_nothing(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import bars, prof
    from src.strategy import gex_plan as gp

    engine, broker, _ = make_engine(ledger, at(12, 0), settings=S(gex_flip_rules="classic"))
    p = prof(spot=98.5, flip=99.0, net=-1e6, em=1.0)
    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.expiry == TODAY)
    idea = gp.Idea("SPY", "ACTIVE", side="PUT", setup=gp.CLASSIC_FLIP[0], level=99.0, stop=99.25, target=98.0,
                   contract=o.symbol, ask=1.05, delta=-0.4, grade="B", rate=60)
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {
        "idea": idea if t == "SPY" else gp.Idea(t, "WAIT"), "profile": p,
        "mtf": {"today": bars([99.3, 99.2, 99.1, 98.8, 98.5], start=99.4)}})
    engine.gex_ideas(at(12, 0), scan=True)
    assert ledger.open_trades() == [] and broker.submitted == []
    assert len(ledger.get_kv("gex_ideas_open")) == 1                 # still paper-tracked


def test_market_shock_is_shared_across_engine_runs_for_30_minutes(ledger):
    from src.agents.news_agent import NewsResult

    calls = []

    class News:
        def market_shock(self):
            calls.append(1)
            return NewsResult(ok=False, blocked=True, reason="Market shock: circuit breaker")

    engine, _, _ = make_engine(ledger, at(10, 0))
    engine.news = News()
    assert engine._market_shock().blocked and len(calls) == 1
    again, _, _ = make_engine(ledger, at(10, 20))                     # next run: a new process, same ledger
    again.news = News()
    assert again._market_shock().reason == "Market shock: circuit breaker" and len(calls) == 1
    later, _, _ = make_engine(ledger, at(10, 31))
    later.news = News()
    later._market_shock()
    assert len(calls) == 2


def test_gex_engine_scan_does_not_search_news(ledger, monkeypatch):
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(12, 0))
    seen = []
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: seen.append(n) or {})
    engine.gex_ideas(at(12, 0), scan=True)
    assert seen and all(n is None for n in seen)


class _CountingNews:
    def __init__(self, blocked=False):
        self.calls, self.blocked = 0, blocked

    def check(self, ticker):
        from src.agents.news_agent import NewsResult
        return NewsResult(ok=True)

    def market_shock(self):
        from src.agents.news_agent import NewsResult
        self.calls += 1
        return NewsResult(ok=True, blocked=self.blocked, reason="Market shock: circuit breaker" if self.blocked else "")


def test_entry_gates_do_not_search_news(ledger):
    engine, _, _ = make_engine(ledger, at(10, 0))
    engine.news = _CountingNews(blocked=True)
    assert engine.gates(at(10, 0)).ok and engine.news.calls == 0      # news waits until an order is about to go out
    assert engine._news_block() == "Market shock: circuit breaker" and engine.news.calls == 1


def test_gex_broker_checks_news_right_before_buying(ledger, monkeypatch):
    from tests.test_engine import S
    from src.strategy import gex_plan as gp

    engine, broker, _ = make_engine(ledger, at(12, 0), settings=S(gex_broker=True))
    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.expiry == TODAY and x.bid > 0)
    idea = gp.Idea("SPY", "ACTIVE", side="PUT", setup=gp.CLASSIC_FLIP[0], level=99.0, stop=99.25, target=98.0,
                   contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60, expiry=TODAY, dte=0)
    engine.news = _CountingNews(blocked=True)
    assert engine._gex_broker_enter(idea, at(12, 0)) is False and broker.submitted == []
    assert engine.news.calls == 1
    engine.news = _CountingNews(blocked=False)
    ledger.set_kv("news_market_shock", None)                          # drop the cached block
    assert engine._gex_broker_enter(idea, at(12, 5)) is True and [x["side"] for x in broker.submitted] == ["buy"]


def test_default_settings_skip_losing_setups_in_paper_books(ledger, monkeypatch):
    """2026-12-14: put-wall bounce, flip reclaim and momentum below flip are no longer paper-tracked by default."""
    from src.core.settings import Settings
    from tests.test_engine import S
    from tests.test_gex_plan import prof
    from src.strategy import gex_plan as gp

    off = Settings().gex_paper_off
    assert "Put-wall bounce (positive gamma)" in off and "Rejected at gamma flip (negative gamma)" not in off
    engine, _, _ = make_engine(ledger, at(10, 35), settings=S(gex_paper_off=off))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "C" and x.bid > 0)
    p = prof()
    idea = gp.Idea("SPY", "ACTIVE", side="CALL", setup="Put-wall bounce (positive gamma)", level=p.spot - 0.1,
                   stop=p.spot - 1.0, target=p.spot + 1.0, contract=o.symbol, mid=1.0, ask=1.05, delta=0.4,
                   grade="A", rate=80)
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {"idea": idea, "profile": p} if t == "SPY" else {})
    engine.gex_ideas(at(10, 35), scan=True)
    assert ledger.get_kv("gex_ideas_open") == []


def test_gex_broker_stocks_sends_single_stock_flip_rejection_puts_only(ledger, monkeypatch):
    from tests.test_engine import S
    from tests.test_gex_plan import prof
    from src.strategy import gex_plan as gp

    engine, broker, _ = make_engine(ledger, at(10, 30), settings=S(gex_broker=False, gex_broker_stocks=True,
                                                                     gex_flip_rules="classic"))
    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.bid > 0)
    p = prof(spot=98.5, flip=99.0, net=-1e6, em=1.0)
    idea = gp.Idea("NVDA", "ACTIVE", side="PUT", setup="Rejected at gamma flip (negative gamma)", level=99.0,
                   stop=99.25, target=98.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60,
                   expiry=TODAY + timedelta(days=4), dte=4)

    assert gp.stock_broker_filter(idea, at(10, 30)) == ""
    assert "not a single stock" in gp.stock_broker_filter(gp.replace(idea, ticker="SPY"), at(10, 30))
    assert "paper only" in gp.stock_broker_filter(gp.replace(idea, setup="Put-wall bounce (positive gamma)"), at(10, 30))
    assert "paper only" in gp.stock_broker_filter(gp.replace(idea, side="CALL"), at(10, 30))
    assert "DTE" in gp.stock_broker_filter(gp.replace(idea, dte=14), at(10, 30))
    assert gp.stock_broker_filter(idea, at(9, 40)).startswith("outside")

    monkeypatch.setattr(gp, "FIXED_TICKERS", ["NVDA"])
    monkeypatch.setattr(gp, "analyse", lambda m, n, t, now: {"idea": idea, "profile": p} if t == "NVDA" else {})
    engine.gex_ideas(at(10, 30), scan=True)
    t = ledger.open_trades()[0]
    assert t["underlying"] == "NVDA" and t["symbol"] == o.symbol and t["qty"] == 2   # $300 budget / $150
    assert t["notes"].startswith("gex_idea|Rejected at gamma flip") and t["underlying_stop"] == 99.25

    monkeypatch.setattr(ledger, "alert_once", lambda key: True)       # premium cap: 1 contract above it is skipped
    amd = gp.replace(idea, ticker="AMD")
    engine.s.gex_broker_stock_max_premium = 50.0
    assert engine._gex_broker_enter(amd, at(10, 40), stock=True) is False
    engine.s.gex_broker_stock_max_premium = 300.0
    assert engine._gex_broker_enter(amd, at(10, 40), stock=True) is True

    engine.s.gex_broker_stock_max_open = engine.s.gex_broker_stock_max_per_day = 10
    seen = {}                                                          # entry chases the ask, capped by the premium cap
    real_buy = engine.execution.buy_option
    monkeypatch.setattr(engine.execution, "buy_option", lambda *a, **k: seen.update(k) or real_buy(*a, **k))
    ask = engine._option_bid_ask(amd.contract)[1]
    assert engine._gex_broker_enter(gp.replace(idea, ticker="TSLA"), at(10, 50), stock=True) is True
    assert seen["chase_rounds"] == 3 and seen["requote"] is not None
    assert seen["max_chase_pct"] == pytest.approx(min(0.10, 300.0 / (ask * 100) - 1))
    engine.s.gex_broker_stock_max_premium = ask * 100 * 1.04           # cap 4% above the ask: chase only 4%
    assert engine._gex_broker_enter(gp.replace(idea, ticker="META"), at(10, 55), stock=True) is True
    assert seen["max_chase_pct"] == pytest.approx(0.04)


def test_gex_broker_stocks_respects_max_open(ledger, monkeypatch):
    from tests.test_engine import S
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(10, 30), settings=S(gex_broker_stocks=True, gex_broker_stock_max_open=1))
    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.bid > 0)
    idea = gp.Idea("NVDA", "ACTIVE", side="PUT", setup="Rejected at gamma flip (negative gamma)", level=99.0,
                   stop=99.25, target=98.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60,
                   expiry=TODAY, dte=0)
    assert engine._gex_broker_enter(idea, at(10, 30), stock=True) is True
    assert engine._gex_broker_enter(gp.replace(idea, ticker="AMD"), at(10, 35), stock=True) is False


def test_gex_stock_slice_has_its_own_limits(ledger, monkeypatch):
    from tests.test_engine import S
    from src.strategy import gex_plan as gp

    engine, _, _ = make_engine(ledger, at(10, 30), settings=S(gex_broker_stocks=True, gex_broker_stock_max_per_day=1))
    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.bid > 0)
    idea = gp.Idea("NVDA", "ACTIVE", side="PUT", setup="Rejected at gamma flip (negative gamma)", level=99.0,
                   stop=99.25, target=98.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60,
                   expiry=TODAY, dte=0)
    assert engine._gex_broker_enter(idea, at(10, 30), stock=True) is True
    assert engine._main_counts(TODAY)[:2] == (0, 0)                     # first candle's limits do not see it
    t = ledger.open_trades()[0]
    ledger.update_trade(t["id"], status="CLOSED")
    assert engine._gex_broker_enter(gp.replace(idea, ticker="AMD"), at(10, 35), stock=True) is False   # 1 a day


def _live_engine(ledger, monkeypatch, **settings):
    from tests.test_engine import S
    from tests.test_gex_plan import prof  # noqa: F401
    from src.agents.execution_agent import ExecutionAgent
    from tests.helpers import FakeBroker

    class LiveBroker(FakeBroker):
        name, is_paper = "alpaca_live", False

    engine, paper, notifier = make_engine(ledger, at(10, 30), settings=S(gex_broker_stocks=True, **settings))
    live = LiveBroker(equity=5_000.0)
    engine.live_broker = live
    engine.live_execution = ExecutionAgent(live, wait_seconds=0, poll_seconds=0, sleep=lambda _: None)
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "true")
    engine.status = {"errors": []}
    return engine, paper, live, notifier


def _stock_idea(engine, ticker="NVDA"):
    from src.strategy import gex_plan as gp

    o = next(x for x in engine.market.chain("SPY", TODAY).options if x.put_call == "P" and x.bid > 0)
    return gp.Idea(ticker, "ACTIVE", side="PUT", setup="Rejected at gamma flip (negative gamma)", level=99.0,
                   stop=99.25, target=98.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="B", rate=60,
                   expiry=TODAY + timedelta(days=4), dte=4)


def test_gex_stocks_live_orders_go_to_the_live_account_and_are_managed_there(ledger, monkeypatch):
    engine, paper, live, notifier = _live_engine(ledger, monkeypatch, gex_stocks_live=True)
    idea = _stock_idea(engine)
    assert engine._gex_broker_enter(idea, at(10, 30), stock=True) is True
    t = ledger.open_trades()[0]
    assert t["broker"] == "alpaca_live" and live.submitted and not paper.submitted
    assert any(s.startswith("🚀 LIVE OPENED") for s in notifier.sent)

    engine.reconcile()                                     # held on the live account: stays open, paper untouched
    assert ledger.open_trades() and not engine.status.get("unmanaged_positions")
    engine.manage_exits(at(10, 31), force_reason="MANUAL_FLATTEN")
    assert not ledger.open_trades() and not paper.submitted
    assert live.submitted[-1]["side"] == "sell"


def test_gex_stocks_live_without_the_live_account_sends_nothing(ledger, monkeypatch):
    engine, paper, live, _ = _live_engine(ledger, monkeypatch, gex_stocks_live=True)
    engine.live_broker = engine.live_execution = None              # keys missing: no fallback to paper
    assert engine._gex_broker_enter(_stock_idea(engine), at(10, 30), stock=True) is False
    assert not paper.submitted and not ledger.open_trades()
    assert any("live account is not connected" in e for e in engine.status.get("errors", []))

    engine, paper, live, _ = _live_engine(ledger, monkeypatch, gex_stocks_live=True)
    monkeypatch.setenv("ALLOW_LIVE_TRADING", "false")             # second key off: nothing either
    assert engine._gex_broker_enter(_stock_idea(engine, "AMD"), at(10, 30), stock=True) is False
    assert not live.submitted and not paper.submitted


def test_live_trade_is_never_booked_closed_when_the_live_account_is_missing(ledger, monkeypatch):
    engine, paper, live, _ = _live_engine(ledger, monkeypatch, gex_stocks_live=True)
    assert engine._gex_broker_enter(_stock_idea(engine), at(10, 30), stock=True) is True
    engine.live_broker = engine.live_execution = None
    engine.status = {"errors": []}
    engine.reconcile()
    engine.manage_exits(at(10, 31), force_reason="MANUAL_FLATTEN")
    assert ledger.open_trades()[0]["status"] == "OPEN" and not paper.submitted
    assert any("not connected" in e for e in engine.status["errors"])


def test_live_slice_off_keeps_the_stock_slice_on_paper(ledger, monkeypatch):
    engine, paper, live, _ = _live_engine(ledger, monkeypatch, gex_stocks_live=False)
    assert engine._gex_broker_enter(_stock_idea(engine), at(10, 30), stock=True) is True
    assert ledger.open_trades()[0]["broker"] == "alpaca_paper" and paper.submitted and not live.submitted


def test_open_live_trade_does_not_move_the_main_engine_to_live(ledger):
    from src.app import _effective_broker_name
    from tests.test_engine import S

    ledger.open_trade(trade_date=TODAY.isoformat(), broker="alpaca_live", underlying="NVDA", symbol="X",
                      asset_class="option", direction="bear", qty=1, entry_price=1.0, notes="gex_idea|x")
    assert _effective_broker_name(S(), ledger) == "alpaca_paper"


def test_single_stocks_track_only_rejected_at_flip_index_keeps_all(ledger):
    """2026-12-18: single stocks paper-track only "Rejected at gamma flip*"; SPY/QQQ/SPX keep every setup."""
    from src.core.settings import Settings
    from tests.test_engine import S
    from tests.test_gex_plan import prof
    from src.strategy import gex_plan as gp

    assert Settings().gex_stock_setups == ["Rejected at gamma flip"]
    engine, _, _ = make_engine(ledger, at(10, 35), settings=S(gex_paper_off=[]))
    chain = engine.market.chain("SPY", TODAY)
    o = next(x for x in chain.options if x.put_call == "P" and x.bid > 0)
    p = prof()
    book = []
    for tk, setup in (("SPY", "Call-wall fade (positive gamma)"), ("AAPL", "Call-wall fade (positive gamma)"),
                      ("MSFT", "Rejected at gamma flip (negative gamma)"),
                      ("NVDA", "Rejected at gamma flip, confirmed (negative gamma)")):
        idea = gp.Idea(tk, "ACTIVE", side="PUT", setup=setup, level=p.spot + 0.1, stop=p.spot + 1.0,
                       target=p.spot - 1.0, contract=o.symbol, mid=1.0, ask=1.05, delta=-0.4, grade="A", rate=80)
        engine._gex_open(idea, p, at(10, 35), book, {}, "t")
    assert {r["ticker"] for r in book} == {"SPY", "MSFT", "NVDA"}
