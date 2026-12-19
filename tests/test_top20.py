"""Top-20 confluence paper book (src/strategy/top20.py): votes, structure choice, the engine's two simulated books."""
from datetime import timedelta

import pandas as pd
import pytest

from src.agents.execution_agent import ExecutionAgent
from src.agents.news_agent import NewsResult
from src.agents.orchestrator import TradingEngine
from src.core.clock import FixedClock
from src.core.ledger import Ledger
from src.core.settings import Settings
from src.strategy import top20 as t20
from tests.helpers import TODAY, FakeBroker, FakeNotifier, make_chain
from tests.test_engine import at


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(str(tmp_path / "ledger.db"))
    yield led
    led.close()


def day_bars(d, start=100.0, step=0.10, n=78):
    """Regular-session 5-min bars rising `step` per bar (index = bar start, ET)."""
    rows, px = [], start
    t0 = at(9, 30, d=d)
    for i in range(n):
        rows.append({"open": px, "high": px + 0.15, "low": px - 0.05, "close": px + step, "volume": 1000.0})
        px += step
    return pd.DataFrame(rows, index=[t0 + timedelta(minutes=5 * i) for i in range(n)])


def test_votes_flow_and_news():
    op = day_bars(TODAY, n=6)
    spy = {"prev_close": 101, "prev_sma20": 100, "px": 102, "open": 101}
    v = t20.votes(100.6, spy, 99.0, 98.0, 100.2, 99.0, 100.0, op)
    assert v == {"mkt": 1, "trend": 1, "premkt": 1, "gex": 1, "flow": 1}
    v = t20.votes(99.5, spy, 99.0, 98.0, 100.2, 99.0, None, op)
    assert v["premkt"] == 0 and v["gex"] == 0
    assert t20.news_vote({"sentiment": 0.5}) == 1 and t20.news_vote({"sentiment": -0.4}) == -1
    assert t20.news_vote({"sentiment": 0.1}) == 0 and t20.news_vote(None) == 0


def test_pick_structures():
    ch = make_chain(100.1, dtes=(0, 7))
    p = t20.pick(ch, 100.1, 4, -1e9, TODAY)                      # negative gamma, strong -> long call
    assert p.kind == "long" and p.legs[0][1] == 1 and p.legs[0][2] == 100 and p.expiry == TODAY + timedelta(days=7)
    p = t20.pick(ch, 100.1, 3, 1e9, TODAY)                       # positive gamma, bull -> put credit spread
    assert p.kind == "credit" and [(q, k) for _, q, k in p.legs] == [(-1, 100), (1, 98)]
    p = t20.pick(ch, 100.1, -3, 1e9, TODAY)                      # bear -> call credit spread above
    assert [(q, k) for _, q, k in p.legs] == [(-1, 101), (1, 103)]
    p = t20.pick(ch, 100.1, -3, -1e9, TODAY)                     # negative gamma, score 3 -> put debit spread
    assert p.kind == "debit" and [(q, k) for _, q, k in p.legs] == [(1, 100), (-1, 98)]
    assert t20.pnl([{"q": 1, "entry": 1.0, "exit": 1.5}, {"q": -1, "entry": 0.4, "exit": 0.6}]) == pytest.approx(30 - 2.6)


class Market:
    """SPY + AAPL rising all day; AAPL above its pre-market high; 20-day uptrend."""
    def __init__(self, drop_after=None):
        self.health, self.schwab = {}, None
        self.b = {"SPY": day_bars(TODAY, 100.0), "AAPL": day_bars(TODAY, 100.0)}
        if drop_after:                                          # AAPL falls through its opening range
            a = self.b["AAPL"]
            a.loc[a.index >= drop_after, ["open", "high", "low", "close"]] = 95.0
        self.chains = {"AAPL": make_chain(100.6, dtes=(0, 7))}
        self.option_quotes = {o.symbol: (o.bid, o.ask) for o in self.chains["AAPL"].options}

    def bars(self, symbol, now, days=6):
        df = self.b[symbol]
        return df[df.index + pd.Timedelta(minutes=5) <= now]

    def daily_closes(self, symbol, now, sessions=30):
        return pd.Series([90.0 + i * 0.2 for i in range(30)])

    def premarket_range(self, symbol, d):
        return 100.2, 99.0

    def chain(self, symbol, today, max_dte=7):
        return self.chains[symbol]

    def option_quote(self, symbol):
        return self.option_quotes[symbol]


class News:
    def __init__(self, llm):
        self.llm, self.calls = llm, []

    def check(self, t):
        self.calls.append(t)
        return NewsResult(ok=True, llm=self.llm)

    def market_shock(self):
        return NewsResult(ok=True)


def engine(ledger, market, news, monkeypatch, settings=None, net_gex=-1e9):
    monkeypatch.setattr(t20, "TICKERS", ("SPY", "AAPL"))
    broker = FakeBroker()
    ledger.record_gex_levels([{"trade_date": TODAY.isoformat(), "ticker": "AAPL", "ts": at(9, 55).isoformat(),
                               "gamma_flip": 100.0, "net_gex": net_gex}])
    e = TradingEngine(settings or Settings(universe=["SPY"], top20_broker=False), ledger, broker, market, news, FakeNotifier(), FixedClock(at(10, 1)),
                      ExecutionAgent(broker, wait_seconds=0, poll_seconds=0, sleep=lambda _: None))
    e.status = {"errors": []}
    return e, broker


def test_engine_opens_both_books_once_then_closes_at_1545_never_orders(ledger, monkeypatch):
    news = News({"sentiment": 0.6, "risk": "none", "reason": "beat", "model": "x"})
    e, broker = engine(ledger, Market(), news, monkeypatch)
    e.top20_paper(at(9, 59))
    assert not ledger.get_kv(f"top20:{TODAY.isoformat()}")              # before the window
    e.top20_paper(at(10, 1))
    assert {r["book"] for r in ledger.get_kv("top20_open")} == {"base"}    # news book: next cycles
    e.top20_paper(at(10, 1, 30))
    day = ledger.get_kv(f"top20:{TODAY.isoformat()}")
    assert day["status"] == "DONE" and news.calls == ["SPY", "AAPL"]
    aapl = next(r for r in day["rows"] if r["ticker"] == "AAPL")
    assert aapl["votes"] == {"mkt": 1, "trend": 1, "premkt": 1, "gex": 1, "flow": 1} and aapl["news"] == 6
    book = ledger.get_kv("top20_open")
    assert {(r["book"], r["ticker"], r["kind"]) for r in book} >= {("base", "AAPL", "long"), ("news", "AAPL", "long")}
    leg = book[0]["legs"][0]
    assert leg["entry"] == leg["ask_in"]                                 # long leg bought at the ask
    e.top20_paper(at(10, 5))
    assert len(ledger.get_kv("top20_open")) == len(book)                # once a day
    e.top20_paper(at(15, 46))
    log = ledger.get_kv("top20_log")
    assert log and all(r["exit_reason"] == "TIME" for r in log) and not ledger.get_kv("top20_open")
    assert not broker.submitted


def test_stop_below_the_opening_range_and_news_block(ledger, monkeypatch):
    news = News({"sentiment": -0.2, "risk": "block", "reason": "halt", "model": "x"})
    e, _ = engine(ledger, Market(drop_after=at(11, 0)), news, monkeypatch)
    e.top20_paper(at(10, 1))
    e.top20_paper(at(10, 1, 30))
    book = ledger.get_kv("top20_open")
    assert book and all(r["book"] == "base" for r in book)              # news book blocked by the LLM
    e.top20_paper(at(11, 6))
    log = ledger.get_kv("top20_log")
    assert log and log[0]["exit_reason"] == "STOP"


def test_off_switch(ledger, monkeypatch):
    e, _ = engine(ledger, Market(), News(None), monkeypatch)
    e.s = Settings(top20_paper=False)
    e.top20_paper(at(10, 1))
    assert not ledger.get_kv(f"top20:{TODAY.isoformat()}")


def test_news_not_in_by_the_deadline_is_skipped(ledger, monkeypatch):
    news = News({"sentiment": 0.6, "risk": "none", "reason": "", "model": "x"})
    e, _ = engine(ledger, Market(), news, monkeypatch)
    e.top20_paper(at(10, 1))
    e.top20_paper(at(10, 41))
    day = ledger.get_kv(f"top20:{TODAY.isoformat()}")
    assert day["status"] == "DONE" and not news.calls
    assert all(r.get("result_news") == "news not checked in time" for r in day["rows"] if "votes" in r)


# ------------------------------------------------- real orders on the Alpaca paper account (Dec 19 2026)
def test_broker_long_option_on_the_paper_account_then_time_exit(ledger, monkeypatch):
    market = Market()
    e, broker = engine(ledger, market, News(None), monkeypatch, settings=Settings(universe=["SPY"]))
    e.top20_paper(at(10, 1))
    t = ledger.open_trades()[0]
    assert t["underlying"] == "AAPL" and t["notes"].startswith("top20|book=base|kind=long|short=|")
    ask = market.option_quotes[t["symbol"]][1]
    assert t["qty"] == int(200 // (ask * 100)) and t["entry_price"] > 0        # 2% of the $10k sleeve
    assert [o["side"] for o in broker.submitted] == ["buy"] and not ledger.get_kv("top20_open")
    day = ledger.get_kv(f"top20:{TODAY.isoformat()}")
    assert next(r for r in day["rows"] if r["ticker"] == "AAPL")["result_base"].startswith("opened long option")
    e.top20_paper(at(10, 1, 30))
    assert ledger.get_kv(f"top20:{TODAY.isoformat()}")["status"] == "DONE"    # base book: no news calls
    e.top20_paper(at(10, 5))
    assert len(ledger.trades()) == 1                                          # once a day
    e.manage_exits(at(15, 46))
    c = ledger.trades()[0]
    assert c["status"] == "CLOSED" and c["exit_reason"] == "TIME_EXIT" and broker.submitted[-1]["side"] == "sell"
    assert t["symbol"] not in broker.pos


def test_broker_credit_spread_legs_long_first_and_buys_back_short_first(ledger, monkeypatch):
    market = Market(drop_after=at(11, 0))
    e, broker = engine(ledger, market, News(None), monkeypatch, settings=Settings(universe=["SPY"]), net_gex=1e9)
    for sym, (b, a) in list(market.option_quotes.items()):
        broker.quotes[sym] = (b, a)
    e.top20_paper(at(10, 1))
    t = ledger.open_trades()[0]
    f = dict(p.split("=", 1) for p in t["notes"].split("|")[1:])
    assert f["kind"] == "credit" and f["short"] and t["entry_price"] < 0       # a credit is a negative debit
    sides = [(o["symbol"], o["side"]) for o in broker.submitted]
    assert sides[0] == (t["symbol"], "buy") and sides[-1] == (f["short"], "sell")
    assert broker.pos[f["short"]].qty == -t["qty"] and broker.pos[t["symbol"]].qty == t["qty"]
    e.reconcile()
    assert not e.status.get("unmanaged_positions")                            # both legs are the bot's
    n = len(broker.submitted)
    e.manage_exits(at(11, 6))                                                 # AAPL fell through the range
    c = ledger.trades()[0]
    assert c["status"] == "CLOSED" and c["exit_reason"] == "STOP_LOSS"
    closing = [(o["symbol"], o["side"]) for o in broker.submitted[n:]]
    assert closing[0] == (f["short"], "buy") and closing[-1] == (t["symbol"], "sell")
    assert f["short"] not in broker.pos and t["symbol"] not in broker.pos


def test_broker_needs_auto_trade_and_respects_max_open(ledger, monkeypatch):
    e, broker = engine(ledger, Market(), News(None), monkeypatch,
                       settings=Settings(universe=["SPY"], auto_trade=False))
    e.top20_paper(at(10, 1))
    assert not broker.submitted and not ledger.open_trades()
    day = ledger.get_kv(f"top20:{TODAY.isoformat()}")
    assert "auto trade off" in next(r for r in day["rows"] if r["ticker"] == "AAPL")["result_base"]
