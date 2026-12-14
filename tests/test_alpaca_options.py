from datetime import date

import pytest

from src.data.alpaca_options import AlpacaOptionChains, nearest_strikes, parse_snapshots
from src.data.market import MarketData
from src.data.models import MarketDataUnavailable, OptionChain

TODAY = date(2026, 12, 14)
SNAP = {"latestQuote": {"bp": 3.77, "ap": 3.78}, "latestTrade": {"p": 3.85},
        "greeks": {"delta": 0.5031, "gamma": 0.0422, "theta": -1.92, "vega": 0.146}, "impliedVolatility": 0.258,
        "dailyBar": {"t": "2026-12-14T05:00:00Z", "v": 6103}}


class FakeResp:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.text = body, status, str(body)

    def json(self):
        return self.body


class FakeHttp:
    """Two snapshot pages and one contracts page, like Alpaca's paging."""
    def __init__(self, snaps_status=200):
        self.calls, self.snaps_status = [], snaps_status

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        if "contracts" in url:
            return FakeResp({"option_contracts": [{"symbol": "SPY261215C00700000", "open_interest": 223},
                                                  {"symbol": "SPY261215P00700000", "open_interest": None}]})
        if self.snaps_status != 200:
            return FakeResp({"message": "forbidden"}, self.snaps_status)
        if not params.get("page_token"):
            return FakeResp({"snapshots": {"SPY261215C00700000": SNAP}, "next_page_token": "p2"})
        return FakeResp({"snapshots": {"SPY261215P00700000": {"latestQuote": {"bp": 3.1, "ap": 3.2}}},
                         "next_page_token": None})


def test_parse_snapshots_maps_greeks_oi_and_todays_volume():
    o = parse_snapshots("SPY", {"SPY261215C00700000": SNAP}, {"SPY261215C00700000": 223}, TODAY)[0]
    assert (o.strike, o.put_call, o.expiry) == (700.0, "C", date(2026, 12, 15))
    assert (o.bid, o.ask, o.gamma, o.open_interest, o.volume, o.last) == (3.77, 3.78, 0.0422, 223, 6103, 3.85)
    stale = parse_snapshots("SPY", {"SPY261215C00700000": SNAP}, {}, date(2026, 12, 15))[0]
    assert stale.volume == 0 and stale.open_interest == 0


def test_chain_pages_and_merges_open_interest():
    http = FakeHttp()
    chain = AlpacaOptionChains("k", "s", session=http).option_chain("SPY", TODAY, date(2026, 12, 21), 700.0)
    assert chain.spot == 700.0 and len(chain.options) == 2
    oi = {o.symbol: o.open_interest for o in chain.options}
    assert oi == {"SPY261215C00700000": 223, "SPY261215P00700000": 0}
    snap_calls = [p for u, p in http.calls if "snapshots" in u]
    assert len(snap_calls) == 2 and snap_calls[0]["feed"] == "indicative"
    assert float(snap_calls[0]["strike_price_gte"]) == pytest.approx(595.0)


def test_chain_errors_fail_closed():
    with pytest.raises(MarketDataUnavailable):
        AlpacaOptionChains("k", "s", session=FakeHttp(403)).option_chain("SPY", TODAY, TODAY, 700.0)
    with pytest.raises(MarketDataUnavailable):
        AlpacaOptionChains("k", "s", session=FakeHttp()).option_chain("SPY", TODAY, TODAY, 0.0)


def test_nearest_strikes_per_expiry():
    snaps = {f"SPY261215C00{k:03d}000": SNAP for k in range(690, 711)}
    opts = nearest_strikes(parse_snapshots("SPY", snaps, {}, TODAY), 700.2, 3)
    assert sorted(o.strike for o in opts) == [699.0, 700.0, 701.0]


# ------------------------------------------------------------------ MarketData.chain fallback
class DownSchwab:
    def option_chain(self, *a, **k):
        raise MarketDataUnavailable("Schwab token refresh failed (400)")


class UpSchwab:
    def option_chain(self, symbol, *a, **k):
        return OptionChain(symbol, 700.0, [])


class FakeAlpacaBars:
    def latest(self, symbols):
        return {s: (700.0, None) for s in symbols}


class FakeAlpacaChains:
    def __init__(self):
        self.calls = []

    def option_chain(self, symbol, from_date, to_date, spot):
        self.calls.append((symbol, spot))
        return OptionChain(symbol, spot, [])


def test_market_chain_falls_back_to_alpaca_when_schwab_is_down():
    alp = FakeAlpacaChains()
    md = MarketData(DownSchwab(), FakeAlpacaBars(), None, alp)
    chain = md.chain("SPY", TODAY)
    assert chain.source == "alpaca" and alp.calls == [("SPY", 700.0)]
    assert md.health["chains:fallback"] == "alpaca" and "error" in md.health["chains:schwab"]


def test_market_chain_prefers_schwab_and_never_falls_back_for_index_options():
    alp = FakeAlpacaChains()
    assert MarketData(UpSchwab(), FakeAlpacaBars(), None, alp).chain("SPY", TODAY).source == "schwab"
    down = MarketData(DownSchwab(), FakeAlpacaBars(), None, alp)
    for index in ("SPX", "XSP"):
        with pytest.raises(MarketDataUnavailable, match="no fallback"):
            down.chain(index, TODAY)
    assert alp.calls == []
    with pytest.raises(MarketDataUnavailable, match="Schwab token"):
        MarketData(DownSchwab(), None, None, None).chain("SPY", TODAY)


def test_fill_greeks_recovers_gamma_from_the_mid_price():
    from datetime import datetime

    from src.core.clock import ET
    from src.data.alpaca_options import bs_price, fill_greeks
    from src.data.models import OptionQuote

    now = datetime(2026, 12, 14, 10, 0, tzinfo=ET)
    t = (6 * 3600 + 24 * 3600) / (365 * 24 * 3600)          # to Dec 15 16:00
    px = round(bs_price(700.0, 700.0, t, 0.25, "C"), 2)
    o = OptionQuote("SPY261215C00700000", "SPY", date(2026, 12, 15), 700.0, "C", px - 0.01, px + 0.01)
    fill_greeks([o], 700.0, now)
    assert o.iv == pytest.approx(0.25, abs=0.01) and 0.03 < o.gamma < 0.06 and 0.45 < o.delta < 0.6
    keep = OptionQuote("SPY261215C00700000", "SPY", date(2026, 12, 15), 700.0, "C", 3.7, 3.8, gamma=0.04)
    fill_greeks([keep], 700.0, now)
    assert keep.gamma == 0.04
