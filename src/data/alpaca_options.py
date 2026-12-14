"""Option chains from Alpaca: the fallback when the Schwab login has lapsed.

Two read-only calls with the bot's own Alpaca API keys (no weekly browser login):
  - data API  /v1beta1/options/snapshots/{underlying}: bid / ask, last, greeks, IV, today's volume
  - trading API /v2/options/contracts: open interest (previous day, like Schwab's)

Stocks and ETFs only: Alpaca has no index options (SPX, XSP). The free "indicative" feed's quotes are estimates
rather than the real exchange quotes, which is fine for GEX levels but a little off for paper fills; set
ALPACA_OPTIONS_FEED=opra with a paid Alpaca data plan for the real quotes.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..core.clock import ET
from .models import MarketDataUnavailable, OptionChain, OptionQuote, parse_occ

DATA_URL = "https://data.alpaca.markets/v1beta1/options/snapshots/{symbol}"
PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
STRIKE_WINDOW = 0.15      # ask Alpaca for strikes within +-15% of spot, then keep the nearest STRIKE_COUNT
STRIKE_COUNT = 40         # strikes per expiry, as many as the Schwab chain request returns
MAX_PAGES = 20
RATE = 0.04               # risk-free rate for the Black-Scholes gamma fill
MIN_YEARS = 15 / (365 * 24 * 60)   # floor time to expiry at 15 minutes so 0DTE gamma stays finite


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if v != v else v


class AlpacaOptionChains:
    def __init__(self, api_key: str, secret: str, feed: str = "indicative", trading_url: str = PAPER_TRADING_URL,
                 session: requests.Session | None = None):
        self.feed = feed
        self.trading_url = trading_url.rstrip("/")
        self.http = session or requests.Session()
        if session is None:   # GETs only, so retrying a dropped connection is safe
            retry = Retry(total=3, connect=3, read=3, status=0, other=0, backoff_factor=0.5,
                          allowed_methods=frozenset({"GET"}), raise_on_status=False)
            self.http.mount("https://", HTTPAdapter(max_retries=retry))
        self.headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}

    def _pages(self, url: str, params: dict, key: str):
        token = None
        for _ in range(MAX_PAGES):
            q = dict(params, **({"page_token": token} if token else {}))
            resp = self.http.get(url, headers=self.headers, params=q, timeout=20)
            if resp.status_code != 200:
                raise MarketDataUnavailable(f"Alpaca GET {url} -> {resp.status_code}: {resp.text[:200]}")
            body = resp.json() or {}
            yield body.get(key) or ({} if key == "snapshots" else [])
            token = body.get("next_page_token")
            if not token:
                return

    def open_interest(self, symbol: str, lo: float, hi: float, from_date: date, to_date: date) -> dict[str, int]:
        params = {"underlying_symbols": symbol, "status": "active", "limit": 10000,
                  "expiration_date_gte": from_date.isoformat(), "expiration_date_lte": to_date.isoformat(),
                  "strike_price_gte": f"{lo:.2f}", "strike_price_lte": f"{hi:.2f}"}
        out: dict[str, int] = {}
        for page in self._pages(f"{self.trading_url}/v2/options/contracts", params, "option_contracts"):
            for c in page:
                out[c.get("symbol", "")] = int(_num(c.get("open_interest")))
        return out

    def option_chain(self, symbol: str, from_date: date, to_date: date, spot: float,
                     strike_count: int = STRIKE_COUNT) -> OptionChain:
        if spot <= 0:
            raise MarketDataUnavailable(f"No spot price for the Alpaca {symbol} chain")
        lo, hi = spot * (1 - STRIKE_WINDOW), spot * (1 + STRIKE_WINDOW)
        params = {"feed": self.feed, "limit": 1000,
                  "expiration_date_gte": from_date.isoformat(), "expiration_date_lte": to_date.isoformat(),
                  "strike_price_gte": f"{lo:.2f}", "strike_price_lte": f"{hi:.2f}"}
        snaps: dict[str, dict] = {}
        for page in self._pages(DATA_URL.format(symbol=symbol), params, "snapshots"):
            snaps.update(page)
        if not snaps:
            raise MarketDataUnavailable(f"Empty Alpaca option chain for {symbol}")
        oi = self.open_interest(symbol, lo, hi, from_date, to_date)
        options = nearest_strikes(parse_snapshots(symbol, snaps, oi, from_date), spot, strike_count)
        fill_greeks(options, spot, datetime.now(ET))
        return OptionChain(symbol, spot, options)


def parse_snapshots(underlying: str, snaps: dict[str, dict], oi: dict[str, int], today: date) -> list[OptionQuote]:
    """Snapshots -> OptionQuotes. Volume counts only when the daily bar is today's (else 0, as Schwab shows)."""
    options = []
    for occ, s in snaps.items():
        parsed = parse_occ(occ)
        if not parsed:
            continue
        _root, expiry, pc, strike = parsed
        quote, trade, greeks = s.get("latestQuote") or {}, s.get("latestTrade") or {}, s.get("greeks") or {}
        day = s.get("dailyBar") or {}
        options.append(OptionQuote(
            symbol=occ, underlying=underlying, expiry=expiry, strike=strike, put_call=pc,
            bid=_num(quote.get("bp")), ask=_num(quote.get("ap")),
            delta=_num(greeks.get("delta")), gamma=_num(greeks.get("gamma")),
            theta=_num(greeks.get("theta")), vega=_num(greeks.get("vega")),
            iv=_num(s.get("impliedVolatility")), open_interest=oi.get(occ, 0),
            volume=int(_num(day.get("v"))) if str(day.get("t", ""))[:10] == today.isoformat() else 0, last=_num(trade.get("p")),
        ))
    return options


def nearest_strikes(options: list[OptionQuote], spot: float, count: int) -> list[OptionQuote]:
    """Keep the `count` strikes closest to spot in each expiry (what Schwab's strikeCount returns)."""
    keep: set[tuple[date, float]] = set()
    for exp in {o.expiry for o in options}:
        strikes = sorted({o.strike for o in options if o.expiry == exp}, key=lambda k: abs(k - spot))[:count]
        keep.update((exp, k) for k in strikes)
    return [o for o in options if (o.expiry, o.strike) in keep]


# ------------------------------------------------------------------ Black-Scholes fill for missing greeks
def _pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _years(expiry: date, now: datetime) -> float:
    close = datetime.combine(expiry, time(16, 0), ET)
    return max((close - now).total_seconds() / (365 * 24 * 3600), MIN_YEARS)


def bs_price(spot: float, strike: float, t: float, iv: float, pc: str) -> float:
    d1 = (math.log(spot / strike) + (RATE + iv * iv / 2) * t) / (iv * math.sqrt(t))
    d2 = d1 - iv * math.sqrt(t)
    if pc == "C":
        return spot * _cdf(d1) - strike * math.exp(-RATE * t) * _cdf(d2)
    return strike * math.exp(-RATE * t) * _cdf(-d2) - spot * _cdf(-d1)


def implied_vol(price: float, spot: float, strike: float, t: float, pc: str) -> float:
    """Bisection on the Black-Scholes price; 0 when the price is below intrinsic or above any sane IV."""
    lo, hi = 0.01, 5.0
    if not (bs_price(spot, strike, t, lo, pc) <= price <= bs_price(spot, strike, t, hi, pc)):
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bs_price(spot, strike, t, mid, pc) < price else (lo, mid)
    return (lo + hi) / 2


def fill_greeks(options: list[OptionQuote], spot: float, now: datetime) -> None:
    """Alpaca leaves greeks out for some contracts (e.g. same-day expiries outside market hours). Fill gamma and
    delta from Black-Scholes: Alpaca's IV when it has one, else the IV implied by the mid price."""
    for o in options:
        if o.gamma > 0 or o.mid <= 0 or spot <= 0:
            continue
        t = _years(o.expiry, now)
        iv = o.iv or implied_vol(o.mid, spot, o.strike, t, o.put_call)
        if iv <= 0:
            continue
        d1 = (math.log(spot / o.strike) + (RATE + iv * iv / 2) * t) / (iv * math.sqrt(t))
        o.iv, o.gamma = iv, _pdf(d1) / (spot * iv * math.sqrt(t))
        o.delta = o.delta or (_cdf(d1) if o.put_call == "C" else _cdf(d1) - 1)
