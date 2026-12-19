"""Market data facade used by the live engine.

Bars: Schwab price history first, Alpaca (IEX feed) as fallback.
Option chains / greeks / open interest: Schwab first; when the Schwab login has lapsed, Alpaca's option snapshots
(stocks and ETFs only - no SPX / XSP index options there). Chains from the fallback have chain.source = "alpaca".
Any failure raises MarketDataUnavailable so the engine blocks new entries (fails closed).
"""
from __future__ import annotations

import logging
import time
from datetime import date, datetime, time as dtime, timedelta

import pandas as pd

from ..core.clock import ET, market_close_dt, market_open_dt, previous_trading_day
from ..core.settings import DATA_SYMBOL, GEX_PROXY, OPTIONS_ONLY, VOLUME_PROXY, env
from ..strategy.gex import GexResult
from .alpaca_options import AlpacaOptionChains
from .models import MarketDataUnavailable, OptionChain, to_schwab_symbol
from .schwab import SchwabClient

log = logging.getLogger(__name__)
BAR_MINUTES = 5
BAR_SETTLE_SECONDS = 20   # a bar fetched sooner after its close may not be final yet (see bars())


def regular_session(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    t = df.index.time
    keep = (t >= datetime.strptime("09:30", "%H:%M").time()) & (t < datetime.strptime("16:00", "%H:%M").time())
    return df[keep]


def with_proxy_volume(df: pd.DataFrame, proxy: pd.DataFrame) -> pd.DataFrame:
    """Index bars (XSP) carry no volume; use the proxy's volume of the same 5-minute bar (0 when missing)."""
    out = df.copy()
    out["volume"] = proxy["volume"].reindex(out.index).fillna(0.0) if not proxy.empty else 0.0
    return out


def closed_bars(df: pd.DataFrame, now: datetime, minutes: int = BAR_MINUTES) -> pd.DataFrame:
    """Drop the bar that is still forming (bar start + length > now)."""
    if df.empty:
        return df
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


class AlpacaBars:
    def __init__(self, api_key: str, secret: str, feed: str = "iex"):
        from alpaca.data.historical.stock import StockHistoricalDataClient

        from ..brokers.alpaca import harden_session

        self.client = harden_session(StockHistoricalDataClient(api_key, secret))
        self.feed = feed

    def bars(self, symbol: str, start: datetime, end: datetime, minutes: int = BAR_MINUTES) -> pd.DataFrame:
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        req = StockBarsRequest(
            symbol_or_symbols=symbol, timeframe=TimeFrame(minutes, TimeFrameUnit.Minute),
            start=start, end=end, feed=DataFeed(self.feed), adjustment=Adjustment.RAW,
        )
        df = self.client.get_stock_bars(req).df
        if df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(ET)
        return df[["open", "high", "low", "close", "volume"]].astype(float)

    def latest(self, symbols: list[str]) -> dict[str, tuple[float, datetime]]:
        """Latest trade price and time per symbol."""
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockLatestTradeRequest

        trades = self.client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbols,
                                                                            feed=DataFeed(self.feed)))
        return {s: (float(t.price), t.timestamp.astimezone(ET)) for s, t in trades.items() if t and t.price}


class MarketData:
    def __init__(self, schwab: SchwabClient | None, alpaca: AlpacaBars | None = None, gexbot=None,
                 alpaca_options: AlpacaOptionChains | None = None):
        self.schwab = schwab
        self.alpaca = alpaca
        self.gexbot = gexbot
        self.alpaca_options = alpaca_options
        self._cache: dict[tuple, tuple[float, object]] = {}
        self.health: dict[str, str] = {}

    def option_trades_source(self):
        """Historical option trades with OPRA conditions (Alpaca), or None without Alpaca keys."""
        if self.alpaca_options is None:
            return None
        from .opra_flow import AlpacaOptionTrades
        return AlpacaOptionTrades.from_chains(self.alpaca_options)

    @classmethod
    def from_env(cls, store) -> "MarketData":
        from .gexbot import GexbotClient
        from .schwab import SchwabTokenStore

        alpaca = alpaca_options = None
        key, secret = env("APCA_API_KEY_ID"), env("APCA_API_SECRET_KEY")
        if key and secret:
            alpaca = AlpacaBars(key, secret, env("ALPACA_DATA_FEED", "iex"))
            alpaca_options = AlpacaOptionChains(key, secret, env("ALPACA_OPTIONS_FEED", "indicative"))
        gexbot = GexbotClient()
        return cls(SchwabClient(SchwabTokenStore(store)), alpaca, gexbot if gexbot.configured else None,
                   alpaca_options)

    def _cached(self, key: tuple, ttl: float, fn):
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        value = fn()
        self._cache[key] = (time.time(), value)
        return value

    def premarket_range(self, symbol: str, d) -> tuple[float | None, float | None]:
        """(high, low) of the 04:00-09:30 ET pre-market from Alpaca 5-min bars: SIP (free once 15 min old), else IEX.
        (None, None) when unavailable. Cached for the day."""
        def fetch():
            if self.alpaca is None:
                return None, None
            from alpaca.data.enums import Adjustment, DataFeed
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
            a = datetime.combine(d, dtime(4, 0), ET)
            b = datetime.combine(d, dtime(9, 30), ET)
            for feed in ("sip", "iex"):
                try:
                    df = self.alpaca.client.get_stock_bars(StockBarsRequest(
                        symbol_or_symbols=symbol, timeframe=TimeFrame(5, TimeFrameUnit.Minute), start=a, end=b,
                        feed=DataFeed(feed), adjustment=Adjustment.RAW)).df
                except Exception as exc:  # noqa: BLE001 - next feed
                    log.info("pre-market bars %s (%s): %s", symbol, feed, exc)
                    continue
                if not df.empty:
                    return float(df["high"].max()), float(df["low"].min())
            return None, None
        return self._cached(("premarket", symbol, d), 86400, fetch)

    def daily_closes(self, symbol: str, now: datetime, sessions: int = 30) -> pd.Series:
        """Regular-session close of each of the last `sessions` completed days (cached for the day)."""
        def fetch():
            yesterday = previous_trading_day(now.date())
            df = self._fetch_bars(symbol, yesterday, sessions, market_close_dt(yesterday))
            return df.groupby(df.index.date)["close"].last()
        return self._cached(("daily", symbol, now.date()), 86400, fetch)

    def session_bars(self, symbol: str, now: datetime, sessions: int = 60) -> pd.DataFrame:
        """Closed 5-minute regular-session bars of the last `sessions` completed days, today excluded (cached for
        the day: the time machine's pool, src/strategy/timemachine.py)."""
        def fetch():
            yesterday = previous_trading_day(now.date())
            return self._fetch_bars(symbol, yesterday, sessions, market_close_dt(yesterday))
        return self._cached(("session_bars", symbol, sessions, now.date()), 86400, fetch)

    def bars(self, symbol: str, now: datetime, days: int = 6) -> pd.DataFrame:
        """Closed 5-minute regular-session bars for today and the prior `days` sessions."""
        bar_slot = int(now.timestamp() // (BAR_MINUTES * 60))
        key = ("bars", symbol, days, bar_slot)
        df = self._cached(key, 300,
                          lambda: self._fetch_bars(symbol, now.date(), days, min(now, market_close_dt(now.date()))))
        if self._bar_unsettled(df, now, bar_slot):
            self._cache.pop(key, None)        # refetch next call instead of keeping a stale slot for 5 minutes
        if symbol in VOLUME_PROXY:  # the volume-spike filter needs volume: XSP takes SPY's
            df = with_proxy_volume(df, self.bars(VOLUME_PROXY[symbol], now, days))
        return df

    @staticmethod
    def _bar_unsettled(df: pd.DataFrame, now: datetime, bar_slot: int) -> bool:
        """During the session: fetched within BAR_SETTLE_SECONDS of a bar's close (the vendor may still be
        finalising it), or the bar that just closed is missing."""
        d = now.date()
        slot_start = bar_slot * BAR_MINUTES * 60
        if not market_open_dt(d).timestamp() + BAR_MINUTES * 60 <= slot_start <= market_close_dt(d).timestamp():
            return False
        if now.timestamp() - slot_start < BAR_SETTLE_SECONDS:
            return True
        return df.empty or df.index[-1].timestamp() < slot_start - BAR_MINUTES * 60

    def _fetch_bars(self, symbol: str, last_day, days: int, now: datetime) -> pd.DataFrame:
        start_day = last_day
        for _ in range(days):
            start_day = previous_trading_day(start_day)
        start, end = market_open_dt(start_day), now

        def fetch():
            errors = []
            for name, source in (("schwab", self.schwab), ("alpaca", self.alpaca)):
                if source is None:
                    continue
                try:
                    if name == "schwab":
                        df = source.price_history(DATA_SYMBOL.get(symbol, symbol), start - timedelta(minutes=1), end)
                    elif symbol in OPTIONS_ONLY:
                        continue  # Alpaca has no index bars
                    else:
                        df = source.bars(symbol, start, end)
                    df = closed_bars(regular_session(df), now)
                    if not df.empty:
                        self.health[f"bars:{name}"] = "ok"
                        return df
                    errors.append(f"{name}: empty")
                except Exception as exc:  # noqa: BLE001 - try next source
                    self.health[f"bars:{name}"] = f"error: {exc}"[:200]
                    errors.append(f"{name}: {exc}")
            raise MarketDataUnavailable(f"No bars for {symbol}: {'; '.join(errors)[:300]}")

        return fetch()

    def chain(self, symbol: str, today: date, max_dte: int = 7) -> OptionChain:
        """Schwab chain; if Schwab fails (login lapsed, outage), the Alpaca chain for stocks / ETFs."""
        def fetch():
            schwab_error = "Schwab client not configured"
            if self.schwab is not None:
                try:
                    chain = self.schwab.option_chain(DATA_SYMBOL.get(symbol, symbol), today,
                                                     today + timedelta(days=max_dte))
                    chain.underlying = symbol
                    for o in chain.options:
                        o.underlying = symbol
                    self.health["chains:schwab"] = "ok"
                    self.health.pop("chains:fallback", None)
                    return chain
                except MarketDataUnavailable as exc:
                    schwab_error = str(exc)
                    self.health["chains:schwab"] = f"error: {exc}"[:200]
            return self._fallback_chain(symbol, today, max_dte, schwab_error)

        return self._cached(("chain", symbol, today, max_dte), 60, fetch)

    def _fallback_chain(self, symbol: str, today: date, max_dte: int, schwab_error: str) -> OptionChain:
        if symbol in OPTIONS_ONLY or symbol in DATA_SYMBOL:
            raise MarketDataUnavailable(f"{schwab_error} (no fallback for index options like {symbol})")
        if self.alpaca_options is None or self.alpaca is None:
            raise MarketDataUnavailable(schwab_error)
        try:
            spot = (self.alpaca.latest([symbol]).get(symbol) or (0.0, None))[0]
            chain = self.alpaca_options.option_chain(symbol, today, today + timedelta(days=max_dte), spot)
        except Exception as exc:  # noqa: BLE001 - both sources down: fail closed with both reasons
            self.health["chains:alpaca"] = f"error: {exc}"[:200]
            raise MarketDataUnavailable(f"{schwab_error}; Alpaca fallback: {exc}") from exc
        chain.source = "alpaca"
        self.health["chains:alpaca"] = "ok"
        self.health["chains:fallback"] = "alpaca"
        return chain

    def live_prices(self, symbols: list[str]) -> dict[str, dict]:
        """{symbol: {price, source, ts}} from one Schwab quotes call; symbols Schwab misses fall back to Alpaca's
        latest trade (stocks/ETFs only - Alpaca has no index quotes). Not cached: it is the live price."""
        out: dict[str, dict] = {}
        if self.schwab is not None:
            try:
                data = self.schwab.quotes([DATA_SYMBOL.get(s, s) for s in symbols])
                back = {DATA_SYMBOL.get(s, s): s for s in symbols}
                for key, q in data.items():
                    px = float(q.get("lastPrice") or q.get("mark") or 0)
                    ms = q.get("tradeTime") or q.get("quoteTime")
                    if px > 0 and key in back:
                        ts = datetime.fromtimestamp(ms / 1000, ET) if ms else None
                        out[back[key]] = {"price": px, "source": "Schwab", "ts": ts}
                self.health["quotes:schwab"] = "ok"
            except Exception as exc:  # noqa: BLE001 - fall back to Alpaca
                self.health["quotes:schwab"] = f"error: {exc}"[:200]
        missing = [s for s in symbols if s not in out and s not in OPTIONS_ONLY and s not in DATA_SYMBOL]
        if missing and self.alpaca is not None:
            try:
                for s, (px, ts) in self.alpaca.latest(missing).items():
                    out[s] = {"price": px, "source": "Alpaca", "ts": ts}
            except Exception as exc:  # noqa: BLE001
                self.health["quotes:alpaca"] = f"error: {exc}"[:200]
        return out

    def option_quote(self, symbol: str) -> tuple[float, float]:
        """Live Schwab (bid, ask) for one option contract (OCC symbol). Not cached: used to price orders."""
        if self.schwab is None:
            raise MarketDataUnavailable("Schwab client not configured")
        try:
            data = self.schwab.quotes([to_schwab_symbol(symbol)])
            q = next(iter(data.values()), {}) if data else {}
            bid, ask = float(q.get("bidPrice") or 0), float(q.get("askPrice") or 0)
        except Exception as exc:  # noqa: BLE001 - caller falls back to the broker quote
            self.health["quotes:schwab"] = f"error: {exc}"[:200]
            raise MarketDataUnavailable(f"Schwab quote for {symbol}: {exc}") from exc
        if bid <= 0 and ask <= 0:
            raise MarketDataUnavailable(f"Schwab quote for {symbol} has no bid/ask")
        self.health["quotes:schwab"] = "ok"
        return bid, ask

    def gexbot_levels(self, symbol: str, now: datetime, view: str = "full"):
        """Live GEX from gexbot.com, or None when not configured / ticker not covered / request failed.
        view "full" = all expiries, "zero" = 0DTE only. XSP uses the SPX levels scaled by 1/10 (GEX_PROXY)."""
        source, scale = GEX_PROXY.get(symbol, (symbol, 1.0))
        if self.gexbot is None or not self.gexbot.supports(source):
            return None

        def fetch():
            try:
                g = self.gexbot.gex(source, view) if view != "full" else self.gexbot.gex(source)
                if scale != 1.0:
                    g = scale_levels(g, scale)
                self.health["gex:gexbot"] = "ok"
                return g
            except MarketDataUnavailable as exc:
                self.health["gex:gexbot"] = f"error: {exc}"[:200]
                return None
        return self._cached(("gexbot", symbol, view, int(now.timestamp() // 60)), 60, fetch)


def scale_levels(g: GexResult, k: float) -> GexResult:
    """Price levels of a proxy underlying (e.g. SPX -> XSP: k = 0.1). Net GEX and regime are unchanged."""
    lvl = lambda x: round(x * k, 2) if x else x  # noqa: E731
    return GexResult(g.net_gex, g.regime, lvl(g.call_wall), lvl(g.put_wall), lvl(g.gamma_flip),
                     {round(p * k, 2): v for p, v in g.by_strike.items()})
