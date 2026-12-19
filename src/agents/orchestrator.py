"""Orchestrator: runs the agents in order every cycle.

Each cycle (every ~30 s):
  1. reconcile ledger with broker positions
  2. MonitorAgent: manage exits for every open trade (ALWAYS - even when paused/blocked)
  3. at each new 5-minute bar: MarketAnalystAgent scans the universe, RiskAgent gates,
     ExecutionAgent enters the single best signal (option ~2 weeks out, or stock fallback)
  4. FOMC decision days: the paper-only SPX reaction trade (simulated, never sent to the broker)
     and, while first-candle is the strategy, a paper-only VRZ universe scan (simulated stock trades)
  5. heartbeat/status written for the dashboard
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import html
import logging
import time
import traceback
from dataclasses import asdict
from datetime import date, datetime, time as dtime, timedelta

from ..alerts.notifier import Notifier, table
from ..brokers.base import Broker
from ..core.clock import ET, Clock, is_trading_day, market_close_dt, market_open_dt
from ..core.events import CPI_RELEASE_DAYS, FOMC_DECISION_DAYS, EventCalendar, fomc_adjacent
from ..core.ledger import Ledger
from ..core.settings import OPTIONS_ONLY, Settings, live_trading_allowed
from ..data import opra_flow as flow
from ..data.market import BAR_MINUTES, MarketData
from ..data.models import MarketDataUnavailable
from ..strategy import credit_spread as cs
from ..strategy import first_candle as fc
from ..strategy.gex_plan import BROKER_TAG as GEX_TAG, NOT_STOCKS
from ..strategy import fomc_react as fr
from ..strategy import last45 as l45
from ..strategy import qqq_fade as qf
from ..strategy import sleeves as sl
from ..strategy import top20 as t20
from ..strategy import vp_sweep as vps
from ..strategy.indicators import day_slice
from .execution_agent import ExecutionAgent, choose_option
from .market_analyst import MarketAnalystAgent
from .monitor_agent import intraday, momentum_against, option_exit_reason, stock_exit_reason
from .news_agent import NewsAgent, llm_veto
from .vol_debate import TAG as VOL_TAG

DEBATE_TAG = "debate"                   # trade-debate broker orders (notes debate|...); not vol_debate
LIVE_BROKER = "alpaca_live"             # the real-money account of the single-stock GEX slice (gex_stocks_live)
from .risk_agent import Gate, account_gate, flatten_time, open_risk, reserve_room, session_gate, size_option, size_stock

log = logging.getLogger(__name__)
URGENT_EXITS = {"STOP_LOSS", "SIGNAL_INVALIDATED", "MANUAL_FLATTEN", "OPTION_STOP", "MANUAL_CLOSE"}   # EOD has 15 min: it works the mid first
SCAN_DELAY_SECONDS = 20
SHOCK_TTL = timedelta(minutes=30)       # market-wide news check, shared across engine runs (Tavily credits)  # let the data vendor finalize the bar that just closed
VOL_FIRST, VOL_LAST = dtime(10, 0), dtime(14, 30)   # stock debate slice: new entries (ET)



def _run_parallel(calls: list) -> list:
    """Run zero-argument callables in threads, results in order (debates of one scan: the slowest sets the wait)."""
    if len(calls) <= 1:
        return [c() for c in calls]
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return [fut.result() for fut in [pool.submit(c) for c in calls]]


class TradingEngine:
    def __init__(self, settings: Settings, ledger: Ledger, broker: Broker, market: MarketData,
                 news: NewsAgent, notifier: Notifier, clock: Clock | None = None,
                 execution: ExecutionAgent | None = None, live_broker: Broker | None = None,
                 live_execution: ExecutionAgent | None = None):
        self.s = settings
        self.ledger = ledger
        self.broker = broker
        self.market = market
        self.news = news
        self.notifier = notifier
        self.clock = clock or Clock()
        self.calendar = EventCalendar(settings.custom_events, settings.event_buffer_minutes)
        self.analyst = MarketAnalystAgent(market, news)
        self.execution = execution or ExecutionAgent(broker)
        # Real-money account for the single-stock GEX slice only (settings.gex_stocks_live). Everything else stays on
        # self.broker; each ledger trade is managed on the broker named in its `broker` column.
        self.live_broker = live_broker
        self.live_execution = (live_execution or ExecutionAgent(live_broker)) if live_broker is not None else None
        self._last_scan_slot: int | None = None
        self.status: dict = {}

    # ------------------------------------------------------------------ loop
    def run_loop(self, minutes: float, cycle_seconds: float = 30, on_cycle=None, sleep=time.sleep) -> None:
        deadline = time.monotonic() + minutes * 60
        while time.monotonic() < deadline:
            started = time.monotonic()
            now = self.clock.now()
            self.run_cycle(scan=self._scan_due(now))
            if on_cycle:
                on_cycle()
            if self._session_over(now) and not intraday(self.ledger.open_trades()):
                log.info("Session over and flat - exiting loop")
                return
            sleep(max(1.0, cycle_seconds - (time.monotonic() - started)))

    def _scan_due(self, now: datetime) -> bool:
        slot = int((now.timestamp() - SCAN_DELAY_SECONDS) // (BAR_MINUTES * 60))
        if slot != self._last_scan_slot:
            self._last_scan_slot = slot
            return True
        return False

    def _session_over(self, now: datetime) -> bool:
        d = now.date()
        return not is_trading_day(d) or now >= market_close_dt(d) + timedelta(minutes=5)

    def run_cycle(self, scan: bool = True) -> dict:
        now = self.clock.now()
        previous = self.status
        self.status = {"ts": now.isoformat(timespec="seconds"), "broker": self.broker.name,
                       "paper": self.broker.is_paper, "errors": []}
        for key in ("gates", "account_equity", "trading_equity", "buying_power", "bot_day_pnl"):
            if key in previous:  # entry gates are evaluated per 5-min scan; keep showing the latest
                self.status[key] = previous[key]
        for step in (self.reconcile, lambda: self.manage_exits(now), lambda: self.fomc_paper(now),
                     lambda: self.last45_paper(now), lambda: self.qqq_fade_paper(now), lambda: self.vp_sweep_paper(now),
                     lambda: self.vrz_paper_manage(now), lambda: self.gex_ideas(now, scan), lambda: self.cs_late(now),
                     lambda: self.top20_paper(now), lambda: self.flow_watch(now),
                     lambda: self.vol_debate_trade(now, scan)):
            try:
                step()
            except Exception as exc:  # noqa: BLE001 - one failing step must not stop exit management
                self._error("cycle step failed", exc)
        if scan:
            try:
                self.scan_and_trade(now)
            except Exception as exc:  # noqa: BLE001
                self._error("scan failed", exc)
        # a credit spread held to expiry stays open past the flatten time: it must not hold up the daily summary
        self.status["open_trades"] = len([t for t in intraday(self.ledger.open_trades()) if not cs.is_cs(t)])
        if is_trading_day(now.date()) and now >= flatten_time(now, self.s) and not self.status["open_trades"]:
            self.daily_summary(now)
        self.status["data_health"] = self.market.health
        if self.market.health.get("chains:fallback"):
            self._fallback_alert(now)
        self.ledger.set_kv("engine_status", self.status)
        return self.status

    def _error(self, what: str, exc: Exception) -> None:
        msg = f"{what}: {exc}"
        log.error("%s\n%s", msg, traceback.format_exc())
        self.status["errors"].append(msg[:300])
        self.ledger.log("ERROR", msg)
        today = self.clock.now().date().isoformat()
        self.notifier.send(f"⚠️ Engine error: {what}", f"<pre>{html.escape(msg)}</pre>",
                           dedupe_key=f"error:{today}:{what}:{type(exc).__name__}")

    # ------------------------------------------------------------- brokers
    def _broker_for(self, t: dict) -> Broker | None:
        """The broker a ledger trade lives on: the live slice's account or the engine's broker. None when that
        account is not available in this run (its trades are then left alone, never booked as closed)."""
        if self.live_broker is not None and t.get("broker") == self.live_broker.name:
            return self.live_broker
        if t.get("broker") == LIVE_BROKER and (self.broker is None or self.broker.name != LIVE_BROKER):
            return None
        return self.broker

    def _sleeve(self, key: str) -> float:
        """A strategy's own sleeve: sleeve_capital + its realized P&L since sleeve_start (src/strategy/sleeves.py)."""
        return sl.equity(self.ledger.trades(limit=20_000), key, self.s.sleeve_capital, self.s.sleeve_start)

    def _exec_for(self, broker: Broker) -> ExecutionAgent:
        return self.live_execution if broker is self.live_broker and broker is not self.broker else self.execution

    # ------------------------------------------------------------- reconcile
    def reconcile(self) -> None:
        groups: dict[int, tuple] = {id(self.broker): (self.broker, [])}
        stranded = []
        if self.live_broker is not None and self.live_broker is not self.broker:
            groups[id(self.live_broker)] = (self.live_broker, [])
        for t in self.ledger.open_trades():
            br = self._broker_for(t)
            (groups[id(br)][1] if br is not None else stranded).append(t)
        if stranded:
            self._error(f"{len(stranded)} open trade(s) on {LIVE_BROKER} but that account is not connected "
                        f"({', '.join(t['symbol'] for t in stranded)}) - not managed this run",
                        RuntimeError("check ALLOW_LIVE_TRADING and the live keys"))
        for br, trades in groups.values():
            self._reconcile_on(br, trades)

    def _reconcile_on(self, broker: Broker, trades: list[dict]) -> None:
        live = not broker.is_paper and broker is not self.broker
        if broker.is_paper and broker is self.broker:
            self._cs_cover_assigned(broker)
        positions = {p.symbol: p for p in broker.positions()}
        managed = set()
        for t in trades:
            managed.add(t["symbol"])
            if cs.is_cs(t):
                managed.add(cs.parse(t["notes"]).get("long", ""))
                self._cs_reconcile(t, broker, positions)
                continue
            if sl.sleeve_of(t) == sl.TOP20:
                managed.add(_note_fields(t.get("notes")).get("short", ""))
                self._t20_reconcile(t, broker, positions)
                continue
            if t["symbol"] in positions:
                continue
            exit_price, reason = None, "CLOSED_AT_BROKER"
            leg_ids = _json_list(t.get("exit_order_ids")) + ([t["broker_stop_id"]] if t.get("broker_stop_id") else [])
            for leg_id in leg_ids:
                try:
                    leg = broker.get_order(leg_id)
                except Exception:  # noqa: BLE001
                    continue
                if leg.status == "filled" and leg.filled_avg_price:
                    is_stop = leg_id == t.get("broker_stop_id") or leg.order_type.startswith("stop")
                    exit_price = leg.filled_avg_price
                    reason = "STOP_LOSS (broker)" if is_stop else "TARGET (broker)" if leg.order_type == "limit" else "BROKER_EXIT"
                    break
            if exit_price is None:
                exit_price, reason = self._outside_close(t, broker)
            pnl = self.ledger.close_trade(t["id"], exit_price, reason, 100.0 if t["asset_class"] == "option" else 1.0)
            self._trade_closed_email(t, exit_price, reason, pnl)
        if broker.is_paper and (self.ledger.get_kv("cs_assign_pending") or []):
            managed.add("SPY")                                  # assigned from a spread; covered at the open
        foreign = [p for p in positions.values() if p.symbol not in managed]
        if live:   # the live account may hold the user's own long stock: only flag shorts and options there
            foreign = [p for p in foreign if p.qty < 0 or p.asset_class == "option"]
        unmanaged = [p.symbol for p in foreign]
        self.status["live_unmanaged_positions" if live else "unmanaged_positions"] = unmanaged
        if unmanaged:
            today = self.clock.now().date().isoformat()
            # A short nobody booked is almost always an accident (e.g. a sell stop placed after the shares were
            # already sold), and it has no stop and unlimited risk - say so loudly.
            shorts = [p.symbol for p in foreign if p.qty < 0]
            rows = "".join(
                f"<li>{html.escape(p.symbol)}: {'SHORT' if p.qty < 0 else 'long'} {abs(p.qty):g} @ ${p.avg_price:,.2f}, "
                f"P&amp;L ${p.unrealized_pl:+,.2f}</li>" for p in foreign)
            warn = (f"<p><b>{html.escape(', '.join(shorts))} {'is' if len(shorts) == 1 else 'are'} SHORT with no stop. "
                    f"Check the broker's order history and buy to cover if it was not intended.</b></p>") if shorts else ""
            where = " (LIVE account)" if live else ""
            self.notifier.send(
                (f"⚠️ Unmanaged SHORT position: {', '.join(shorts)}" if shorts else "ℹ️ Positions not managed by the bot")
                + where,
                f"{warn}<p>These {broker.name} positions are not in the bot's ledger and will not be auto-closed:</p>"
                f"<ul>{rows}</ul>",
                dedupe_key=f"unmanaged:{broker.name}:{today}:{','.join(sorted(unmanaged))}",
            )

    def _cs_cover_assigned(self, broker: Broker) -> None:
        """SPY shares assigned from a credit spread's short call (queued in kv cs_assign_pending at settlement):
        during market hours buy back up to that many short SPY shares at market and book them as their own ledger
        row (short from the settlement close, covered at the fill). Gives up with an alert after 2 sessions."""
        pending = self.ledger.get_kv("cs_assign_pending") or []
        if not pending:
            return
        now = self.clock.now()
        d = now.date()
        if not is_trading_day(d) or not (market_open_dt(d) <= now < market_close_dt(d)):
            return
        keep = []
        for job in pending:
            short = -min(0.0, next((p.qty for p in broker.positions() if p.symbol == "SPY"), 0.0))
            q = int(min(job["qty"], short))
            if q <= 0:
                if (d - date.fromisoformat(job["since"])).days >= 4:
                    self._error(f"credit spread #{job['trade_id']}: no assigned SPY short found since {job['since']}",
                                RuntimeError("check the paper account; stopped looking"))
                else:
                    keep.append(job)
                continue
            try:
                oid = broker.submit_market("SPY", q, "buy")
                st_ = broker.get_order(oid)
                waited = 0.0
                while not st_.is_final and waited < 60:
                    self.execution.sleep(2)
                    waited += 2
                    st_ = broker.get_order(oid)
            except Exception as exc:  # noqa: BLE001 - retried next cycle
                self._error(f"cover of assigned SPY ({q} sh) failed", exc)
                keep.append(job)
                continue
            if not st_.filled_qty:
                keep.append(job)
                continue
            row = self.ledger.open_trade(
                trade_date=d.isoformat(), broker=broker.name, underlying="SPY", symbol="SPY", asset_class="stock",
                direction="bear", qty=float(st_.filled_qty), entry_price=float(job["settle"]), signal_score=0,
                entry_order_id=oid, notes=f"{cs.ASSIGN_TAG}|from={job['trade_id']}|exp={job['exp']}")
            pnl = self.ledger.close_trade(row, float(st_.filled_avg_price), "ASSIGNED_COVERED", 1.0)
            self.notifier.send(
                f"{'✅' if pnl >= 0 else '🔻'} Covered {st_.filled_qty:g} assigned SPY @ {st_.filled_avg_price:.2f} "
                f"(paper) P&L {pnl:+,.2f}",
                f"<p>The short call of credit spread #{job['trade_id']} was assigned at the {job['exp']} close "
                f"(SPY {job['settle']:.2f}). Overnight move on the short shares: {pnl:+,.2f}.</p>",
                dedupe_key=f"cs_cover:{job['trade_id']}")
            if st_.filled_qty < job["qty"] and short > st_.filled_qty:
                keep.append({**job, "qty": int(job["qty"] - st_.filled_qty)})
        self.ledger.set_kv("cs_assign_pending", keep)

    def _outside_close(self, t: dict, broker: Broker | None = None) -> tuple[float, str]:
        """Exit price for a ledger trade that is gone at the broker with no filled bot order: look for any closing
        fill since it opened (e.g. sold by hand in the broker's app on Nov 5 2026: +$3,084 was booked as -$1,188)."""
        side = "buy" if t["asset_class"] == "stock" and t["direction"] == "bear" else "sell"
        try:
            fill = (broker or self.broker).closing_fill(t["symbol"], side, datetime.fromisoformat(t["opened_at"]))
        except Exception as exc:  # noqa: BLE001 - fall back to the old unknown-price booking
            log.warning("closing-fill lookup failed for %s: %s", t["symbol"], exc)
            fill = None
        if fill is not None and fill.filled_avg_price:
            if abs(fill.filled_qty - float(t["qty"])) > 1e-9:
                log.warning("%s: outside closing fills total %g, ledger qty %g", t["symbol"], fill.filled_qty, t["qty"])
            return float(fill.filled_avg_price), "CLOSED_AT_BROKER (outside order, broker fill price)"
        return (0.0 if t["asset_class"] == "option" else float(t["entry_price"]),
                "CLOSED_AT_BROKER (price unknown - check broker)")

    # ----------------------------------------------------------------- exits
    def manage_exits(self, now: datetime, force_reason: str | None = None, only_ids: set | None = None) -> None:
        if not is_trading_day(now.date()) or now < market_open_dt(now.date()):
            return
        flatten_at = flatten_time(now, self.s)
        for t in self.ledger.open_trades():
            if only_ids is not None and t["id"] not in only_ids:
                continue
            br = self._broker_for(t)
            if br is None:
                continue       # its account is not connected this run; reconcile() already alerted
            ex = self._exec_for(br)
            if cs.is_cs(t):
                self._cs_manage(t, now, flatten_at, br, ex, force_reason)
                continue
            if sl.sleeve_of(t) == sl.TOP20:
                self._t20_broker_manage(t, now, br, ex, force_reason)
                continue
            today_bars = None
            try:
                today_bars = day_slice(self.market.bars(t["underlying"], now), now.date())
            except Exception as exc:  # noqa: BLE001 - exits still work on broker quotes alone
                log.warning("No bars for %s during exit check: %s", t["underlying"], exc)
            fading = bool(today_bars is not None and len(today_bars) and momentum_against(today_bars, t["direction"]))
            underlying_px = float(today_bars["close"].iloc[-1]) if today_bars is not None and len(today_bars) else None

            if t["asset_class"] == "option":
                if (t.get("notes") or "").startswith((fc.STRATEGY_TAG, GEX_TAG, DEBATE_TAG, sl.VPS_TAG + "|")):
                    bid, ask = self._option_bid_ask(t["symbol"])
                else:
                    try:
                        bid, ask = br.quote(t["symbol"])
                    except Exception as exc:  # noqa: BLE001
                        log.warning("Quote failed for %s: %s", t["symbol"], exc)
                        bid = ask = 0.0
                mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else bid or ask
                if mid > float(t.get("high_water") or 0):
                    self.ledger.update_trade(t["id"], high_water=mid)
                    t["high_water"] = mid
                if (t.get("notes") or "").startswith(fc.STRATEGY_TAG):
                    reason = force_reason or self._first_candle_exit(t, today_bars, now, flatten_at)
                    if not reason:
                        continue                     # no stop loss in this strategy: no broker stop to sync
                elif sl.sleeve_of(t) == sl.VPS:
                    reason = force_reason or self._vps_broker_exit(t, now, today_bars, bid, flatten_at)
                    if not reason:
                        continue                     # underlying stop / VWAP / option stop / time, every cycle
                elif (t.get("notes") or "").startswith((GEX_TAG, DEBATE_TAG)):
                    reason = force_reason or self._gex_broker_exit(t, now, flatten_at, underlying_px)
                    exit_by = _vol_exit_by(t) if (t.get("notes") or "").startswith(DEBATE_TAG) else None
                    if not reason and exit_by and now >= exit_by:
                        reason = "TIME_EXIT"             # the debate judge's time exit
                    if not reason:
                        continue                     # stop / target are on the underlying, checked every cycle
                else:
                    reason = force_reason or option_exit_reason(t, mid, self.s, now, flatten_at, underlying_px, fading)
                    if not reason:
                        self._sync_option_stop(t, bid)
                        continue
                if not self._release_broker_stop(t):
                    continue  # the broker stop already filled; reconcile() books it next cycle
                fill = ex.sell_option(t["symbol"], t["qty"], bid, ask, urgent=reason in URGENT_EXITS)
                self._record_exit(t, fill, reason, 100.0)
            else:
                price = underlying_px
                try:
                    bid, ask = br.quote(t["symbol"])
                    if bid > 0 and ask > 0:
                        price = (bid + ask) / 2.0
                except Exception as exc:  # noqa: BLE001
                    log.warning("Quote failed for %s: %s", t["symbol"], exc)
                vol = _is_vol(t)      # stock debate slice: the judge's exits only, no momentum-fade exit
                reason = force_reason or stock_exit_reason(t, price or 0.0, self.s, now, flatten_at, fading and not vol)
                if not reason and vol and _vol_exit_by(t) and now >= _vol_exit_by(t):
                    reason = "TIME_EXIT"
                if reason:
                    if not self._release_broker_stop(t):
                        continue  # the broker stop already filled; reconcile() books it next cycle
                    fill = ex.close_stock(t["symbol"])
                    self._record_exit(t, fill, reason, 1.0)

    def _record_exit(self, t: dict, fill, reason: str, multiplier: float) -> None:
        br = self._broker_for(t) or self.broker
        if fill.qty <= 0:
            if t["symbol"] not in {p.symbol for p in br.positions()}:
                return  # already closed at the broker (e.g. bracket leg hit); reconcile() books it
            self._error(f"exit for {t['symbol']} ({reason}) did not fill", RuntimeError("will retry next cycle"))
            return
        if fill.qty < t["qty"]:
            remaining = t["qty"] - fill.qty
            partial_pnl = (fill.avg_price - t["entry_price"]) * fill.qty * multiplier
            if t["asset_class"] == "stock" and t["direction"] == "bear":
                partial_pnl = -partial_pnl
            self.ledger.update_trade(t["id"], qty=remaining,
                                     realized_pnl=round(float(t.get("realized_pnl") or 0) + partial_pnl, 2),
                                     notes=f"{t.get('notes') or ''} partial exit {fill.qty}@{fill.avg_price:.2f} pnl {partial_pnl:.2f}")
            self.ledger.log("WARN", f"Partial exit {t['symbol']}: {fill.qty}/{t['qty']} - retrying remainder")
            if t["asset_class"] == "option":
                self._protect_option(t["id"], t["symbol"], remaining, float(t.get("broker_stop_price") or t["stop_price"]),
                                     broker=br)
            return
        pnl = self.ledger.close_trade(t["id"], fill.avg_price, reason, multiplier)
        self.ledger.update_trade(t["id"], exit_order_ids=fill.order_ids)
        self._trade_closed_email(t, fill.avg_price, reason, pnl)

    def flatten_all(self, reason: str = "MANUAL_FLATTEN") -> None:
        self.manage_exits(self.clock.now(), force_reason=reason)

    def close_requested(self, trade_id: int) -> str:
        """A "Close now" from the phone app (control.json close_requests): close this one bot trade through the
        normal exit path. Returns done (not open any more), waiting (market closed: try again later) or retry."""
        t = self.ledger.trade(trade_id)
        if not t or t.get("status") != "OPEN":
            return "done"
        now = self.clock.now()
        if not is_trading_day(now.date()) or not (market_open_dt(now.date()) <= now <= market_close_dt(now.date())):
            return "waiting"
        self.ledger.log("WARN", f"App close request for trade {trade_id} ({t['symbol']})")
        self.manage_exits(now, force_reason="MANUAL_CLOSE", only_ids={trade_id})
        return "done" if self.ledger.trade(trade_id).get("status") != "OPEN" else "retry"

    # ------------------------------------------------- broker-held option stops
    def _protect_option(self, trade_id: int, symbol: str, qty: float, stop_price: float,
                        broker: Broker | None = None) -> str | None:
        """Place a resting sell-stop at the broker so the position is protected even if the engine stops."""
        try:
            sid = (broker or self.broker).submit_stop(symbol, qty, "sell", stop_price)
        except Exception as exc:  # noqa: BLE001
            self.ledger.update_trade(trade_id, broker_stop_id=None, broker_stop_price=None)
            self.ledger.log("ERROR", f"Broker stop for {symbol} not placed: {exc}")
            self.notifier.send(
                f"⚠️ No broker-side stop on {symbol}",
                f"<p>The broker rejected the protective stop at {stop_price:.2f}: {html.escape(str(exc))}</p>"
                f"<p>The engine still enforces the stop every 30 s while it runs.</p>",
                dedupe_key=f"nostop:{trade_id}",
            )
            return None
        self.ledger.update_trade(trade_id, broker_stop_id=sid, broker_stop_price=round(stop_price, 2))
        return sid

    def _release_broker_stop(self, t: dict) -> bool:
        """Cancel the resting stop before an engine exit. False if it already filled (position is gone)."""
        sid = t.get("broker_stop_id")
        if not sid:
            return True
        br = self._broker_for(t) or self.broker
        try:
            br.cancel(sid)
        except Exception as exc:  # noqa: BLE001 - may already be filled/cancelled
            log.info("Cancel stop %s: %s", sid, exc)
        try:
            if br.get_order(sid).status == "filled":
                return False
        except Exception:  # noqa: BLE001
            pass
        self.ledger.update_trade(t["id"], broker_stop_id=None)
        return True

    def _sync_option_stop(self, t: dict, bid: float) -> None:
        """Re-place a missing stop, and (only with trailing_stop on) ratchet it up once the trail is active."""
        entry = float(t["entry_price"])
        hard = entry * (1 - self.s.option_stop_pct)
        hw_pnl = (float(t.get("high_water") or entry) - entry) / entry if entry else 0.0
        trail = (entry * (1 + hw_pnl - self.s.trail_giveback_pct)
                 if self.s.trailing_stop and hw_pnl >= self.s.trail_activate_pct else 0.0)
        desired = round(max(hard, trail), 2)
        if bid > 0 and desired >= bid:
            return  # would trigger immediately; the engine's own exit check handles this case
        sid, current = t.get("broker_stop_id"), float(t.get("broker_stop_price") or 0)
        if not sid:
            self._protect_option(t["id"], t["symbol"], t["qty"], desired)
            return
        if desired >= current + max(0.05, current * 0.02):
            try:
                new_id = self.broker.replace_stop(sid, t["qty"], t["symbol"], "sell", desired)
                self.ledger.update_trade(t["id"], broker_stop_id=new_id, broker_stop_price=desired)
                self.ledger.log("INFO", f"Raised broker stop on {t['symbol']} {current:.2f} -> {desired:.2f}")
            except Exception as exc:  # noqa: BLE001 - keep the existing stop
                log.warning("Could not raise stop on %s: %s", t["symbol"], exc)

    # ----------------------------------------------------------------- entries
    def gates(self, now: datetime) -> Gate:
        g = session_gate(now, self.s, self.calendar)
        acct = self.broker.account()
        equity = self.s.trading_equity(acct.equity, self.ledger.total_realized_pnl())
        n_today, open_n, day_pnl = self._main_counts(now.date())
        # Bot-only day P&L (the broker account may hold other activity; the stock debate slice has its own limits).
        a = account_gate(self.s, equity, n_today, open_n, day_pnl)
        reasons = g.reasons + a.reasons
        if not self.s.auto_trade:
            reasons.append("Auto-trade off (alerts only)")
        # market-wide news is checked only when an order is about to go out (_news_block): Tavily credits
        self.status.update({"account_equity": acct.equity, "trading_equity": equity,
                            "buying_power": acct.buying_power, "bot_day_pnl": day_pnl})
        return Gate(not reasons, reasons)

    def _main_counts(self, d) -> tuple[int, int, float]:
        """(trades today, open intraday positions, realized P&L today) without the stock debate slice and the GEX
        single-stock slice, which have their own limits (vol_max_open / vol_max_per_day, gex_broker_stock_*)."""
        today = [t for t in self.ledger.trades_on(d) if not _own_limits(t)]
        open_n = len([t for t in intraday(self.ledger.open_trades()) if not _own_limits(t)])
        pnl = sum(float(t.get("realized_pnl") or 0) for t in today if t["status"] == "CLOSED")
        return len(today), open_n, pnl

    def scan_and_trade(self, now: datetime, trade: bool = True) -> int:
        """Scan the universe. trade=False is the dashboard's forced post-open scan: it refreshes levels and
        records signals but never places orders, and works without Schwab chains (GEX shown as n/a).
        Returns the number of tickers analysed."""
        if not is_trading_day(now.date()) or now < market_open_dt(now.date()) + timedelta(minutes=5):
            self.status["gates"] = ["Market not open"]
            return 0
        if now > market_close_dt(now.date()):
            self.status["gates"] = ["Market closed"]
            return 0
        if self.s.strategy == fc.STRATEGY_TAG:
            try:
                return self.first_candle_scan(now, trade)
            finally:                                    # runs even if the first-candle scan raised
                if trade and self.s.vrz_paper:
                    try:
                        self.vrz_paper_scan(now)
                    except Exception as exc:  # noqa: BLE001 - the paper scan must never stop the real strategy
                        self._error("VRZ paper scan failed", exc)
        if trade:
            gate = self.gates(now)
            self.status["gates"] = gate.reasons or ["OPEN - entries allowed"]
        else:
            gate = Gate(True, [])
        earnings = set(self.ledger.get_kv(f"earnings:{now.date().isoformat()}", []) or [])
        held = {t["underlying"] for t in self.ledger.open_trades()}
        candidates, analysed, failures = self._vrz_candidates(now, require_chain=trade)
        if failures == len(self.s.universe):
            if trade:
                self._data_outage(now)
            return 0
        if not trade:
            for sig, _chain in candidates:
                self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                          sig.target, sig.components, "SCAN_ONLY", "forced scan - no orders placed")
            return analysed

        news_block = None
        for sig, chain in sorted(candidates, key=lambda c: c[0].score, reverse=True):
            block = list(gate.reasons)
            if sig.ticker in earnings:
                block.append("Earnings today")
            if sig.ticker in held:
                block.append("Already holding this underlying")
            if not block:                       # about to trade: one market-news search (cached 30 min)
                news_block = news_block or self._news_block() or ""
                if news_block:
                    block.append(news_block)
                    self.status["gates"] = [news_block]
            if block:
                self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                          sig.target, sig.components, "BLOCKED", "; ".join(block))
                if gate.ok or not self.s.auto_trade:
                    self._signal_email(sig, "ALERT ONLY - " + "; ".join(block))
                continue
            if self._enter(sig, chain, now):
                return analysed  # one new position per cycle
        return analysed

    def _log_news_llm(self, now: datetime, ticker: str, snap: dict, keep: int = 1000) -> None:
        """LLM verdict next to the signal it judged, so shadow-mode calls can be checked against outcomes."""
        sig = snap["news_signal"]
        would = llm_veto(snap["news_llm"], sig["direction"], "veto")
        entry = {"ts": now.isoformat(timespec="seconds"), "ticker": ticker, **sig, **snap["news_llm"],
                 "mode": self.s.news_llm_mode, "would_block": would,
                 "blocked": bool(would) and self.s.news_llm_mode == "veto"}
        log_ = self.ledger.get_kv("news_llm_log") or []
        self.ledger.set_kv("news_llm_log", (log_ + [entry])[-keep:])

    def _vrz_candidates(self, now: datetime, require_chain: bool) -> tuple[list, int, int]:
        """Analyse the universe (VRZ sweep-and-reject); refresh levels. (candidates >= min_convergence, analysed, failed)."""
        candidates = []
        failures = analysed = 0
        for ticker in self.s.universe:
            try:
                analysis, chain, news = self.analyst.analyze(ticker, now, self.s, require_chain=require_chain)
            except MarketDataUnavailable as exc:
                failures += 1
                self.market.health[f"scan:{ticker}"] = str(exc)[:200]
                continue
            if not analysis:
                continue
            analysed += 1
            snap = analysis.snapshot
            sig = analysis.signal
            self.ledger.upsert_levels(
                now.date(), ticker, spot=snap["spot"], prior_close=snap["prior_close"], gap_pct=snap["gap_pct"],
                vwap=snap["vwap"], poc=snap["poc"], vah=snap["vah"], val=snap["val"], rvol=snap["rvol"],
                net_gex=snap.get("net_gex"), gamma_flip=snap.get("gamma_flip"), call_wall=snap.get("call_wall"),
                put_wall=snap.get("put_wall"), gex_regime=snap.get("gex_regime"), zones=snap["zones"],
                best_score=sig.score if sig else snap.get("candidate_score"), news=(news.headlines[:3] if news else None),
            )
            if snap.get("news_llm") and snap.get("news_signal"):
                self._log_news_llm(now, ticker, snap)
            if sig and sig.score >= self.s.min_convergence:
                candidates.append((sig, chain))

        self.ledger.set_kv("last_scan", {"ts": now.isoformat(timespec="seconds"), "trade": require_chain,
                                         "analysed": analysed, "failed": failures,
                                         "schwab": self.market.health.get("chains:schwab", "")})
        return candidates, analysed, failures

    def _enter(self, sig, chain, now: datetime) -> bool:
        acct = self.broker.account()
        equity = self.s.trading_equity(acct.equity, self.ledger.total_realized_pnl())
        open_trades = self.ledger.open_trades()
        open_option_cost = sum(float(t["entry_price"]) * float(t["qty"]) * 100
                               for t in open_trades if t["asset_class"] == "option")
        open_stock_cost = sum(float(t["entry_price"]) * float(t["qty"]) for t in open_trades if t["asset_class"] == "stock")
        risk_open = open_risk(open_trades, self.s)
        a_plus = sig.score >= self.s.option_min_score
        contract = choose_option(chain, sig.direction, self.s, now.date()) if a_plus and chain else None
        qty = size_option(self.s, equity, contract.ask, open_option_cost, risk_open) if contract else 0
        if contract and qty >= 1:
            fill = self.execution.buy_option(contract.symbol, qty, contract.bid, contract.ask)
            if fill.filled:
                self.ledger.open_trade(
                    trade_date=now.date().isoformat(), broker=self.broker.name, underlying=sig.ticker,
                    symbol=contract.symbol, asset_class="option", direction=sig.direction, qty=fill.qty,
                    entry_price=fill.avg_price, stop_price=round(fill.avg_price * (1 - self.s.option_stop_pct), 2),
                    target_price=round(fill.avg_price * (1 + self.s.option_target_pct), 2),
                    underlying_stop=sig.stop, underlying_target=sig.target, signal_score=sig.score,
                    entry_order_id=fill.order_ids[-1], notes=f"delta {contract.delta:.2f} exp {contract.expiry}",
                )
                trade_id = self.ledger.open_trades()[-1]["id"]
                stop_px = round(fill.avg_price * (1 - self.s.option_stop_pct), 2)
                sid = self._protect_option(trade_id, contract.symbol, fill.qty, stop_px)
                self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                          sig.target, sig.components, "TRADED_OPTION", contract.symbol)
                self._trade_opened_email(
                    sig, contract.symbol, fill.qty, fill.avg_price, f"option exp {contract.expiry}",
                    stop_note=(f"Broker stop placed @ {stop_px:.2f}" if sid else "⚠️ Broker stop NOT placed - engine-managed only"),
                    target_px=round(fill.avg_price * (1 + self.s.option_target_pct), 2), stop_px=stop_px)
                return True
            self.ledger.log("WARN", f"Option entry for {contract.symbol} did not fill - trying stock fallback")
        why = (f"score {sig.score:.0f} below the A+ options tier ({self.s.option_min_score})" if not a_plus
               else "no contract in the DTE window within delta/spread/price limits" if not contract
               else f"size {qty} < 1 contract (risk budget / 20% options pool)")

        if sig.ticker in OPTIONS_ONLY:  # index (XSP): no shares to fall back to
            self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                      sig.target, sig.components, "BLOCKED", f"{why}; index options only, no stock fallback")
            return False
        if sig.direction == "bear" and not self.s.allow_short_stock:
            self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                      sig.target, sig.components, "BLOCKED", f"{why}; short stock disabled")
            return False
        bull = sig.direction == "bull"
        try:
            bid, ask = self.broker.quote(sig.ticker)
        except Exception:  # noqa: BLE001
            bid = ask = 0.0
        live = (ask if bull else bid) or sig.entry
        risk = abs(sig.entry - sig.stop)
        if (bull and live <= sig.stop) or (not bull and live >= sig.stop) or abs(live - sig.entry) > 0.5 * risk:
            self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                      sig.target, sig.components, "BLOCKED",
                                      f"{why}; live price {live:.2f} moved too far from signal {sig.entry:.2f}")
            return False
        shares = size_stock(self.s, equity, live, sig.stop, acct.buying_power, risk_open, open_stock_cost)
        if shares < 1:
            self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                      sig.target, sig.components, "BLOCKED", f"{why}; stock size < 1 share")
            return False
        fill, legs = self.execution.open_stock(sig.ticker, shares, sig.direction, sig.stop, sig.target)
        if not fill.filled:
            self._error(f"stock entry {sig.ticker} did not fill", RuntimeError("bracket order not filled"))
            return False
        self.ledger.open_trade(
            trade_date=now.date().isoformat(), broker=self.broker.name, underlying=sig.ticker, symbol=sig.ticker,
            asset_class="stock", direction=sig.direction, qty=fill.qty, entry_price=fill.avg_price,
            stop_price=sig.stop, target_price=sig.target, underlying_stop=sig.stop, underlying_target=sig.target,
            signal_score=sig.score, entry_order_id=fill.order_ids[0], exit_order_ids=legs,
            notes=f"stock fallback: {why}",
        )
        self.ledger.record_signal(now.date(), sig.ticker, sig.direction, sig.score, sig.entry, sig.stop,
                                  sig.target, sig.components, "TRADED_STOCK", why)
        self._trade_opened_email(sig, sig.ticker, fill.qty, fill.avg_price, f"stock fallback ({why})",
                                 stop_note=f"Bracket at broker: stop {sig.stop:.2f}, target {sig.target:.2f}"
                                 if legs else "⚠️ Bracket legs not confirmed - check the broker",
                                 target_px=sig.target, stop_px=sig.stop)
        return True

    # ------------------------------------------------ first 5-minute candle strategy
    def _option_bid_ask(self, symbol: str) -> tuple[float, float]:
        """Live Schwab bid/ask for an option; the broker's quote only if Schwab has none."""
        try:
            return self.market.option_quote(symbol)
        except Exception as exc:  # noqa: BLE001 - MarketDataUnavailable, or a market without option_quote
            log.warning("Schwab quote for %s unavailable (%s) - using the broker quote", symbol, exc)
        try:
            return self.broker.quote(symbol)
        except Exception as exc:  # noqa: BLE001
            log.warning("Quote failed for %s: %s", symbol, exc)
            return 0.0, 0.0

    def _first_candle_exit(self, t: dict, today_bars, now: datetime, flatten_at: datetime) -> str | None:
        if now >= flatten_at:
            return "EOD_FLATTEN"
        meta = self.ledger.get_kv(f"fc_trade:{t['id']}") or {}
        if not meta or today_bars is None or not len(today_bars):
            return None
        since = today_bars[today_bars.index > datetime.fromisoformat(meta["break_bar"])]
        reason = fc.exit_reason(meta, since, now, self.s)
        if not reason and not meta.get("progress_ok") and now.time() >= fc.NO_PROGRESS_AT:
            meta["progress_ok"] = True                  # passed the 11:00 check once; never re-check
            self.ledger.set_kv(f"fc_trade:{t['id']}", meta)
        return reason

    def _fc_today(self, d, **update) -> dict:
        """Today's first-candle decision record (dashboard 'Today' page, day summary email)."""
        key = f"fc_today:{d.isoformat()}"
        cur = self.ledger.get_kv(key) or {"date": d.isoformat()}
        if update:
            cur.update(update, updated=self.clock.now().isoformat(timespec="seconds"))
            self.ledger.set_kv(key, cur)
        return cur

    def _fc_returns(self) -> list[float]:
        """Option returns of the smart rule's recent signals: the nightly backtest's shadow list, else live trades."""
        shadow = self.ledger.get_kv("fc_shadow") or []
        if shadow:
            return [float(x["ret"]) for x in shadow]
        closed = [t for t in reversed(self.ledger.trades()) if t["status"] == "CLOSED"
                  and (t.get("notes") or "").startswith(fc.STRATEGY_TAG)]
        return fc.option_returns(closed)

    def first_candle_scan(self, now: datetime, trade: bool = True) -> int:
        """One decision per day: pick SPY/QQQ, wait for the first close beyond the 09:30 candle, then buy one
        short-dated option (or stand aside). Returns the number of tickers analysed."""
        d, s = now.date(), self.s
        smart = s.fc_mode == "smart"
        done_key = f"fc_done:{d.isoformat()}"
        if not trade:
            return 0
        if self.ledger.get_kv(done_key):
            self.status["gates"] = [f"First-candle: done for today ({self.ledger.get_kv(done_key)})"]
            return 0
        acct = self.broker.account()
        # own sleeve (src/strategy/sleeves.py): $10k + first-candle's own P&L, within the account's reserve room
        equity = min(max(0.0, acct.equity - s.reserve_capital), self._sleeve(sl.FC))
        peak = max(float(self.ledger.get_kv("fc_peak_equity", 0) or 0), equity)
        self.ledger.set_kv("fc_peak_equity", peak)
        phase2 = bool(self.ledger.get_kv("fc_phase2_reached")) or equity >= s.fc_phase2_equity
        if phase2 and not self.ledger.get_kv("fc_phase2_reached"):
            self.ledger.set_kv("fc_phase2_reached", d.isoformat())
            self.notifier.send(f"🎯 Trading equity reached {s.fc_phase2_equity:,.0f} - phase 2",
                               f"<p>Position size is now x{s.fc_phase2_scale:g} of phase 1 and the account floor is "
                               f"{s.fc_phase2_floor:,.0f}. Consider withdrawing the starting capital.</p>",
                               dedupe_key="fc_phase2")
        self.status.update({"account_equity": acct.equity, "trading_equity": equity, "buying_power": acct.buying_power,
                            "bot_day_pnl": self.ledger.realized_pnl_on(d)})
        reasons = []
        if s.fc_skip_fomc_cpi and (d in FOMC_DECISION_DAYS or d in CPI_RELEASE_DAYS):
            reasons.append("FOMC/CPI day - no first-candle trade")
        adjacent = fomc_adjacent(d) if smart and s.fc_skip_fomc_adjacent else None
        if adjacent:
            reasons.append(f"{adjacent} - no first-candle trade (all 9 such trades lost in 2024-26)")
        event = self.calendar.active_blackout(now)
        if event:
            reasons.append(f"Event blackout: {event.name}")
        reasons += account_gate(s, equity, *self._main_counts(d)).reasons
        if not s.auto_trade:
            reasons.append("Auto-trade off (alerts only)")
        profile, mult, size_notes = "classic", 1.0, []
        if smart:
            returns = self._fc_returns()
            profile, profile_why = fc.profile_for(returns, s)
            mult, size_notes = fc.size_multiplier(returns, phase2, s)
            floor = fc.floor_reason(equity, phase2, s)
            if floor:
                reasons.append(floor)
                self.notifier.send("🛑 Account floor reached - first-candle paused", f"<p>{html.escape(floor)}</p>",
                                   dedupe_key=f"fc_floor:{d.isoformat()}")
            self._fc_today(d, mode="smart", profile=profile, profile_reason=profile_why, phase=2 if phase2 else 1,
                           size_mult=round(mult, 3), size_notes=size_notes, equity=round(equity, 2),
                           events=[e.name for e in self.calendar.events_on(d)] + ([adjacent] if adjacent else []))
        else:
            closed = [t for t in reversed(self.ledger.trades()) if t["status"] == "CLOSED"
                      and (t.get("notes") or "").startswith(fc.STRATEGY_TAG)]
            kill = fc.kill_switch(closed, equity, peak, s)
            if kill:
                reasons.append(kill)
                self.notifier.send("🛑 First-candle kill switch", f"<p>{html.escape(kill)}</p><p>No new first-candle trades while this holds. "
                                   f"Open trades are still managed. Review on paper, then adjust the fc_kill_* settings "
                                   f"to resume.</p>",
                                   dedupe_key=f"fc_kill:{d.isoformat()}")
            self._fc_today(d, mode="classic", equity=round(equity, 2))
        self.status["gates"] = reasons or ["OPEN - first-candle entries allowed"]
        if reasons:
            self._fc_today(d, decision="NO TRADE", reason="; ".join(reasons))
            return 0

        pick = self.ledger.get_kv(f"fc_pick:{d.isoformat()}")
        if not pick:
            scores = {}
            for t in s.fc_tickers:
                try:
                    bars = self.market.bars(t, now, days=21)
                    score = fc.scan_score(bars, self.market.daily_closes(t, now, sessions=25), d)
                except MarketDataUnavailable as exc:
                    self.market.health[f"scan:{t}"] = str(exc)[:200]
                    continue
                if score is not None:
                    scores[t] = score
            if not scores:
                return 0
            pick = max(scores, key=scores.get)
            self.ledger.set_kv(f"fc_pick:{d.isoformat()}", pick)
            self.ledger.log("INFO", f"First-candle pick {pick}: " + ", ".join(f"{k} {v:.4f}" for k, v in scores.items()))
            self._fc_today(d, pick=pick, scores={k: round(v, 5) for k, v in scores.items()})
        try:
            bars = self.market.bars(pick, now)
            closes = self.market.daily_closes(pick, now, sessions=25)
        except MarketDataUnavailable as exc:
            self._data_outage(now)
            self.market.health[f"scan:{pick}"] = str(exc)[:200]
            return 0
        verdict, x = fc.find_setup(pick, bars, closes, d, s.fc_last_break_bar)
        if verdict == "wait":
            self.status["gates"] = [f"First-candle: {pick} {x}"]
            self._fc_today(d, decision="WAITING", reason=f"{pick}: {x}")
            return 1
        if verdict == "reject":
            self.ledger.set_kv(done_key, f"{pick}: {x}")
            self.ledger.record_signal(d, pick, "-", 0, 0, 0, 0, {}, "BLOCKED", f"first candle: {x}")
            self._fc_today(d, decision="NO TRADE", reason=f"{pick}: {x}")
            return 1
        plan = None
        if smart:
            gap_ok = fc.gap_agrees(bars, closes, d, x.direction)
            plan, why = fc.plan_for(pick, gap_ok, profile, mult, s)
            self._fc_today(d, direction=x.direction, gap_agrees=gap_ok,
                           grade=plan.label if plan else why)
            if plan is None:
                self.ledger.set_kv(done_key, f"{pick} {x.direction} breakout - {why}")
                self.ledger.record_signal(d, pick, x.direction, 100, x.entry_ref, 0, 0,
                                          {"or_high": x.or_high, "or_low": x.or_low}, "BLOCKED", why)
                self._fc_today(d, decision="NO TRADE", reason=f"{pick} {x.direction} breakout - {why}")
                return 1
        shock = self._market_shock()                # news only now that there is a trade to place
        if shock.blocked:                           # no done_key: the next run may still enter
            self.status["gates"] = [shock.reason]
            self._fc_today(d, decision="NO TRADE", reason=shock.reason)
            return 1
        self.ledger.set_kv(done_key, f"{pick} {x.direction} breakout")
        self._first_candle_enter(x, now, equity, plan)
        return 1

    def _first_candle_enter(self, setup, now: datetime, equity: float, plan=None) -> bool:
        s, d = self.s, now.date()
        sign = 1 if setup.direction == "bull" else -1
        target = round(setup.entry_ref + sign * s.fc_target_mult * setup.range, 2)
        try:
            chain = self.market.chain(setup.ticker, d, max_dte=7)
        except MarketDataUnavailable as exc:
            self._error("first-candle option chain unavailable", exc)
            self._fc_today(d, decision="NO TRADE", reason=f"option chain unavailable: {exc}")
            return False
        if plan is None:                             # classic mode
            expiry, delta, premium_pct, label = fc.expiry_for(d, s.fc_friday_dte), s.fc_delta, s.fc_premium_pct, "classic"
        else:
            expiry = d if plan.dte == 0 else fc.next_trading_day(d)
            delta, premium_pct, label = plan.delta, plan.premium_pct, plan.label
        contract = fc.choose_contract(chain, setup.direction, setup.entry_ref, expiry, delta)
        if contract:                                 # chain may be up to 60 s old: price the order on a live quote
            bid, ask = self._option_bid_ask(contract.symbol)
            if bid > 0 and ask > 0:
                contract.bid, contract.ask = bid, ask
        premium_pct = min(premium_pct, s.fc_max_trade_pct)   # hard cap: one trade never risks more than this
        qty = fc.contracts_for(equity, contract.ask, premium_pct, s.fc_max_trade_pct) if contract else 0
        comps = {"or_high": setup.or_high, "or_low": setup.or_low, "range": round(setup.range, 2), "plan": label,
                 "premium_pct": round(premium_pct, 4)}
        reserve_note = ""
        if contract and qty >= 1:                    # hard guard: never dip into reserve_capital
            try:
                acct = self.broker.account()
                room = reserve_room(s, acct.equity, self.broker.positions())
            except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
                room, reserve_note = 0.0, f"reserve check failed ({exc})"[:120]
            fit = int(room // (contract.ask * 100)) if contract.ask > 0 else 0
            if fit < qty:
                reserve_note = reserve_note or f"reserve {s.reserve_capital:,.0f}: room {room:,.0f} fits {fit} contract(s)"
                qty = fit
        if not contract or qty < 1:
            why = ("no contract near the target delta" if not contract else reserve_note
                   or f"1 contract ({contract.ask * 100:,.0f}) > {s.fc_max_trade_pct:.0%} of equity (fc_max_trade_pct)")
            self.ledger.record_signal(d, setup.ticker, setup.direction, 100, setup.entry_ref, 0, target, comps, "BLOCKED", why)
            self._fc_today(d, decision="NO TRADE", reason=why)
            return False
        fill = self.execution.buy_option(contract.symbol, qty, contract.bid, contract.ask,   # Schwab bid/ask
                                         requote=self._option_bid_ask, max_chase_pct=s.fc_entry_chase_pct,
                                         chase_rounds=s.fc_entry_chase_rounds)
        if not fill.filled:
            self._error(f"first-candle entry {contract.symbol} did not fill", RuntimeError("no fill"))
            self._fc_today(d, decision="NO TRADE", reason=f"order for {contract.symbol} did not fill")
            return False
        tid = self.ledger.open_trade(
            trade_date=d.isoformat(), broker=self.broker.name, underlying=setup.ticker, symbol=contract.symbol,
            asset_class="option", direction=setup.direction, qty=fill.qty, entry_price=fill.avg_price,
            underlying_target=target, signal_score=100, entry_order_id=fill.order_ids[-1],
            notes=f"{fc.STRATEGY_TAG}|delta {contract.delta:.2f}|exp {contract.expiry}|range {setup.range:.2f}|{label}",
        )
        greeks = {"delta": contract.delta, "gamma": contract.gamma, "iv": contract.iv, "oi": contract.open_interest,
                  "volume": contract.volume, "bid": contract.bid, "ask": contract.ask}
        self.ledger.set_kv(f"fc_trade:{tid}", {"direction": setup.direction, "entry_ref": setup.entry_ref,
                                               "range": setup.range, "break_bar": setup.break_bar.isoformat(),
                                               "target": target, "progress_ok": False, "plan": label,
                                               "premium_pct": premium_pct, "greeks_at_entry": greeks})
        self.ledger.record_signal(d, setup.ticker, setup.direction, 100, setup.entry_ref, 0, target, comps,
                                  "TRADED_OPTION", contract.symbol)
        premium = round(fill.avg_price * fill.qty * 100, 2)
        self._fc_today(d, decision="TRADED", reason=f"{setup.ticker} {setup.direction} breakout - {label}",
                       contract=contract.symbol, qty=fill.qty, fill=fill.avg_price, premium=premium, trade_id=tid)
        self.notifier.send(
            f"🚀 OPENED {contract.symbol} x{fill.qty:g} @ {fill.avg_price:.2f} (first-candle {setup.direction})",
            table([{"Underlying": setup.ticker, "Direction": setup.direction, "Plan": label, "Contract": contract.symbol,
                    "Delta": round(contract.delta, 2), "IV": round(contract.iv, 3), "Qty": fill.qty, "Fill": fill.avg_price,
                    "Premium $": premium, "Premium % of equity": f"{premium / equity:.1%}" if equity else "",
                    "Candle range": round(setup.range, 2), "Underlying target": target,
                    "Broker": f"{self.broker.name}{' (paper)' if self.broker.is_paper else ' (LIVE)'}"}])
            + f"<p>No stop loss (premium is the risk). Exits: target, back at entry after +{s.fc_breakeven_after:g}x range, "
              f"no progress by 10:00 CT, or {s.flatten_minutes_before_close} min before the close.</p>",
        )
        return True

    # ------------------------------------------------ FOMC reaction trade (paper only)
    def fomc_paper(self, now: datetime) -> None:
        """Simulated 0DTE SPX trade on FOMC decision days (src/strategy/fomc_react.py). Never places broker orders:
        fills are the live Schwab ask (entry) and bid (exit). State: ledger kv fomc_paper:<date>, closed trades in
        fomc_paper_log."""
        s, d = self.s, now.date()
        if not s.fomc_paper or d not in FOMC_DECISION_DAYS or now < market_open_dt(d):
            return
        key = f"fomc_paper:{d.isoformat()}"
        rec = self.ledger.get_kv(key) or {"date": d.isoformat(), "status": "WAITING", "reason": "entry at 14:20 ET"}
        if rec["status"] == "OPEN":
            self._fomc_manage(rec, now)
        elif rec["status"] == "WAITING":
            self._fomc_enter(rec, now)
        self.ledger.set_kv(key, rec)
        self.status["fomc_paper"] = rec

    def _spy_price(self, bars_today) -> float | None:
        try:
            bid, ask = self.broker.quote("SPY")
            if bid > 0 and ask > 0:
                return (bid + ask) / 2.0
        except Exception as exc:  # noqa: BLE001 - fall back to the last closed bar
            log.info("SPY quote unavailable: %s", exc)
        return float(bars_today["close"].iloc[-1]) if bars_today is not None and len(bars_today) else None

    def _fomc_enter(self, rec: dict, now: datetime) -> None:
        s, d = self.s, now.date()
        entry_at = datetime.combine(d, dtime(14, 20), tzinfo=ET)
        if now < entry_at:
            return
        if now > entry_at + timedelta(minutes=fr.ENTRY_WINDOW_MIN):
            rec.update(status="SKIPPED", reason="missed the 14:20-14:30 entry window")
            return
        try:
            bars = day_slice(self.market.bars("SPY", now), d)
        except MarketDataUnavailable as exc:
            rec["reason"] = f"SPY bars unavailable: {exc}"[:200]
            return
        side, why = fr.direction(bars)
        rec["signal"] = why
        if side is None:
            if "unchanged" in why:
                rec.update(status="SKIPPED", reason=why)
            return
        try:
            chain = self.market.chain(s.fomc_symbol, d, max_dte=0)
        except MarketDataUnavailable as exc:
            rec["reason"] = f"{s.fomc_symbol} chain unavailable: {exc}"[:200]
            return
        contract = fc.choose_contract(chain, side, chain.spot, d, s.fomc_delta)
        if contract:
            bid, ask = self._option_bid_ask(contract.symbol)
            if bid > 0 and ask > 0:
                contract.bid, contract.ask = bid, ask
        ref = self._spy_price(bars)
        if not contract or contract.ask <= 0 or ref is None:
            rec["reason"] = "no 0DTE contract near the target delta" if not contract else "no ask / SPY price yet"
            return
        stop, target = fr.levels(ref, side, s.fomc_stop_pct, s.fomc_rr)
        rec.update(status="OPEN", reason="", side=side, contract=contract.symbol, put_call=contract.put_call,
                   strike=contract.strike, delta=round(contract.delta, 2), qty=s.fomc_qty, entry=contract.ask,
                   entry_bid=contract.bid, entry_ts=now.isoformat(timespec="seconds"), index_at_entry=chain.spot,
                   entry_ref=round(ref, 2), stop=stop, target=target, last_ref=round(ref, 2))
        self.ledger.log("INFO", f"FOMC paper: bought {contract.symbol} x{s.fomc_qty} @ {contract.ask:.2f} ({why})")
        self.notifier.send(
            f"📝 PAPER {s.fomc_symbol} FOMC trade: bought {contract.symbol} x{s.fomc_qty} @ {contract.ask:.2f}",
            table([{"Signal": why, "Direction": side, "Contract": contract.symbol, "Delta": round(contract.delta, 2),
                    "Fill (ask)": contract.ask, "Premium $": round(contract.ask * 100 * s.fomc_qty, 2),
                    f"{s.fomc_symbol}": chain.spot, "SPY entry": round(ref, 2), "SPY stop": stop, "SPY target": target}])
            + f"<p>Simulated only - no order was sent to the broker. Exit: SPY stop/target (1:{s.fomc_rr:g}) "
              f"or {s.fomc_exit} ET.</p>",
            dedupe_key=f"fomc_paper_open:{d.isoformat()}",
        )

    def _fomc_manage(self, rec: dict, now: datetime) -> None:
        s, d = self.s, now.date()
        bars = None
        try:
            bars = day_slice(self.market.bars("SPY", now), d)
        except MarketDataUnavailable as exc:
            log.warning("FOMC paper: SPY bars unavailable: %s", exc)
        price = self._spy_price(bars)
        if price is not None:
            rec["last_ref"] = round(price, 2)
        if now >= market_close_dt(d):                  # missed the exit: cash-settles at intrinsic value
            try:
                index_px = self.market.chain(s.fomc_symbol, d, max_dte=0).spot
            except MarketDataUnavailable:
                index_px = float(rec["index_at_entry"]) * (price or rec["entry_ref"]) / float(rec["entry_ref"])
            self._fomc_close(rec, now, fr.intrinsic(rec["put_call"], float(rec["strike"]), index_px), "SETTLED")
            return
        reason = fr.exit_reason(rec, price, now, fr.parse_hhmm(s.fomc_exit))
        if not reason:
            return
        bid, _ask = self._option_bid_ask(rec["contract"])
        if bid <= 0:
            rec["reason"] = f"{reason}: no bid yet - retrying"
            return
        self._fomc_close(rec, now, bid, reason)

    def _fomc_close(self, rec: dict, now: datetime, price: float, reason: str) -> None:
        s = self.s
        pnl = fr.pnl(float(rec["entry"]), price, int(rec["qty"]), s.fomc_fee)
        rec.update(status="CLOSED", exit=round(price, 2), exit_reason=reason, exit_ts=now.isoformat(timespec="seconds"),
                   pnl=pnl, reason="")
        history = self.ledger.get_kv("fomc_paper_log") or []
        self.ledger.set_kv("fomc_paper_log", history + [dict(rec)])
        total = round(sum(float(x.get("pnl") or 0) for x in history) + pnl, 2)
        self.ledger.log("INFO", f"FOMC paper: closed {rec['contract']} {reason} @ {price:.2f}, P&L {pnl:+,.2f}")
        self.notifier.send(
            f"{'✅' if pnl >= 0 else '🔻'} PAPER {s.fomc_symbol} FOMC trade closed {reason} P&L {pnl:+,.2f}",
            table([{"Contract": rec["contract"], "Qty": rec["qty"], "Entry (ask)": rec["entry"], "Exit (bid)": round(price, 2),
                    "Reason": reason, "SPY entry": rec["entry_ref"], "SPY exit": rec.get("last_ref"), "P&L $": pnl,
                    "All FOMC paper trades $": total}]) + "<p>Simulated only - no broker orders.</p>",
            dedupe_key=f"fomc_paper_close:{rec['date']}",
        )

    # ------------------------------------------------ last-45-minute fade (paper only)
    def last45_paper(self, now: datetime) -> None:
        """Simulated XSP 0DTE debit spread from 15:15 ET, held to the 16:00 cash settlement (src/strategy/last45.py).
        Never places broker orders: legs filled at the live Schwab ask (long) and bid (short). State: ledger kv
        last45_paper:<date>; an unsettled spread's date in last45_paper_open (the engine stops before 16:00, so the
        next cycle settles it); closed trades in last45_paper_log."""
        s, d = self.s, now.date()
        pending = self.ledger.get_kv("last45_paper_open")
        if pending:
            rec = self.ledger.get_kv(f"last45_paper:{pending}") or {}
            if rec.get("status") == "OPEN":
                self._l45_settle(rec, now)
                self.ledger.set_kv(f"last45_paper:{pending}", rec)
            if rec.get("status") != "OPEN":
                self.ledger.set_kv("last45_paper_open", None)
            if pending == d.isoformat():
                self.status["last45_paper"] = rec
        if not s.l45_paper or not is_trading_day(d) or now.time() < l45.SIGNAL_AT:
            return
        key = f"last45_paper:{d.isoformat()}"
        rec = self.ledger.get_kv(key) or {"date": d.isoformat(), "status": "WAITING", "reason": "signal at 15:15 ET"}
        if rec["status"] == "WAITING":
            self._l45_enter(rec, now)
            self.ledger.set_kv(key, rec)
            if rec["status"] == "OPEN":
                self.ledger.set_kv("last45_paper_open", rec["date"])
        self.status["last45_paper"] = rec

    def _l45_enter(self, rec: dict, now: datetime) -> None:
        s, d = self.s, now.date()
        if now > l45.confirm_deadline(d):
            rec.update(status="SKIPPED",
                       reason="no 15:10-15:25 bar closed our way" if rec.get("side") else "missed the 15:15 signal")
            return
        try:
            bars = day_slice(self.market.bars("SPY", now), d)
        except MarketDataUnavailable as exc:
            rec["reason"] = f"SPY bars unavailable: {exc}"[:200]
            return
        if "votes" not in rec:                                    # freeze the 15:15 vote
            score, detail = l45.votes(bars)
            rec.update(votes=score, vote_detail=detail)
            if abs(score) < s.l45_min_votes:
                rec.update(status="SKIPPED", reason=f"net fade vote {score:+d}, need {s.l45_min_votes}")
                return
            rec["side"] = "bull" if score > 0 else "bear"
        confirmed = l45.confirmation(bars, rec["side"], d)
        if confirmed is None:
            rec["reason"] = f"{rec['side']} vote {rec['votes']:+d}: waiting for a 5-min bar closing our way"
            return
        if now > confirmed + timedelta(minutes=l45.ENTRY_GRACE_MIN):
            rec.update(status="SKIPPED", reason=f"confirmation at {confirmed:%H:%M} missed")
            return
        try:
            chain = self.market.chain(s.l45_symbol, d, max_dte=0)
        except MarketDataUnavailable as exc:
            rec["reason"] = f"{s.l45_symbol} chain unavailable: {exc}"[:200]
            return
        pc, long_k, short_k = l45.strikes(chain.spot, rec["side"])
        legs = {o.strike: o for o in chain.for_expiry(d) if o.put_call == pc and o.strike in (long_k, short_k)}
        if len(legs) < 2:
            rec["reason"] = f"no {d} {pc} {long_k:g}/{short_k:g} in the {s.l45_symbol} chain"
            return
        long_o, short_o = legs[long_k], legs[short_k]
        for o in (long_o, short_o):
            bid, ask = self._option_bid_ask(o.symbol)
            if bid > 0 and ask > 0:
                o.bid, o.ask = bid, ask
        if long_o.ask <= 0 or short_o.bid <= 0:
            rec["reason"] = "no ask on the long leg / bid on the short leg yet"
            return
        debit = round(long_o.ask - short_o.bid, 2)
        qty = l45.size(debit, s.l45_budget, s.l45_fee)
        if qty < 1:
            rec.update(status="SKIPPED", reason=f"debit {debit:.2f}: over the ${s.l45_budget:,.0f} budget "
                                                f"or under {l45.MIN_EDGE:.2f} left to gain")
            return
        rec.update(status="OPEN", reason="", put_call=pc, long=long_o.symbol, short=short_o.symbol, long_k=long_k,
                   short_k=short_k, long_ask=long_o.ask, short_bid=short_o.bid, debit=debit, qty=qty,
                   risk=round(debit * 100 * qty + 2 * s.l45_fee * qty, 2), index_at_entry=chain.spot,
                   spy_at_entry=rec["vote_detail"].get("spy"), entry_ts=now.isoformat(timespec="seconds"),
                   confirmed=f"{confirmed:%H:%M}")
        parts = ", ".join(f"{k} {rec['vote_detail'][k]:+d}" for k in ("ema", "last_60m", "vwap", "open", "range"))
        why = f"vote {rec['votes']:+d} ({parts})"
        self.ledger.log("INFO", f"Last-45 paper: bought {qty}x {s.l45_symbol} {pc} {long_k:g}/{short_k:g} @ {debit:.2f} {why}")
        self.notifier.send(
            f"📝 PAPER {s.l45_symbol} last-45 spread: {qty}x {pc} {long_k:g}/{short_k:g} @ {debit:.2f}",
            table([{"Signal": why, "Direction": rec["side"], "Buy (ask)": f"{long_o.symbol} {long_o.ask:.2f}",
                    "Sell (bid)": f"{short_o.symbol} {short_o.bid:.2f}", "Debit": debit, "Spreads": qty,
                    "Max loss $": rec["risk"], "Max gain $": round((l45.WIDTH - debit) * 100 * qty - 2 * s.l45_fee * qty, 2),
                    s.l45_symbol: chain.spot}])
            + "<p>Simulated only - no order was sent to the broker. Held to the 16:00 cash settlement.</p>",
            dedupe_key=f"last45_paper_open:{d.isoformat()}",
        )

    def _l45_settle(self, rec: dict, now: datetime) -> None:
        """Settle at the XSP 15:55 bar close once the session is over; retry while the bar is unavailable."""
        s, d = self.s, datetime.fromisoformat(rec["date"]).date()
        if now < market_close_dt(d):
            return
        try:
            bars = day_slice(self.market.bars(s.l45_symbol, now), d)
        except MarketDataUnavailable as exc:
            rec["reason"] = f"settlement: {s.l45_symbol} bars unavailable ({exc})"[:200]
            return
        last = bars[bars.index.time == l45.SETTLE_BAR]
        if last.empty:
            rec["reason"] = f"settlement: waiting for the {s.l45_symbol} 15:55 bar"
            return
        index_px = float(last["close"].iloc[0])
        value = l45.spread_value(rec["put_call"], float(rec["long_k"]), float(rec["short_k"]), index_px)
        pnl = l45.pnl(float(rec["debit"]), value, int(rec["qty"]), s.l45_fee)
        long_only = round((l45.intrinsic(rec["put_call"], float(rec["long_k"]), index_px) - float(rec["long_ask"])) * 100
                          - s.l45_fee, 2)                        # 1 long option alone, for comparison
        rec.update(status="CLOSED", reason="", settle_px=round(index_px, 2), value=round(value, 2), pnl=pnl,
                   long_only_pnl=long_only, exit_ts=now.isoformat(timespec="seconds"))
        history = self.ledger.get_kv("last45_paper_log") or []
        self.ledger.set_kv("last45_paper_log", history + [dict(rec)])
        total = round(sum(float(x.get("pnl") or 0) for x in history) + pnl, 2)
        self.ledger.log("INFO", f"Last-45 paper: settled {rec['put_call']} {rec['long_k']:g}/{rec['short_k']:g} at "
                                f"{index_px:.2f}, P&L {pnl:+,.2f}")
        self.notifier.send(
            f"{'✅' if pnl >= 0 else '🔻'} PAPER {s.l45_symbol} last-45 spread settled {rec['date']} P&L {pnl:+,.2f}",
            table([{"Spread": f"{rec['qty']}x {rec['put_call']} {rec['long_k']:g}/{rec['short_k']:g}",
                    "Debit": rec["debit"], f"{s.l45_symbol} entry": rec["index_at_entry"], "Settlement": round(index_px, 2),
                    "Value": round(value, 2), "P&L $": pnl, "All last-45 paper trades $": total}])
            + "<p>Simulated only - no broker orders.</p>",
            dedupe_key=f"last45_paper_close:{rec['date']}",
        )

    # ------------------------------------------------ QQQ +2 sigma VWAP fade (paper only)
    def qqq_fade_paper(self, now: datetime) -> None:
        """Four simulated books of QQQ 1DTE puts on a +2 sigma VWAP snap-back (src/strategy/qqq_fade.py): flat or
        scale-in, entered at the signal or after a confirming red candle. Never places broker orders: fills are
        simulated on live Schwab quotes. State: ledger kv qqq_fade_paper_books (each book's open position, any day),
        qqq_fade_paper:<date> (every signal and what each book did), qqq_fade_paper_log (closed positions)."""
        s, d = self.s, now.date()
        books = self.ledger.get_kv("qqq_fade_paper_books") or {}
        if any(books.values()):
            for name, pos in books.items():
                if pos:
                    books[name] = self._qf_manage(pos, now)
            self.ledger.set_kv("qqq_fade_paper_books", books)
        if not s.qf_paper or not is_trading_day(d) or now < market_open_dt(d) + timedelta(minutes=20):
            return
        key = f"qqq_fade_paper:{d.isoformat()}"
        rec = self.ledger.get_kv(key) or {"date": d.isoformat(), "signals": [], "last_signal_bar": None}
        if now.time() < qf.TIME_EXIT and now.timestamp() % (BAR_MINUTES * 60) >= SCAN_DELAY_SECONDS:
            self._qf_scan(rec, books, now)                # after the vendor has finalised the bar that just closed
            self.ledger.set_kv(key, rec)
            self.ledger.set_kv("qqq_fade_paper_books", books)
        self.status["qqq_fade_paper"] = {"open": {k: v["symbol"] for k, v in books.items() if v},
                                         "signals": len(rec["signals"])}

    def _qf_scan(self, rec: dict, books: dict, now: datetime) -> None:
        s, d = self.s, now.date()
        try:
            bars = day_slice(self.market.bars("QQQ", now), d)
        except Exception as exc:  # noqa: BLE001 - MarketDataUnavailable or no QQQ feed: a paper step just waits
            log.warning("QQQ fade paper: bars unavailable (%s)", exc)
            return
        for sig in rec["signals"]:                        # confirm entries waiting for the next candle
            if sig.get("confirm") == "WAITING":
                self._qf_confirm(sig, bars, books, now)
        new = [x for x in qf.signals(bars) if x["bar"] > (rec.get("last_signal_bar") or "")]
        if not new:
            return
        rec["last_signal_bar"] = new[-1]["bar"]
        rec["signals"] += new
        for x in new[:-1]:
            x.update(status="SKIPPED", reason="missed (engine not running)")
        sig = new[-1]
        if now > qf.bar_close(sig["bar"]) + timedelta(minutes=qf.ENTRY_GRACE_MIN):
            sig.update(status="SKIPPED", reason="missed (engine not running)")
            return
        g, src = self._zero_gex("QQQ", now)
        flip = g.gamma_flip if g else None
        sig.update(zero_gamma=flip, net_gex=round(g.net_gex, 1) if g else None, zero_gamma_src=src)
        if s.qf_require_pos_gamma and (flip is None or sig["spot"] <= flip):
            sig.update(status="SKIPPED", reason="zero gamma unknown" if flip is None else f"below zero gamma {flip:g}")
            return
        sig.update(status="SIGNAL", confirm="WAITING", books={})
        if s.qf_now_books:
            self._qf_enter(sig, [b for b in qf.BOOKS if b.endswith("_now")], books, now)

    def _zero_gex(self, ticker: str, now: datetime):
        """(0DTE GexResult, source): gexbot when a key is configured and answers, else our own levels from the
        Schwab chain - the same profile the GEX ideas use (gex_plan.profile, 0DTE levels all day)."""
        from ..strategy import gex_plan as gp

        levels = getattr(self.market, "gexbot_levels", None)
        g = levels(ticker, now, view="zero") if levels else None
        if g is not None:
            return g, "gexbot"
        try:
            chain = self.market.chain(ticker, now.date(), max_dte=gp.CHAIN_DAYS)
            p = gp.profile(chain, now, "auto")
        except Exception as exc:  # noqa: BLE001 - unknown zero gamma: the filter skips the signal
            log.warning("Zero-gamma chain for %s failed: %s", ticker, exc)
            return None, ""
        return (p.gex, getattr(chain, "source", "schwab")) if p is not None else (None, "")

    def _qf_confirm(self, sig: dict, bars, books: dict, now: datetime) -> None:
        ok = qf.confirmed(bars, sig["bar"])
        if ok is None:
            return
        sig["confirm"] = "RED" if ok else "GREEN"
        confirm_books = [b for b in qf.BOOKS if b.endswith("_confirm") and b not in self.s.qf_books_off]
        if not ok:
            sig["books"].update({b: "skipped: next candle green" for b in confirm_books})
            return
        if now > qf.bar_close(sig["bar"]) + timedelta(minutes=5 + qf.ENTRY_GRACE_MIN):
            sig["books"].update({b: "skipped: confirmation missed" for b in confirm_books})
            return
        self._qf_enter(sig, confirm_books, books, now)

    def _qf_enter(self, sig: dict, names: list[str], books: dict, now: datetime) -> None:
        """One simulated ladder fill shared by the books entering now (each skips if it already holds a put)."""
        s, d = self.s, now.date()
        free = [b for b in names if not books.get(b)]
        sig["books"].update({b: "skipped: already holding" for b in names if b not in free})
        if not free:
            return
        try:
            chain = self.market.chain("QQQ", d, max_dte=5)
        except MarketDataUnavailable as exc:
            sig["books"].update({b: f"skipped: chain unavailable ({exc})"[:120] for b in free})
            return
        expiry = qf.next_expiry([o.expiry for o in chain.options], d)
        k = qf.put_strike(chain.spot)
        opt = next((o for o in chain.options if o.expiry == expiry and o.put_call == "P" and o.strike == k), None)
        if opt is None:
            sig["books"].update({b: f"skipped: no {expiry} P {k:g}" for b in free})
            return
        bid, ask = self._option_bid_ask(opt.symbol)
        fill = (self.execution.paper_buy_option(opt.symbol, bid, ask, self._option_bid_ask,
                                                s.fc_entry_chase_pct, s.fc_entry_chase_rounds)
                if ask > 0 else {"price": 0.0, "how": "no ask", "seconds": 0.0})
        if fill["price"] <= 0:
            sig["books"].update({b: f"skipped: no fill ({fill['how']})" for b in free})
            return
        px = fill["price"]
        for b in free:
            pos = qf.new_position(b, opt.symbol, px, s.qf_flat_qty)
            pos.update(date=d.isoformat(), expiry=expiry.isoformat(), strike=k, signal_bar=sig["bar"],
                       entry_ts=now.isoformat(timespec="seconds"), bid_at_entry=bid, ask_at_entry=ask,
                       fill_how=fill["how"], fill_seconds=fill["seconds"], saved_vs_ask=round(ask - px, 2),
                       spread_pct=round(100 * (ask - bid) / ask, 1) if bid > 0 else None,
                       seen_after_close_s=int(now.timestamp() - qf.bar_close(sig["bar"]).timestamp()),
                       qqq_at_entry=chain.spot)
            books[b] = pos
            sig["books"][b] = f"bought {pos['qty']} @ {px:.2f}"
        why = f"z {sig['z_prev']:+.2f} -> {sig['z']:+.2f}, VWAP {sig['vwap']}, zero gamma {sig.get('zero_gamma')}"
        self.ledger.log("INFO", f"QQQ fade paper: {', '.join(free)} bought {opt.symbol} @ {px:.2f} ({fill['how']}; "
                                f"bid/ask {bid:.2f}/{ask:.2f}; {why})")
        self.notifier.send(
            f"📝 PAPER QQQ fade ({', '.join(free)}): {opt.symbol} @ {px:.2f}",
            table([{"Books": ", ".join(f"{b} {books[b]['qty']}x" for b in free), "Signal": why, "QQQ": chain.spot,
                    "Bid / ask": f"{bid:.2f} / {ask:.2f}", "Simulated fill": f"{px:.2f} ({fill['how']})"}])
            + "<p>Simulated only - no order was sent to the broker.</p>",
            dedupe_key=f"qqq_fade_paper_open:{'+'.join(free)}:{sig['bar']}",
        )

    def _qf_manage(self, pos: dict, now: datetime) -> dict | None:
        """Advance one book's position on the live quote; returns it, or None once it is closed and logged.
        A position left open from an earlier day closes at once."""
        s = self.s
        bid, ask = self._option_bid_ask(pos["symbol"])
        if bid <= 0:
            pos["note"] = "no bid - exit check waiting"
            return pos
        pos.update(last_bid=bid, note="")
        why = "TIME" if now.date().isoformat() > pos["date"] else qf.update(pos, bid, ask, now)
        if why is None:
            return pos
        fill = self.execution.paper_sell_option(pos["symbol"], bid, ask, self._option_bid_ask,
                                                urgent=why in ("STOP", "BREAKEVEN"))
        pnl = qf.close(pos, fill["price"], s.qf_fee)
        pos.update(exit=fill["price"], exit_how=fill["how"], exit_reason=why, exit_ts=now.isoformat(timespec="seconds"),
                   pnl=pnl, ret_pct=round(100 * pnl / (pos["paid"] * 100), 1))
        history = self.ledger.get_kv("qqq_fade_paper_log") or []
        self.ledger.set_kv("qqq_fade_paper_log", history + [dict(pos)])
        total = round(sum(float(x.get("pnl") or 0) for x in history if x.get("book") == pos["book"]) + pnl, 2)
        self.ledger.log("INFO", f"QQQ fade paper {pos['book']}: closed {pos['symbol']} ({why}, {fill['how']}), "
                                f"P&L {pnl:+,.2f} [{'; '.join(pos['fills'])}]")
        self.notifier.send(
            f"{'✅' if pnl >= 0 else '🔻'} PAPER QQQ fade {pos['book']} closed ({why}) P&L {pnl:+,.2f}",
            table([{"Put": pos["symbol"], "Fills": "; ".join(pos["fills"]),
                    "Exit": f"{fill['price']:.2f} ({fill['how']})",
                    "P&L $": pnl, "Return on premium %": pos["ret_pct"], f"All {pos['book']} trades $": total}])
            + "<p>Simulated only - no broker orders.</p>",
            dedupe_key=f"qqq_fade_paper_close:{pos['book']}:{pos['entry_ts']}",
        )
        return None

    # ------------------------------------------------ SPY/QQQ volume-profile sweep (paper only)
    def vp_sweep_paper(self, now: datetime) -> None:
        """SPY/QQQ sweep of a prior-day volume-profile level + VWAP 1R away + absorption (src/strategy/vp_sweep.py),
        one simulated 0DTE ATM call/put per signal, at most one open per ticker. Never places broker orders.
        State: ledger kv vps_paper_open ({ticker: position}), vps_paper:<date> (every signal and what happened),
        vps_paper_log (closed positions, with the underlying's R next to the option P&L)."""
        s, d = self.s, now.date()
        book = self.ledger.get_kv("vps_paper_open") or {}
        if any(book.values()):
            for tk, pos in book.items():
                if pos:
                    book[tk] = self._vps_manage(pos, now)
            self.ledger.set_kv("vps_paper_open", book)
        if not s.vps_paper or not is_trading_day(d) or now < market_open_dt(d) + timedelta(minutes=20):
            return
        key = f"vps_paper:{d.isoformat()}"
        rec = self.ledger.get_kv(key) or {"date": d.isoformat(), "signals": [], "last_bar": {}}
        if now.time() < vps.TIME_EXIT and now.timestamp() % (BAR_MINUTES * 60) >= SCAN_DELAY_SECONDS:
            for tk in vps.TICKERS:
                self._vps_scan(tk, rec, book, now)
            self.ledger.set_kv(key, rec)
            self.ledger.set_kv("vps_paper_open", book)
        self.status["vps_paper"] = {"open": {k: v["symbol"] for k, v in book.items() if v},
                                    "signals": len(rec["signals"])}

    def _vps_scan(self, tk: str, rec: dict, book: dict, now: datetime) -> None:
        d = now.date()
        try:
            bars = self.market.bars(tk, now)
        except Exception as exc:  # noqa: BLE001 - no bars: a paper step just waits
            log.warning("VP sweep paper: %s bars unavailable (%s)", tk, exc)
            return
        last = rec["last_bar"].get(tk) or ""
        new = [dict(x, ticker=tk) for x in vps.signals(bars, d) if x["bar"] > last]
        if not new:
            return
        rec["last_bar"][tk] = new[-1]["bar"]
        rec["signals"] += new
        for x in new[:-1]:
            x.update(status="SKIPPED", reason="missed (engine not running)")
        sig = new[-1]
        if now > vps.bar_close(sig["bar"]) + timedelta(minutes=vps.ENTRY_GRACE_MIN):
            sig.update(status="SKIPPED", reason="missed (engine not running)")
        elif book.get(tk):
            sig.update(status="SKIPPED", reason=f"already holding {book[tk]['symbol']}")
        elif any(sl.sleeve_of(t) == sl.VPS and t["underlying"] == tk for t in self.ledger.open_trades()):
            sig.update(status="SKIPPED", reason=f"already holding a {tk} VP sweep option")
        else:
            self._vps_enter(tk, sig, book, now)

    def _vps_enter(self, tk: str, sig: dict, book: dict, now: datetime) -> None:
        s, d = self.s, now.date()
        try:
            chain = self.market.chain(tk, d, max_dte=3)
        except MarketDataUnavailable as exc:
            sig.update(status="SKIPPED", reason=f"chain unavailable ({exc})"[:120])
            return
        cp = "C" if sig["side"] == "long" else "P"
        expiry = vps.nearest_expiry([o.expiry for o in chain.options], d)
        k = vps.option_strike([o.strike for o in chain.options if o.expiry == expiry and o.put_call == cp],
                              sig["entry"], sig["side"])
        opt = next((o for o in chain.options if o.expiry == expiry and o.put_call == cp and o.strike == k), None)
        if opt is None:
            sig.update(status="SKIPPED", reason=f"no {expiry} {cp} near {sig['entry']}")
            return
        if s.vps_broker:
            self._vps_broker_enter(tk, sig, opt.symbol, now)
            return
        bid, ask = self._option_bid_ask(opt.symbol)
        fill = (self.execution.paper_buy_option(opt.symbol, bid, ask, self._option_bid_ask,
                                                s.fc_entry_chase_pct, s.fc_entry_chase_rounds)
                if ask > 0 else {"price": 0.0, "how": "no ask", "seconds": 0.0})
        if fill["price"] <= 0:
            sig.update(status="SKIPPED", reason=f"no fill ({fill['how']})")
            return
        px = fill["price"]
        pos = {k2: sig[k2] for k2 in ("side", "level", "level_px", "entry", "stop", "risk", "vwap", "wick")}
        pos.update(ticker=tk, symbol=opt.symbol, expiry=expiry.isoformat(), strike=k, qty=s.vps_qty, fill=px,
                   date=d.isoformat(), signal_bar=sig["bar"], entry_ts=now.isoformat(timespec="seconds"),
                   bid_at_entry=bid, ask_at_entry=ask, fill_how=fill["how"], spot_at_entry=chain.spot,
                   seen_after_close_s=int(now.timestamp() - vps.bar_close(sig["bar"]).timestamp()))
        book[tk] = pos
        sig.update(status="ENTERED", option=opt.symbol, fill=px)
        why = (f"{sig['side']} sweep of {sig['level']} {sig['level_px']} (wick {sig['wick']}), entry {sig['entry']}, "
               f"stop {sig['stop']}, VWAP target {sig['vwap']}, flow {sig['flow']:+,}")
        self.ledger.log("INFO", f"VP sweep paper: bought {s.vps_qty} {opt.symbol} @ {px:.2f} ({fill['how']}; "
                                f"bid/ask {bid:.2f}/{ask:.2f}; {why})")
        self.notifier.send(
            f"📝 PAPER VP sweep {tk} {sig['side']}: {opt.symbol} @ {px:.2f}",
            table([{"Signal": why, "Bid / ask": f"{bid:.2f} / {ask:.2f}", "Simulated fill": f"{px:.2f} ({fill['how']})",
                    "Exit": f"{tk} at VWAP or {sig['stop']}, option -{vps.OPTION_STOP:.0%}, or 15:55"}])
            + "<p>Simulated only - no order was sent to the broker.</p>",
            dedupe_key=f"vps_paper_open:{tk}:{sig['bar']}",
        )

    def _vps_broker_enter(self, tk: str, sig: dict, symbol: str, now: datetime) -> None:
        """Buy the signal's option on the Alpaca PAPER account and book it (notes vp_sweep|...): own sleeve,
        premium = vps_risk_pct of it, reserve kept, news check last. Exits: manage_exits -> _vps_broker_exit."""
        s, d = self.s, now.date()
        if not (s.auto_trade and self.broker is not None and self.broker.is_paper):
            sig.update(status="SKIPPED", reason="auto trade off or not the paper broker")
            return
        if self.calendar.active_blackout(now):
            sig.update(status="SKIPPED", reason="event blackout")
            return
        bid, ask = self._option_bid_ask(symbol)
        if not (bid > 0 and ask >= bid):
            sig.update(status="SKIPPED", reason=f"no quote {bid}/{ask}")
            return
        sleeve = self._sleeve(sl.VPS)
        budget = sleeve * s.vps_risk_pct
        qty = sl.contracts(budget, ask * 100)
        if qty < 1:
            sig.update(status="SKIPPED", reason=f"1 contract {ask * 100:,.0f} > budget {budget:,.0f}")
            return
        try:
            room = reserve_room(s, self.broker.account().equity, self.broker.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("VP sweep reserve check failed", exc)
            sig.update(status="SKIPPED", reason="reserve check failed")
            return
        if ask * 100 * qty > room:
            sig.update(status="SKIPPED", reason=f"reserve room {room:,.0f}")
            return
        news = self._news_block()
        if news:
            sig.update(status="SKIPPED", reason=f"news: {news}"[:120])
            return
        chase = max(0.0, min(s.fc_entry_chase_pct, min(room, budget) / (ask * 100 * qty) - 1))
        fill = self.execution.buy_option(symbol, qty, bid, ask, requote=self._option_bid_ask, max_chase_pct=chase,
                                         chase_rounds=s.fc_entry_chase_rounds)
        if not fill.filled:
            sig.update(status="SKIPPED", reason="no fill")
            self._error(f"VP sweep entry {symbol} did not fill", RuntimeError("no fill"))
            return
        self.ledger.open_trade(
            trade_date=d.isoformat(), broker=self.broker.name, underlying=tk, symbol=symbol, asset_class="option",
            direction="bull" if sig["side"] == "long" else "bear", qty=fill.qty, entry_price=fill.avg_price,
            underlying_stop=sig["stop"], underlying_target=sig["vwap"], signal_score=0,
            entry_order_id=fill.order_ids[-1],
            notes=(f"{sl.VPS_TAG}|side={sig['side']}|entry={sig['entry']}|stop={sig['stop']}|risk={sig['risk']}"
                   f"|signal_bar={sig['bar']}|level={sig['level']} {sig['level_px']}"),
        )
        sig.update(status="ENTERED", option=symbol, fill=fill.avg_price, qty=fill.qty)
        self.notifier.send(
            f"🚀 OPENED {symbol} x{fill.qty:g} @ {fill.avg_price:.2f} (VP sweep {tk} {sig['side']}, paper account)",
            table([{"Signal": f"{sig['side']} sweep of {sig['level']} {sig['level_px']}", "Contract": symbol,
                    "Qty": fill.qty, "Fill": fill.avg_price, f"{tk} stop": sig["stop"], "VWAP target": sig["vwap"],
                    "Sleeve": round(sleeve), "Broker": f"{self.broker.name} (paper)"}])
            + f"<p>Exits: {tk} at VWAP or the stop, the option at -{vps.OPTION_STOP:.0%}, or 15:55.</p>",
        )

    def _vps_broker_exit(self, t: dict, now: datetime, today_bars, bid: float, flatten_at: datetime) -> str | None:
        f = _note_fields(t.get("notes"))
        if (now.date().isoformat() > t["trade_date"] or now.astimezone(ET).time() >= vps.TIME_EXIT
                or now >= flatten_at):
            return "TIME_EXIT"
        if today_bars is not None and len(today_bars) and f.get("signal_bar"):
            hit = vps.underlying_exit({"side": f.get("side"), "stop": float(f["stop"]),
                                       "signal_bar": f["signal_bar"]}, today_bars)
            if hit:
                return "STOP_LOSS" if hit[0] == "STOP" else "TARGET_VWAP"
        if bid > 0 and bid <= float(t["entry_price"]) * (1 - vps.OPTION_STOP):
            return "OPTION_STOP"
        return None

    def _vps_manage(self, pos: dict, now: datetime) -> dict | None:
        """Exit on the underlying (stop / VWAP touch on closed bars), the option stop, or the time; returns the
        position, or None once it is closed and logged. A position left from an earlier day closes at once."""
        s = self.s
        bid, ask = self._option_bid_ask(pos["symbol"])
        if bid <= 0:
            pos["note"] = "no bid - exit check waiting"
            return pos
        pos.update(last_bid=bid, note="")
        why, under_px = None, None
        if now.date().isoformat() > pos["date"] or now.astimezone(ET).time() >= vps.TIME_EXIT:
            why = "TIME"
        else:
            try:
                day = day_slice(self.market.bars(pos["ticker"], now), now.date())
                hit = vps.underlying_exit(pos, day)
                if hit:
                    why, under_px = hit
            except Exception as exc:  # noqa: BLE001 - no bars: still check the option stop
                log.warning("VP sweep paper: %s bars unavailable for exits (%s)", pos["ticker"], exc)
            if why is None and bid <= pos["fill"] * (1 - vps.OPTION_STOP):
                why = "OPTION_STOP"
        if why is None:
            return pos
        if under_px is None:
            try:
                day = day_slice(self.market.bars(pos["ticker"], now), now.date())
                under_px = float(day["close"].iloc[-1]) if not day.empty else None
            except Exception:  # noqa: BLE001
                under_px = None
        fill = self.execution.paper_sell_option(pos["symbol"], bid, ask, self._option_bid_ask,
                                                urgent=why in ("STOP", "OPTION_STOP"))
        pnl = round((fill["price"] - pos["fill"]) * 100 * pos["qty"] - 2 * s.vps_fee * pos["qty"], 2)
        pos.update(exit=fill["price"], exit_how=fill["how"], exit_reason=why, exit_ts=now.isoformat(timespec="seconds"),
                   exit_date=now.date().isoformat(), pnl=pnl,
                   ret_pct=round(100 * (fill["price"] / pos["fill"] - 1), 1),
                   underlying_exit=under_px, r=vps.r_multiple(pos, under_px) if under_px else None)
        history = self.ledger.get_kv("vps_paper_log") or []
        self.ledger.set_kv("vps_paper_log", history + [dict(pos)])
        total = round(sum(float(x.get("pnl") or 0) for x in history) + pnl, 2)
        self.ledger.log("INFO", f"VP sweep paper: closed {pos['symbol']} ({why}, {fill['how']}) @ {fill['price']:.2f}, "
                                f"P&L {pnl:+,.2f}, underlying {pos['r']}R")
        self.notifier.send(
            f"{'✅' if pnl >= 0 else '🔻'} PAPER VP sweep {pos['ticker']} closed ({why}) P&L {pnl:+,.2f}",
            table([{"Option": pos["symbol"], "Entry": pos["fill"], "Exit": f"{fill['price']:.2f} ({fill['how']})",
                    "P&L $": pnl, "Return on premium %": pos["ret_pct"], "Underlying R": pos["r"],
                    "All VP sweep trades $": total}])
            + "<p>Simulated only - no broker orders.</p>",
            dedupe_key=f"vps_paper_close:{pos['ticker']}:{pos['entry_ts']}",
        )
        return None

    # ------------------------------------------------ VRZ universe scan (paper only)
    def vrz_paper_scan(self, now: datetime) -> None:
        """While first-candle is the strategy, run the VRZ universe scan and paper-trade its signals as stock
        (the form that was profitable in docs/strategy_research.md). Same gates, sizing and exits as the live
        VRZ engine, but simulated at the live bid/ask: nothing is sent to the broker. kv vrz_paper_open / _log."""
        s, d = self.s, now.date()
        gate = session_gate(now, s, self.calendar)
        candidates, _analysed, _failed = self._vrz_candidates(now, require_chain=False)
        book = self.ledger.get_kv("vrz_paper_open") or []
        self.status["vrz_paper_open"] = len(book)
        if not candidates:
            return
        today = d.isoformat()
        n_today = sum(1 for x in book if x["date"] == today) + sum(
            1 for x in (self.ledger.get_kv("vrz_paper_log") or []) if x["date"] == today)
        earnings = set(self.ledger.get_kv(f"earnings:{today}", []) or [])
        paper_pnl = sum(float(x.get("pnl") or 0) for x in (self.ledger.get_kv("vrz_paper_log") or []))
        equity = s.stock_equity(self.broker.account().equity, paper_pnl)            # stock pool
        for sig, _chain in sorted(candidates, key=lambda c: c[0].score, reverse=True):
            block = list(gate.reasons)
            if sig.ticker in earnings:
                block.append("Earnings today")
            if any(x["ticker"] == sig.ticker for x in book):
                block.append("Already holding this underlying (paper)")
            if len(book) >= s.max_open_positions:
                block.append(f"{len(book)} paper positions open (max {s.max_open_positions})")
            if n_today >= s.max_trades_per_day:
                block.append(f"{n_today} paper trades today (max {s.max_trades_per_day})")
            if sig.direction == "bear" and not s.allow_short_stock:
                block.append("short stock disabled")
            key = f"vrz_paper_seen:{sig.ticker}:{sig.direction}:{sig.bar_time}"
            if block:
                if not self.ledger.get_kv(key):
                    self.ledger.set_kv(key, 1)
                    self.ledger.record_signal(d, sig.ticker, sig.direction, sig.score, sig.entry, sig.stop, sig.target,
                                              sig.components, "BLOCKED", "VRZ paper: " + "; ".join(block))
                continue
            bull = sig.direction == "bull"
            try:
                bid, ask = self.broker.quote(sig.ticker)
            except Exception:  # noqa: BLE001
                bid = ask = 0.0
            live = (ask if bull else bid) or sig.entry
            risk = abs(sig.entry - sig.stop)
            why = None
            if (bull and live <= sig.stop) or (not bull and live >= sig.stop) or abs(live - sig.entry) > 0.5 * risk:
                why = f"live price {live:.2f} moved too far from signal {sig.entry:.2f}"
            shares = 0 if why else size_stock(s, equity, live, sig.stop, equity, open_risk(book, s),
                                              sum(float(x["entry_price"]) * float(x["qty"]) for x in book))
            if not why and shares < 1:
                why = "size < 1 share"
            if why:
                if not self.ledger.get_kv(key):
                    self.ledger.set_kv(key, 1)
                    self.ledger.record_signal(d, sig.ticker, sig.direction, sig.score, sig.entry, sig.stop, sig.target,
                                              sig.components, "BLOCKED", f"VRZ paper: {why}")
                continue
            rec = {"id": f"{sig.ticker}-{now:%Y%m%d%H%M%S}", "date": today, "ticker": sig.ticker, "direction": sig.direction,
                   "asset_class": "stock", "qty": shares, "entry_price": round(live, 2), "stop_price": round(sig.stop, 2),
                   "target_price": round(sig.target, 2), "score": sig.score, "signal_entry": round(sig.entry, 2),
                   "opened_at": now.isoformat(timespec="seconds"), "last_price": round(live, 2)}
            book.append(rec)
            n_today += 1
            self.ledger.set_kv(key, 1)
            self.ledger.record_signal(d, sig.ticker, sig.direction, sig.score, sig.entry, sig.stop, sig.target,
                                      sig.components, "PAPER_VRZ", f"{shares} sh @ {live:.2f} (simulated)")
            self.ledger.log("INFO", f"VRZ paper: {sig.direction} {shares} {sig.ticker} @ {live:.2f}, stop {sig.stop:.2f}, "
                                    f"target {sig.target:.2f}")
            self.notifier.send(
                f"📝 PAPER VRZ {sig.ticker} {sig.direction.upper()} {shares} sh @ {live:.2f} (score {sig.score:.0f})",
                table([{"Ticker": sig.ticker, "Direction": sig.direction, "Shares": shares, "Fill": round(live, 2),
                        "Stop": round(sig.stop, 2), "Target": round(sig.target, 2), "Risk $": round(abs(live - sig.stop) * shares, 2),
                        "Score": sig.score}])
                + "<p>Simulated only - no order was sent to the broker. Exits: stop, target, momentum fade, or "
                  f"{s.flatten_minutes_before_close} min before the close.</p>",
                dedupe_key=f"vrz_paper_open:{rec['id']}",
            )
        self.ledger.set_kv("vrz_paper_open", book)
        self.status["vrz_paper_open"] = len(book)

    def vrz_paper_manage(self, now: datetime) -> None:
        """Exit checks for open VRZ paper positions (the live engine's stock exit rules), every cycle."""
        book = self.ledger.get_kv("vrz_paper_open") or []
        if not book or not is_trading_day(now.date()) or now < market_open_dt(now.date()):
            return
        flatten_at = flatten_time(now, self.s)
        keep, closed = [], []
        for rec in book:
            bars = None
            try:
                bars = day_slice(self.market.bars(rec["ticker"], now), now.date())
            except MarketDataUnavailable as exc:
                log.warning("VRZ paper: bars for %s unavailable: %s", rec["ticker"], exc)
            fading = bool(bars is not None and len(bars) and momentum_against(bars, rec["direction"]))
            bull = rec["direction"] == "bull"
            try:
                bid, ask = self.broker.quote(rec["ticker"])
            except Exception:  # noqa: BLE001
                bid = ask = 0.0
            price = (bid + ask) / 2 if bid > 0 and ask > 0 else (
                float(bars["close"].iloc[-1]) if bars is not None and len(bars) else 0.0)
            if price > 0:
                rec["last_price"] = round(price, 2)
            reason = stock_exit_reason(rec, price, self.s, now, flatten_at, fading)
            if not reason:
                keep.append(rec)
                continue
            fill = (bid if bull else ask) or price                     # sell longs at the bid, cover shorts at the ask
            if fill <= 0:
                keep.append(rec)
                continue
            pnl = round((fill - float(rec["entry_price"])) * float(rec["qty"]) * (1 if bull else -1), 2)
            risk = abs(float(rec["entry_price"]) - float(rec["stop_price"])) * float(rec["qty"])
            rec.update(exit_price=round(fill, 2), exit_reason=reason, closed_at=now.isoformat(timespec="seconds"),
                       pnl=pnl, r=round(pnl / risk, 2) if risk else None)
            closed.append(rec)
        if not closed:
            self.ledger.set_kv("vrz_paper_open", keep)
            return
        history = (self.ledger.get_kv("vrz_paper_log") or []) + closed
        self.ledger.set_kv("vrz_paper_log", history)
        self.ledger.set_kv("vrz_paper_open", keep)
        total = round(sum(float(x.get("pnl") or 0) for x in history), 2)
        for rec in closed:
            self.ledger.log("INFO", f"VRZ paper: closed {rec['ticker']} {rec['exit_reason']} @ {rec['exit_price']}, "
                                    f"P&L {rec['pnl']:+,.2f}")
            self.notifier.send(
                f"{'✅' if rec['pnl'] >= 0 else '🔻'} PAPER VRZ {rec['ticker']} closed {rec['exit_reason']} P&L {rec['pnl']:+,.2f}",
                table([{"Ticker": rec["ticker"], "Direction": rec["direction"], "Shares": rec["qty"], "Entry": rec["entry_price"],
                        "Exit": rec["exit_price"], "Reason": rec["exit_reason"], "P&L $": rec["pnl"], "R": rec["r"],
                        "All VRZ paper trades $": total}]) + "<p>Simulated only - no broker orders.</p>",
                dedupe_key=f"vrz_paper_close:{rec['id']}",
            )

    # ------------------------------------------------------------- top-20 confluence (paper)
    def top20_paper(self, now: datetime) -> None:
        """Top-20 confluence options book (src/strategy/top20.py): two simulated books, "base" (the backtest's five
        votes) and "news" (+ the LLM news vote). Never orders. kv top20:<date> = every ticker's votes and what
        happened; top20_open = open simulated trades; top20_log = closed ones."""
        d = now.date()
        book = self.ledger.get_kv("top20_open") or []
        if book:
            keep, closed = [], []
            for rec in book:
                (closed if self._t20_manage(rec, now) else keep).append(rec)
            if closed:
                self.ledger.set_kv("top20_log", (self.ledger.get_kv("top20_log") or []) + closed)
                self.ledger.set_kv("top20_open", keep)
                for rec in closed:
                    self.ledger.log("INFO", f"TOP20 {rec['book']} {rec['ticker']} {rec['kind']} closed "
                                            f"{rec['exit_reason']} P&L {rec['pnl']:+,.2f}")
        if not self.s.top20_paper or not is_trading_day(d):
            return
        key = f"top20:{d.isoformat()}"
        day = self.ledger.get_kv(key)
        if day is None:
            if not t20.in_entry_window(now):
                return
            # score all tickers once; the base book opens now, news checks follow a few per cycle (the news API
            # allows 5 a minute and each LLM verdict takes ~10-15 s - a long step would delay exit management)
            rows = self._t20_evaluate(now)
            if self.s.top20_broker:                     # real orders on the Alpaca paper account, no simulation
                opened = []
                for r in rows:
                    if r.get("trade_base"):
                        r["result_base"] = (self._t20_broker_open(r, "base", now) if self.s.top20_book == "base"
                                            else "not traded (Alpaca trades the news book)")
                    if self.s.top20_book == "base":
                        r["news_pending"] = False       # the news book is not traded: no news calls
            else:
                opened = [x for r in rows if r.get("trade_base") for x in [self._t20_open(r, "base", now)] if x]
                for r in rows:
                    if r.get("trade_base"):
                        r["result_base"] = ("opened" if any(x["ticker"] == r["ticker"] for x in opened)
                                            else "no legs/quotes")
            day = {"date": d.isoformat(), "status": "NEWS", "ts": now.isoformat(timespec="seconds"), "rows": rows}
            self._t20_add(opened)
        elif day.get("status") == "NEWS":
            pending = [r for r in day["rows"] if r.get("news_pending")]
            late = now.astimezone(ET).time() >= t20.NEWS_DEADLINE
            opened = []
            for r in pending[:t20.NEWS_PER_CYCLE] if not late else pending:
                r["news_pending"] = False
                if late:
                    r["result_news"] = "news not checked in time"
                    continue
                self._t20_news(r)
                if r.get("trade_news") and self.s.top20_broker:
                    r["result_news"] = self._t20_broker_open(r, "news", now)
                elif r.get("trade_news"):
                    rec = self._t20_open(r, "news", now)
                    r["result_news"] = "opened" if rec else "no legs/quotes"
                    if rec:
                        opened.append(rec)
            self._t20_add(opened)
            if not any(r.get("news_pending") for r in day["rows"]):
                day["status"] = "DONE"
                self.ledger.log("INFO", f"TOP20 {d}: base {sum(1 for r in day['rows'] if r.get('result_base') == 'opened')}"
                                        f", news {sum(1 for r in day['rows'] if r.get('result_news') == 'opened')} "
                                        f"simulated trades opened")
        else:
            return
        self.ledger.set_kv(key, day)

    def flow_watch(self, now: datetime) -> dict | None:
        """OPRA multi-leg package flow (read-only): every flow_every_minutes, classify the SPY/QQQ complex prints
        of the next delayed window into ledger table flow_packages; kv flow_cursor:<date> = last window end."""
        s = self.s
        d = now.date()
        if not s.flow_watch or not is_trading_day(d):
            return None
        getter = getattr(self.market, "option_trades_source", None)
        source = getter() if getter else None
        if source is None:
            self.status["flow"] = "no Alpaca option data"
            return None
        key = f"flow_cursor:{d.isoformat()}"
        open_ = market_open_dt(d)
        cursor = datetime.fromisoformat(self.ledger.get_kv(key)) if self.ledger.get_kv(key) else open_
        # at most 30 min of trades per cycle (a whole missed day takes ~2 min: exit management must not wait)
        end = min(now - flow.FREE_PLAN_DELAY, market_close_dt(d) + timedelta(minutes=15), cursor + timedelta(minutes=30))
        if end - cursor < timedelta(minutes=s.flow_every_minutes):
            return None
        prices = self.market.live_prices(list(s.flow_tickers))
        done = flow.collect_window(self.ledger.conn, source, s.flow_tickers,
                                   lambda t: (prices.get(t) or {}).get("price"), d, cursor, end,
                                   codes=set(s.flow_codes), strikes=s.flow_strikes,
                                   min_notional=s.flow_min_notional)
        self.ledger.set_kv(key, end.isoformat())
        self.status["flow"] = {"through": end.astimezone(ET).strftime("%H:%M"), **done}
        return done

    def _t20_add(self, recs: list[dict]) -> None:
        if recs:
            self.ledger.set_kv("top20_open", (self.ledger.get_kv("top20_open") or []) + recs)

    def _t20_news(self, r: dict) -> None:
        try:
            n = self.news.check(r["ticker"])
        except Exception as exc:  # noqa: BLE001 - no news verdict: the news book skips this ticker
            r.update(news_why=f"error: {exc}"[:160], trade_news=False)
            return
        r["news_llm"] = n.llm
        r["news_block"] = bool(n.blocked or (n.llm or {}).get("risk") == "block")
        r["news_why"] = (n.reason or "")[:160]
        r["news"] = r["base"] + t20.news_vote(n.llm)
        r["trade_news"] = abs(r["news"]) >= 3 and not r["news_block"]

    def _t20_levels(self, ticker: str, d) -> dict:
        row = self.ledger.conn.execute(
            "SELECT gamma_flip, net_gex FROM gex_levels WHERE trade_date=? AND ticker=? ORDER BY ts DESC LIMIT 1",
            (d.isoformat(), ticker)).fetchone()
        return {"flip": row[0], "net_gex": row[1]} if row else {"flip": None, "net_gex": None}

    def _t20_evaluate(self, now: datetime) -> list[dict]:
        d = now.date()
        try:
            sb = self.market.bars("SPY", now)
            sop = t20.opening_bars(sb, d)
            sc = self.market.daily_closes("SPY", now, sessions=30)
            spy = {"prev_close": float(sc.iloc[-1]), "prev_sma20": float(sc.iloc[-20:].mean()),
                   "px": float(sop["close"].iloc[-1]), "open": float(sop["open"].iloc[0])}
        except Exception as exc:  # noqa: BLE001
            self._error("top20: SPY data unavailable", exc)
            return []
        rows = []
        for t in t20.TICKERS:
            r = {"ticker": t}
            try:
                op = t20.opening_bars(self.market.bars(t, now), d)
                if len(op) < 6:
                    r["why"] = f"{len(op)} opening bars"
                    rows.append(r)
                    continue
                c = self.market.daily_closes(t, now, sessions=30)
                hi, lo = getattr(self.market, "premarket_range", lambda *_: (None, None))(t, d)
                lv = self._t20_levels(t, d)
                px = float(op["close"].iloc[-1])
                v = t20.votes(px, spy, float(c.iloc[-1]), float(c.iloc[-20:].mean()), hi, lo, lv["flip"], op)
                base = sum(v.values())
                r.update(px=px, pm_hi=hi, pm_lo=lo, or_hi=float(op["high"].max()), or_lo=float(op["low"].min()),
                         **lv, votes=v, base=base)
                r["trade_base"] = abs(base) >= 3
                r["news_pending"] = abs(base) >= 2              # the news vote can only matter from here
            except Exception as exc:  # noqa: BLE001 - one ticker must not stop the rest
                r["why"] = f"error: {exc}"[:200]
            rows.append(r)
        return rows

    def _t20_open(self, r: dict, bk: str, now: datetime) -> dict | None:
        d = now.date()
        score = r["base"] if bk == "base" else r["news"]
        try:
            plan = t20.pick(self.market.chain(r["ticker"], d, max_dte=10), r["px"], score, r.get("net_gex"), d)
        except Exception as exc:  # noqa: BLE001
            log.warning("top20 chain %s: %s", r["ticker"], exc)
            return None
        if plan is None:
            return None
        legs = []
        for sym, q, k in plan.legs:
            bid, ask = self._option_bid_ask(sym)
            if bid <= 0 or ask <= 0:
                return None
            legs.append({"symbol": sym, "q": q, "strike": k, "entry": t20.fill_in(q, bid, ask),
                         "bid_in": bid, "ask_in": ask})
        return {"id": f"{d.isoformat()}:{bk}:{r['ticker']}", "date": d.isoformat(), "book": bk, "ticker": r["ticker"],
                "side": "bull" if score > 0 else "bear", "score": score, "kind": plan.kind,
                "expiry": plan.expiry.isoformat(), "legs": legs, "px_in": r["px"], "or_hi": r["or_hi"],
                "or_lo": r["or_lo"], "votes": r["votes"], "news_llm": r.get("news_llm"), "net_gex": r.get("net_gex"),
                "opened": now.isoformat(timespec="seconds"),
                "net_in": round(-sum(x["q"] * x["entry"] for x in legs), 2)}

    def _t20_broker_open(self, r: dict, bk: str, now: datetime) -> str:
        """Top-20 trade on the Alpaca PAPER account: the long leg first, then the short leg sized to the longs
        actually held (unpaired longs are sold back), booked as one ledger row (notes top20|...). Own sleeve: max
        loss per trade top20_risk_pct of it, at most top20_max_open, one per ticker, reserve kept. Returns what
        happened ("opened ..." or why not)."""
        s, d = self.s, now.date()
        if not (s.auto_trade and self.broker is not None and self.broker.is_paper):
            return "skip: auto trade off or not the paper broker"
        mine = [t for t in self.ledger.open_trades() if sl.sleeve_of(t) == sl.TOP20]
        if len(mine) >= s.top20_max_open:
            return f"skip: {len(mine)} Top-20 trades open"
        if any(t["underlying"] == r["ticker"] for t in self.ledger.open_trades()):
            return f"skip: the bot already holds {r['ticker']}"
        if self.calendar.active_blackout(now):
            return "skip: event blackout"
        score = r["base"] if bk == "base" else r["news"]
        try:
            plan = t20.pick(self.market.chain(r["ticker"], d, max_dte=10), r["px"], score, r.get("net_gex"), d)
        except Exception as exc:  # noqa: BLE001
            return f"skip: chain ({exc})"[:120]
        if plan is None:
            return "skip: no legs"
        long_sym, _, long_k = next(x for x in plan.legs if x[1] > 0)
        short = next((x for x in plan.legs if x[1] < 0), None)
        lb, la = self._option_bid_ask(long_sym)
        sb, sa = self._option_bid_ask(short[0]) if short else (0.0, 0.0)
        if not (lb > 0 and la >= lb) or (short and not (sb > 0 and sa >= sb)):
            return "skip: no quotes"
        if plan.kind == "credit":
            width = abs(long_k - short[2])
            loss, margin = (width - (sb - la)) * 100, width * 100
        else:
            loss = (la - (sb if short else 0.0)) * 100
            margin = loss
        if loss <= 0:
            return "skip: quotes give no risk"
        sleeve = self._sleeve(sl.TOP20)
        n = sl.contracts(sleeve * s.top20_risk_pct, loss)
        if n < 1:
            return f"skip: max loss {loss:,.0f} > budget {sleeve * s.top20_risk_pct:,.0f}"
        try:
            room = reserve_room(s, self.broker.account().equity, self.broker.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("Top-20 reserve check failed", exc)
            return "skip: reserve check failed"
        if margin * n > room:
            return f"skip: reserve room {room:,.0f}"
        news = self._news_block()
        if news:
            return f"skip: news ({news})"[:120]
        lf = self.execution.buy_option(long_sym, n, lb, la, requote=self._option_bid_ask, max_chase_pct=0.10,
                                       chase_rounds=3)
        if not lf.filled:
            self._error(f"Top-20 long leg {long_sym} did not fill", RuntimeError("no fill"))
            return "skip: long leg did not fill"
        qty, sf = int(lf.qty), None
        if short:
            held = {x.symbol: x.qty for x in self.broker.positions()}.get(long_sym, 0)
            k = int(min(lf.qty, held))
            q2 = self._option_bid_ask(short[0])
            sf = self.execution.sell_option(short[0], k, q2[0], q2[1], urgent=False) if k > 0 else None
            sold = int(sf.qty) if sf else 0
            if sold < lf.qty:                                   # never leave a long leg without its short
                bq = self._option_bid_ask(long_sym)
                self.execution.sell_option(long_sym, lf.qty - sold, bq[0], bq[1], urgent=True)
                self._error(f"Top-20 short leg {short[0]}: {sold} of {lf.qty:g} sold",
                            RuntimeError("the unpaired long legs were sold back"))
            if sold <= 0:
                return "skip: short leg did not fill"
            qty = sold
        net = round(lf.avg_price - (sf.avg_price if sf else 0.0), 2)   # paid per spread; negative = credit
        self.ledger.open_trade(
            trade_date=d.isoformat(), broker=self.broker.name, underlying=r["ticker"], symbol=long_sym,
            asset_class="option", direction="bull" if score > 0 else "bear", qty=qty, entry_price=net,
            signal_score=score, entry_order_id=(sf or lf).order_ids[-1],
            notes=(f"{sl.TOP20_TAG}|book={bk}|kind={plan.kind}|short={short[0] if short else ''}"
                   f"|long_k={long_k:g}|short_k={short[2] if short else ''}|or_hi={r['or_hi']}|or_lo={r['or_lo']}"
                   f"|exp={plan.expiry.isoformat()}|long_px={lf.avg_price:g}|short_px={sf.avg_price if sf else ''}"),
        )
        what = {"long": "long option", "debit": "debit spread", "credit": "credit spread"}[plan.kind]
        legs = f"+{long_sym}" + (f" / -{short[0]}" if short else "")
        self.notifier.send(
            f"🚀 OPENED {r['ticker']} {what} x{qty} @ {abs(net):.2f} {'credit' if net < 0 else 'debit'} "
            f"(Top-20 {bk}, paper account)",
            table([{"Ticker": r["ticker"], "Side": "bull" if score > 0 else "bear", "Score": score, "Legs": legs,
                    "Qty": qty, "Net": net, "Max loss $": round(loss * qty), "Sleeve": round(sleeve),
                    "Broker": f"{self.broker.name} (paper)"}])
            + f"<p>Exits: a close back through the opening range ({r['or_lo']} - {r['or_hi']}) after 10:00, "
              f"else {t20.EXIT_AT:%H:%M}.</p>",
        )
        return f"opened {what} x{qty}"

    def _t20_broker_manage(self, t: dict, now: datetime, br, ex, force_reason: str | None) -> None:
        f = _note_fields(t.get("notes"))
        reason = force_reason
        if reason is None:
            if t["trade_date"] < now.date().isoformat() or now.astimezone(ET).time() >= t20.EXIT_AT:
                reason = "TIME_EXIT"
            else:
                try:
                    b = day_slice(self.market.bars(t["underlying"], now), now.date())
                except Exception:  # noqa: BLE001 - try next cycle
                    return
                after = b[b.index >= datetime.combine(now.date(), dtime(10, 0), ET)]
                if len(after) and t20.stop_hit(t["direction"] == "bull", float(after["close"].iloc[-1]),
                                               float(f["or_hi"]), float(f["or_lo"])):
                    reason = "STOP_LOSS"
        if reason is None:
            return
        q, short = float(t["qty"]), f.get("short") or None
        bf = None
        if short:                                               # buy back the short leg first: it must complete
            sb, sa = self._option_bid_ask(short)
            bf = ex.buy_to_close(short, q, sb, sa, requote=self._option_bid_ask)
            if bf.qty < q:
                self._error(f"Top-20 buy-back {short}: {bf.qty:g} of {q:g}", RuntimeError("will retry next cycle"))
                return
        lb, la = self._option_bid_ask(t["symbol"])
        held = {x.symbol: x.qty for x in br.positions()}.get(t["symbol"], 0)
        lf = ex.sell_option(t["symbol"], min(q, held), lb, la, urgent=reason == "STOP_LOSS") if held > 0 else None
        if not short and (lf is None or lf.qty < q):
            if lf is not None and lf.qty > 0:
                self.ledger.update_trade(t["id"], qty=q - lf.qty, realized_pnl=round(
                    float(t.get("realized_pnl") or 0) + (lf.avg_price - float(t["entry_price"])) * lf.qty * 100, 2))
            self._error(f"Top-20 exit {t['symbol']} ({reason}): {lf.qty if lf else 0:g} of {q:g} sold",
                        RuntimeError("will retry next cycle"))
            return
        value = round(((lf.avg_price * lf.qty / q) if lf and lf.qty else 0.0) - (bf.avg_price if bf else 0.0), 2)
        pnl = self.ledger.close_trade(t["id"], value, reason, 100.0)
        self.ledger.update_trade(t["id"], exit_order_ids=(bf.order_ids if bf else []) + (lf.order_ids if lf else []))
        self._trade_closed_email(t, value, reason, pnl)

    def _t20_reconcile(self, t: dict, broker, positions: dict) -> None:
        """Long leg held: fine (alert if a spread's short leg is gone). Long leg gone: alert if the short is still
        there (naked), else book the outside closing fills."""
        f = _note_fields(t.get("notes"))
        short = f.get("short") or None
        if t["symbol"] in positions:
            if short and short not in positions:
                self._error(f"Top-20 {t['underlying']}: short leg {short} is gone but the long leg is held",
                            RuntimeError("check the paper account"))
            return
        if short and short in positions:
            self._error(f"Top-20 {t['underlying']}: long leg {t['symbol']} is gone - the short {short} is naked",
                        RuntimeError("check the paper account now"))
            return
        opened = datetime.fromisoformat(t["opened_at"])
        try:
            lf = broker.closing_fill(t["symbol"], "sell", opened)
            bf = broker.closing_fill(short, "buy", opened) if short else None
        except Exception:  # noqa: BLE001
            lf = bf = None
        if lf is None or not lf.filled_avg_price:
            self._error(f"Top-20 {t['symbol']} is gone at the broker with no closing fill found",
                        RuntimeError("left open - check the paper account"))
            return
        value = round(lf.filled_avg_price - (bf.filled_avg_price if bf and bf.filled_avg_price else 0.0), 2)
        pnl = self.ledger.close_trade(t["id"], value, "CLOSED_AT_BROKER (outside order)", 100.0)
        self._trade_closed_email(t, value, "CLOSED_AT_BROKER (outside order)", pnl)

    def _t20_manage(self, rec: dict, now: datetime) -> bool:
        """True when the trade closed this cycle (stop on the opening range, else 15:45; a day-old trade closes now)."""
        d = now.date()
        reason = None
        if rec["date"] != d.isoformat() or now.astimezone(ET).time() >= t20.EXIT_AT:
            reason = "TIME"
        else:
            try:
                b = day_slice(self.market.bars(rec["ticker"], now), d)
            except Exception:  # noqa: BLE001 - try next cycle
                return False
            after = b[b.index >= datetime.combine(d, dtime(10, 0), ET)]
            if len(after) and t20.stop_hit(rec["side"] == "bull", float(after["close"].iloc[-1]), rec["or_hi"],
                                           rec["or_lo"]):
                reason = "STOP"
        if reason is None:
            return False
        for x in rec["legs"]:
            bid, ask = self._option_bid_ask(x["symbol"])
            if bid <= 0 and ask <= 0:
                return False                                    # no quote: retry next cycle
            x["exit"] = t20.fill_out(x["q"], bid, ask)
        rec.update(exit_reason=reason, closed=now.isoformat(timespec="seconds"), pnl=t20.pnl(rec["legs"]))
        return True

    # ------------------------------------------------------------- GEX ideas (paper)
    def gex_ideas(self, now: datetime, scan: bool) -> None:
        """Paper-track the GEX tab's ACTIVE ideas: entry at the ask, out at the bid when the underlying hits the
        stop or target, or at the flatten time. Open ideas every cycle; new ones on each 5-min scan. Never orders.
        Sized to risk settings.gex_risk_per_idea; each record keeps the entry snapshot, R, the best / worst bid while
        open and the learned gate's verdict (src/strategy/gex_learn.py).
        settings.gex_flip_rules: classic (flip setups as before) | shadow (classic trades; the strict flip rules,
        gex_plan.strict_idea, are tracked in their own book gex_strict_open / gex_strict_log) | strict (the classic
        flip setups are dropped and the strict ones trade in the main book).
        settings.gex_confirm_rules: off | shadow (flip / momentum ideas that pass gex_plan.confirm are tracked in
        gex_confirm_open / gex_confirm_log; every main-book record carries its verdict in "confirm") | enforce (those
        setups enter the main book only once confirmed). Confirmation needs SPY/QQQ/SPX in this scan, so all tickers
        are analysed before any idea opens."""
        if not self.s.gex_ideas or not is_trading_day(now.date()):
            return
        from ..strategy import gex_plan as gp

        today = now.date().isoformat()
        mode = self.s.gex_flip_rules
        keep, closed = self._gex_manage(self.ledger.get_kv("gex_ideas_open") or [], now)
        s_keep, s_closed = self._gex_manage(self.ledger.get_kv("gex_strict_open") or [], now)
        c_mode = self.s.gex_confirm_rules
        c_keep, c_closed = self._gex_manage(self.ledger.get_kv("gex_confirm_open") or [], now)
        d_keep, d_closed = self._gex_manage(self.ledger.get_kv("debate_open") or [], now)
        if scan and gp.FIRST_IDEA <= now.astimezone(ET).time() <= gp.LAST_IDEA and now < flatten_time(now, self.s):
            names, _ = gp.universe(self.market.schwab) if self.market.schwab else (gp.FIXED_TICKERS, "")
            levels, gates = [], self.ledger.get_kv("gex_gate") or {}
            # no news here: the Tavily search per ticker per run was ~80% of the Tavily bill and the llm_news vote
            # was 0 on all 123 paper ideas (Oct 19 - Nov 3 2026). The dashboard GEX tab still checks news.
            results = [(t, r) for t, r in ((t, gp.analyse(self.market, None, t, now)) for t in names)
                       if r.get("idea")]
            regimes = {t: gp.regime(r["profile"]) for t, r in results}
            if self.s.cs_broker:
                try:
                    self._cs_enter(results, now)
                except Exception as exc:  # noqa: BLE001 - the spread must never stop the GEX book
                    self._error("credit spread entry", exc)
            extra = self._vix_tags()
            for ticker, r in results:
                idea, strict, p = r["idea"], r.get("strict"), r["profile"]
                tags = {**extra, "data_src": getattr(r.get("chain"), "source", "schwab")}
                today_bars = (r.get("mtf") or {}).get("today")
                levels.append({"trade_date": today, "ticker": ticker, "ts": now.isoformat(timespec="seconds"),
                               "expiry": p.expiry.isoformat(), "weight": p.weight, "spot": p.spot,
                               "gamma_flip": p.gex.gamma_flip, "put_wall": p.gex.put_wall, "call_wall": p.gex.call_wall,
                               "net_gex": p.gex.net_gex, "expected_move": p.expected_move, "pc_volume": p.pc_volume,
                               "idea": f"{idea.status} {idea.side or ''} {idea.grade}".strip()})
                main = [idea] if mode != "strict" or idea.setup not in gp.CLASSIC_FLIP else []
                if strict is not None and mode == "strict":
                    main.append(strict)
                for x in main:
                    why = gp.confirm(x, p, today_bars, now, regimes) if c_mode != "off" and x.status == "ACTIVE" else ""
                    if why and c_mode == "enforce":
                        continue
                    self._gex_open(x, p, now, keep, gates, "gex_idea", {**tags, "confirm": why})
                    if c_mode == "shadow" and not why and x.setup in gp.CONFIRM_SETUPS:
                        self._gex_open(x, p, now, c_keep, gates, "gex_confirm", tags)
                if strict is not None and mode == "shadow":
                    self._gex_open(strict, p, now, s_keep, gates, "gex_strict", tags)
                if self.s.gex_broker:
                    for x in main + ([strict] if strict is not None and mode == "shadow" else []):
                        if not gp.broker_filter(x, p, now, gp.confirm(x, p, today_bars, now, regimes)):
                            self._gex_broker_enter(x, now)
                            break
                if self.s.gex_broker_stocks:
                    for x in main:
                        if not gp.stock_broker_filter(x, now):
                            self._gex_broker_enter(x, now, stock=True)
                            break
            self.ledger.record_gex_levels(levels)
            if self.s.debate_mode in ("paper", "broker"):
                try:
                    self._debate(results, now, d_keep, gates, extra)
                except Exception as exc:  # noqa: BLE001 - the debate must never stop the GEX book
                    self._error("trade debate", exc)
        self.ledger.set_kv("debate_open", d_keep)
        if d_closed:
            self.ledger.set_kv("debate_log", (self.ledger.get_kv("debate_log") or []) + d_closed)
        self.ledger.set_kv("gex_ideas_open", keep)
        if closed:
            self.ledger.set_kv("gex_ideas_log", (self.ledger.get_kv("gex_ideas_log") or []) + closed)
        self.ledger.set_kv("gex_strict_open", s_keep)
        if s_closed:
            self.ledger.set_kv("gex_strict_log", (self.ledger.get_kv("gex_strict_log") or []) + s_closed)
        self.ledger.set_kv("gex_confirm_open", c_keep)
        if c_closed:
            self.ledger.set_kv("gex_confirm_log", (self.ledger.get_kv("gex_confirm_log") or []) + c_closed)
        self.status["gex_ideas_open"] = len(keep)

    def _gex_manage(self, book: list[dict], now: datetime) -> tuple[list[dict], list[dict]]:
        """(still open, closed) for one book of GEX paper ideas."""
        from ..strategy import gex_plan as gp

        today = now.date().isoformat()
        keep, closed = [], []
        for rec in book:
            try:
                chain = self.market.chain(rec["ticker"], now.date(), max_dte=gp.CHAIN_DAYS)
            except MarketDataUnavailable:
                keep.append(rec)
                continue
            spot = chain.spot
            o = next((x for x in chain.options if x.symbol == rec["contract"]), None)
            call = rec["side"] == "CALL"
            hit_stop = spot <= rec["stop"] if call else spot >= rec["stop"]
            hit_target = spot >= rec["target"] if call else spot <= rec["target"]
            exit_by = datetime.fromisoformat(rec["exit_by"]) if rec.get("exit_by") else None   # debate book
            late = now >= flatten_time(now, self.s) or (exit_by is not None and now >= exit_by)
            reason = "STOP" if hit_stop else "TARGET" if hit_target else "TIME" if late else ""
            if o is None and (reason == "TIME" or rec["date"] != today):
                # contract no longer quoted (expired 0DTE, chain window moved): close without a price
                closed.append({**rec, "closed": now.isoformat(timespec="seconds"), "exit": None, "exit_spot": spot,
                               "reason": "UNQUOTED", "pnl": None})
                continue
            if o is not None:
                rec = {**rec, "hi": max(rec.get("hi", o.bid), o.bid), "lo": min(rec.get("lo", o.bid), o.bid)}
            if not reason or o is None:
                keep.append(rec)
                continue
            closed.append(_close_gex(rec, now, o.bid, spot, reason))
        return keep, closed

    def _debate(self, results: list, now: datetime, book: list[dict], gates: dict, extra: dict) -> None:
        """Trade debate (src/agents/debate.py) on this scan's ACTIVE GEX ideas: bull and bear agents argue, the judge
        decides TRADE / SKIP and sets stop, target and time exit. TRADEs open in the paper book `book` (kv debate_open,
        risk-sized like the GEX ideas); every debate is kept in kv debate_decisions. Never orders."""
        from ..strategy import gex_learn as gl
        from . import debate as db

        llm = getattr(self.news, "llm", None)
        if llm is None or not getattr(llm, "enabled", False) or self.s.debate_max_per_scan <= 0:
            return
        today = now.date().isoformat()
        cands = sorted(((t, r["idea"], r["profile"]) for t, r in results
                        if r["idea"].status == "ACTIVE" and r["idea"].side and r["idea"].ask
                        and r["idea"].stop is not None and r["idea"].target is not None
                        and not any(b["ticker"] == t for b in book)),
                       key=lambda x: -x[1].rate)
        log = self.ledger.get_kv("gex_ideas_log") or []
        decisions = self.ledger.get_kv("debate_decisions") or []
        flat, jobs = flatten_time(now, self.s), []
        for ticker, idea, p in cands:
            if len(jobs) >= self.s.debate_max_per_scan:
                break
            key = f"debate:{today}:{ticker}:{idea.setup}"
            if not self.ledger.alert_once(key):
                continue
            snap = gl.snapshot(idea, p, now.astimezone(ET))
            learn = db.learned(idea.setup, idea.grade, snap["tod"], snap["regime"], log, gates)
            jobs.append((key, ticker, idea, p, snap, db.facts(idea, snap, p.spot, now, learn, extra)))
        # LLM calls only in the threads (the ledger stays on this thread): a scan waits for one debate, not the sum
        recs = _run_parallel([lambda f=f: db.debate(llm, f, now, flat) for *_, f in jobs])
        for (key, ticker, idea, p, snap, _), rec in zip(jobs, recs):
            if rec.get("why", "").startswith(db.UNAVAILABLE):
                self.ledger.clear_alert(key)                          # retry on the next scan while still ACTIVE
            rid = f"{today}:{ticker}:{idea.setup}"
            decisions.append({"id": rid, "date": today, "at": now.isoformat(timespec="seconds"), "ticker": ticker,
                              "side": idea.side, "setup": idea.setup, "grade": idea.grade, "spot": p.spot,
                              "scanner_stop": idea.stop, "scanner_target": idea.target, **rec})
            if rec["decision"] != "TRADE":
                continue
            risk_1c = gl.risk_per_contract(p.spot, rec["stop"], idea.delta, snap["bid"], idea.ask)
            book.append({"id": rid, "date": today, "ticker": ticker, "opened": now.isoformat(timespec="seconds"),
                         "side": idea.side, "setup": idea.setup, "grade": idea.grade, "contract": idea.contract,
                         "dte": idea.dte, "entry": idea.ask, "spot": p.spot, **snap,
                         "stop": rec["stop"], "target": rec["target"], "exit_by": rec["exit_by"],
                         "scanner_stop": idea.stop, "scanner_target": idea.target, "risk_1c": risk_1c,
                         "qty": gl.contracts(self.s.gex_risk_per_idea, risk_1c),
                         "confidence": rec["judge"]["confidence"], "why": rec["why"],
                         "bull": rec["bull"]["conviction"], "bear": rec["bear"]["conviction"]})
            if self.s.debate_mode == "broker":
                try:
                    decisions[-1]["order"] = self._debate_broker_enter(rid, idea, rec, now, risk_1c)
                except Exception as exc:  # noqa: BLE001 - keep the paper book and the other debates going
                    self._error(f"debate broker entry {idea.contract}", exc)
                    decisions[-1]["order"] = f"error: {exc}"[:200]
        self.ledger.set_kv("debate_decisions", decisions[-500:])
        self.status["debate_open"] = len(book)

    # ------------------------------------------------ stock debate slice (volume scan -> bull / bear -> judge)
    def vol_debate_trade(self, now: datetime, scan: bool) -> None:
        """Every 15 min (VOL_FIRST-VOL_LAST ET): scan today's most traded names for unusual volume, debate the best
        settings.vol_per_scan (src/agents/vol_debate.py), and send the judge's BUY / SELL as a bracket order on the
        paper broker, booked in the ledger (notes vol_debate|...). Own sleeve: vol_capital + its realized P&L."""
        from ..strategy import vol_scan as vs
        from ..strategy.gex_plan import top_traded
        from . import vol_debate as vd

        s, d = self.s, now.date()
        if s.vol_debate_mode != "broker" or not scan or not is_trading_day(d):
            return
        t_et = now.astimezone(ET)
        if not VOL_FIRST <= t_et.time() <= VOL_LAST or now >= flatten_time(now, s):
            return
        if not self.ledger.alert_once(f"vol_scan:{d.isoformat()}:{t_et.hour}:{t_et.minute // 15}"):
            return                                                   # one scan per 15-min slot
        llm = getattr(self.news, "llm", None)
        if not s.auto_trade or not self.broker.is_paper or llm is None or not getattr(llm, "enabled", False):
            return
        open_vol = [t for t in self.ledger.open_trades() if _is_vol(t)]
        if len(open_vol) >= s.vol_max_open or \
                sum(1 for t in self.ledger.trades_on(d) if _is_vol(t)) >= s.vol_max_per_day:
            return
        if self.calendar.active_blackout(now) or self.market.schwab is None:
            return
        movers = self.market.schwab.movers("$SPX", "VOLUME") + self.market.schwab.movers("$COMPX", "VOLUME")
        held = {t["underlying"] for t in self.ledger.open_trades()} | {p.symbol for p in self.broker.positions()}
        names = [n for n in top_traded(movers, s.vol_universe, exclude={"SPY", "QQQ", "SPX"} | set(OPTIONS_ONLY))
                 if n not in held]
        cands = vs.scan(self.market, names, now, s.vol_min_rvol)
        if not cands:
            return
        spy = vs.features("SPY", self.market.bars("SPY", now), now) or {}
        closed = self._vol_closed()
        decisions = self.ledger.get_kv("vol_debate_decisions") or []
        flat, opened, jobs = flatten_time(now, s), 0, []
        for f in cands[:min(s.vol_per_scan, s.vol_max_open - len(open_vol))]:
            key = f"vol_debate:{d.isoformat()}:{f['ticker']}"
            if self.ledger.alert_once(key):
                jobs.append((key, f, {**f, "spy_change_pct": spy.get("change_pct"), "learned": vd.learned(closed)}))
        recs = _run_parallel([lambda x=x: vd.debate(llm, x, now, flat, s.vol_allow_short) for *_, x in jobs])
        for (key, f, _), rec in zip(jobs, recs):
            if rec.get("why", "").startswith(vd.UNAVAILABLE):
                self.ledger.clear_alert(key)                          # the next 15-min scan may debate it again
            row = {"id": f"{d.isoformat()}:{f['ticker']}", "date": d.isoformat(), "at": now.isoformat(timespec="seconds"),
                   **{k: f[k] for k in ("ticker", "price", "rvol", "change_pct", "pct_from_vwap")}, **rec}
            if rec["decision"] in ("BUY", "SELL") and len(open_vol) + opened >= s.vol_max_open:
                row["order"] = "SKIPPED: max open positions"
                decisions.append(row)
                continue
            if rec["decision"] in ("BUY", "SELL"):
                row["order"] = self._vol_enter(f, rec, now)
                opened += row["order"] == "FILLED"
            decisions.append(row)
        self.ledger.set_kv("vol_debate_decisions", decisions[-500:])

    def _vol_closed(self) -> list[dict]:
        """Closed slice trades with R = realized P&L / the risk at the stop."""
        out = []
        for t in self.ledger.trades(limit=5000):
            if not _is_vol(t) or t["status"] != "CLOSED":
                continue
            risk = abs(float(t["entry_price"]) - float(t.get("stop_price") or t["entry_price"])) * float(t["qty"] or 0)
            out.append({**t, "R": round(float(t["realized_pnl"] or 0) / risk, 2) if risk > 0 else None})
        return out

    def _vol_enter(self, f: dict, rec: dict, now: datetime) -> str:
        """Bracket order for the judge's decision; returns FILLED or why it was not sent."""
        from . import vol_debate as vd

        s, ticker, buy = self.s, f["ticker"], rec["decision"] == "BUY"
        stop, target = rec["stop"], rec["target"]
        news_block = self._news_block()
        if news_block:
            return f"skip: {news_block}"
        try:
            bid, ask = self.broker.quote(ticker)
        except Exception:  # noqa: BLE001
            bid = ask = 0.0
        live = ask if buy else bid
        if live <= 0 or abs(live - f["price"]) > 0.5 * f["risk_unit"]:
            return f"skip: live price {live:.2f} moved from {f['price']:.2f} during the debate"
        if not (stop < live < target if buy else target < live < stop):
            return f"skip: live {live:.2f} outside stop {stop} / target {target}"
        try:
            acct, positions = self.broker.account(), self.broker.positions()
            room = reserve_room(s, acct.equity, positions)
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("vol debate reserve check failed", exc)
            return "skip: reserve check failed"
        sleeve = s.vol_capital + sum(float(t["realized_pnl"] or 0) for t in self._vol_closed())
        in_use = sum(float(t["entry_price"]) * float(t["qty"]) for t in self.ledger.open_trades() if _is_vol(t))
        qty = vd.shares(sleeve, s.vol_risk_pct, s.vol_max_open, live, stop, min(room, sleeve - in_use))
        if qty < 1:
            return f"skip: size < 1 share (sleeve {sleeve:,.0f}, in use {in_use:,.0f}, reserve room {room:,.0f})"
        direction = "bull" if buy else "bear"
        try:
            fill, legs = self.execution.open_stock(ticker, qty, direction, stop, target)
        except Exception as exc:  # noqa: BLE001 - e.g. not shortable
            self._error(f"vol debate order {ticker}", exc)
            return f"skip: order rejected ({str(exc)[:120]})"
        if not fill.filled:
            self._error(f"vol debate entry {ticker} did not fill", RuntimeError("bracket order not filled"))
            return "not filled"
        conf = rec["judge"]["confidence"]
        self.ledger.open_trade(
            trade_date=now.date().isoformat(), broker=self.broker.name, underlying=ticker, symbol=ticker,
            asset_class="stock", direction=direction, qty=fill.qty, entry_price=fill.avg_price,
            stop_price=stop, target_price=target, underlying_stop=stop, underlying_target=target,
            signal_score=conf * 10, entry_order_id=fill.order_ids[0], exit_order_ids=legs,
            notes=f"{VOL_TAG}|exit_by {rec['exit_by']}|conf {conf}|rvol {f['rvol']}|{rec['why'][:160]}",
        )
        self.notifier.send(
            f"🚀 {'BOUGHT' if buy else 'SHORTED'} {ticker} x{fill.qty:g} @ {fill.avg_price:.2f} (stock debate)",
            table([{"Ticker": ticker, "Side": rec["decision"], "Qty": fill.qty, "Fill": fill.avg_price, "Stop": stop,
                    "Target": target, "Exit by": rec["exit_by"][11:16], "RVOL": f["rvol"], "Judge": f"{conf}/10",
                    "Broker": f"{self.broker.name} (paper)"}])
            + f"<p><b>Judge:</b> {html.escape(rec['why'])}</p>"
            + f"<p><b>Bull {rec['bull']['conviction']}/10:</b> {html.escape(' · '.join(rec['bull']['case']))}</p>"
            + f"<p><b>Bear {rec['bear']['conviction']}/10:</b> {html.escape(' · '.join(rec['bear']['case']))}</p>"
            + ("<p>Bracket at the broker (stop + take-profit).</p>" if legs
               else "<p>⚠️ Bracket legs not confirmed - check the broker.</p>"),
        )
        return "FILLED"

    def _gex_broker_enter(self, idea, now: datetime, stock: bool = False) -> bool:
        """Buy a broker_filter idea's contract (settings.gex_broker_qty) and book it in the ledger (notes gex_idea|...)
        so reconcile / manage_exits own it. Paper broker only, auto_trade on, one per ticker per day, reserve kept.
        stock: the single-stock slice (stock_broker_filter): 1 contract, premium <= gex_broker_stock_max_premium,
        at most gex_broker_stock_max_open open at once. With gex_stocks_live it goes to the LIVE account instead
        (self.live_broker, reserve gex_live_reserve), never silently to paper."""
        s, d = self.s, now.date()
        live = stock and s.gex_stocks_live
        if live:
            br = self.live_broker
            if br is None or br.is_paper or not live_trading_allowed():
                self._error("GEX live slice is on but the live account is not connected",
                            RuntimeError("set ALLOW_LIVE_TRADING=true and the alpaca_live keys; no order sent"))
                return False
            if not s.auto_trade:
                return False
        else:
            br = self.broker
            if not s.auto_trade or br is None or not br.is_paper:
                return False
        gex_open = [t for t in self.ledger.open_trades() if (t.get("notes") or "").startswith(GEX_TAG)]
        if any(t["underlying"] == idea.ticker for t in gex_open):
            return False
        if stock and (sum(map(_is_gex_stock, gex_open)) >= s.gex_broker_stock_max_open
                      or sum(map(_is_gex_stock, self.ledger.trades_on(d))) >= s.gex_broker_stock_max_per_day):
            return False
        if self.calendar.active_blackout(now):
            return False
        bid, ask = self._option_bid_ask(idea.contract)
        # own sleeve: premium (= max loss) per trade gex_broker_risk_pct of it; stocks also <= the premium cap
        sleeve = self._sleeve(sl.GEX_STOCK if stock else sl.GEX_INDEX)
        budget = sleeve * s.gex_broker_risk_pct
        if stock:
            budget = min(budget, s.gex_broker_stock_max_premium)
        qty = sl.contracts(budget, ask * 100)
        if qty < 1:
            self.ledger.log("INFO", f"GEX {'stock ' if stock else ''}broker skip {idea.contract}: 1 contract "
                                    f"{ask * 100:,.0f} > budget {budget:,.0f} ({s.gex_broker_risk_pct:.0%} of the "
                                    f"{sleeve:,.0f} sleeve)")
            return False
        try:
            if live:
                room = max(0.0, br.account().equity - s.gex_live_reserve - sum(
                    abs(p.qty) * p.current_price * (100.0 if p.asset_class == "option" else 1.0)
                    for p in br.positions() if p.asset_class == "option"))
                room = min(room, br.account().buying_power)
            else:
                room = reserve_room(s, br.account().equity, br.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("GEX broker reserve check failed", exc)
            return False
        if not (bid > 0 and ask >= bid) or ask * 100 * qty > room:
            self.ledger.log("INFO", f"GEX broker skip {idea.contract}: bid/ask {bid}/{ask}, reserve room {room:,.0f}")
            return False
        news_block = self._news_block()
        if news_block:
            self.ledger.log("INFO", f"GEX broker skip {idea.contract}: {news_block}")
            return False
        if not self.ledger.alert_once(f"gex_broker:{d.isoformat()}:{idea.ticker}"):
            return False
        # Chase a market that runs away, but never past the premium cap or the reserve room.
        chase = max(0.0, min(s.gex_broker_chase_pct, min(room, budget) / (ask * 100 * qty) - 1))
        fill = self._exec_for(br).buy_option(idea.contract, qty, bid, ask, requote=self._option_bid_ask,
                                             max_chase_pct=chase, chase_rounds=s.gex_broker_chase_rounds)
        if not fill.filled:
            self._error(f"GEX entry {idea.contract} did not fill", RuntimeError("no fill"))
            return False
        direction = "bear" if idea.side == "PUT" else "bull"
        self.ledger.open_trade(
            trade_date=d.isoformat(), broker=br.name, underlying=idea.ticker, symbol=idea.contract,
            asset_class="option", direction=direction, qty=fill.qty, entry_price=fill.avg_price,
            underlying_stop=idea.stop, underlying_target=idea.target, signal_score=idea.rate,
            entry_order_id=fill.order_ids[-1],
            notes=f"{GEX_TAG}|{idea.setup}|grade {idea.grade}|level {idea.level}|exp {idea.expiry}",
        )
        self.notifier.send(
            f"🚀 {'LIVE ' if live else ''}OPENED {idea.contract} x{fill.qty:g} @ {fill.avg_price:.2f} (GEX {idea.side})",
            table([{"Underlying": idea.ticker, "Setup": idea.setup, "Grade": idea.grade, "Convergence": idea.rate,
                    "Contract": idea.contract, "Qty": fill.qty, "Fill": fill.avg_price,
                    "Underlying stop": idea.stop, "Underlying target": idea.target,
                    "Broker": f"{br.name}{' (paper)' if br.is_paper else ' (LIVE)'}"}])
            + f"<p>Exits: underlying at the stop or target, else {s.flatten_minutes_before_close} min before the "
              f"close. No premium stop (1 contract, premium is the risk).</p>",
        )
        return True

    def _debate_broker_enter(self, rid: str, idea, rec: dict, now: datetime, risk_1c: float) -> str:
        """Buy the contract of a debate TRADE on the paper broker and book it (notes debate|...). Own sleeve:
        settings.debate_capital + its realized P&L, debate_risk_per_trade at the judge's underlying stop, at most
        debate_max_contracts / debate_max_open / debate_max_per_day; the reserve is kept. Returns FILLED or why not."""
        from ..strategy import gex_learn as gl

        s, d = self.s, now.date()
        if not s.auto_trade or not self.broker.is_paper:
            return "skip: auto trade off or not the paper broker"
        mine = [t for t in self.ledger.trades(limit=5000) if (t.get("notes") or "").startswith(DEBATE_TAG + "|")]
        if sum(t["status"] == "OPEN" for t in mine) >= s.debate_max_open:
            return f"skip: {s.debate_max_open} debate trades already open"
        if sum(t["trade_date"] == d.isoformat() for t in mine) >= s.debate_max_per_day:
            return f"skip: {s.debate_max_per_day} debate trades today"
        if any(t["underlying"] == idea.ticker for t in self.ledger.open_trades()):
            return f"skip: the bot already holds {idea.ticker}"
        if self.calendar.active_blackout(now):
            return "skip: event blackout"
        qty = min(int(s.debate_max_contracts), gl.contracts(s.debate_risk_per_trade, risk_1c))
        if qty < 1:
            return f"skip: one contract risks {risk_1c:.0f} > {s.debate_risk_per_trade:.0f}"
        bid, ask = self._option_bid_ask(idea.contract)
        sleeve = s.debate_capital + sum(float(t["realized_pnl"] or 0) for t in mine if t["status"] == "CLOSED")
        try:
            room = reserve_room(s, self.broker.account().equity, self.broker.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            return f"skip: reserve check failed ({exc})"[:200]
        cap = min(room, sleeve / max(1, s.debate_max_open))
        if not (bid > 0 and ask >= bid):
            return f"skip: no quote ({bid}/{ask})"
        qty = min(qty, int(cap // (ask * 100)))
        if qty < 1:
            return f"skip: one contract ({ask * 100:,.0f}) over the cap {cap:,.0f}"
        news_block = self._news_block()
        if news_block:
            return f"skip: {news_block}"
        if not self.ledger.alert_once(f"debate_broker:{rid}"):
            return "skip: already sent"
        fill = self.execution.buy_option(idea.contract, qty, bid, ask)
        if not fill.filled:
            return "no fill"
        conf = rec["judge"]["confidence"]
        self.ledger.open_trade(
            trade_date=d.isoformat(), broker=self.broker.name, underlying=idea.ticker, symbol=idea.contract,
            asset_class="option", direction="bear" if idea.side == "PUT" else "bull", qty=fill.qty,
            entry_price=fill.avg_price, underlying_stop=rec["stop"], underlying_target=rec["target"],
            signal_score=idea.rate, entry_order_id=fill.order_ids[-1],
            notes=f"{DEBATE_TAG}|exit_by {rec['exit_by']}|conf {conf}|{idea.setup}|grade {idea.grade}|{rec['why'][:140]}",
        )
        self.notifier.send(
            f"🚀 OPENED {idea.contract} x{fill.qty:g} @ {fill.avg_price:.2f} (debate {idea.side}, judge {conf}/10)",
            table([{"Underlying": idea.ticker, "Setup": idea.setup, "Judge": f"{conf}/10", "Contract": idea.contract,
                    "Qty": fill.qty, "Fill": fill.avg_price, "Underlying stop": rec["stop"],
                    "Underlying target": rec["target"], "Exit by": rec["exit_by"][11:16],
                    "Broker": f"{self.broker.name}{' (paper)' if self.broker.is_paper else ' (LIVE)'}"}])
            + f"<p>{html.escape(rec['why'])}</p>",
        )
        return "FILLED"

    # ------------------------------------------------------- SPY 0DTE call credit spread (paper)
    def _cs_log(self, entry: dict, keep: int = 2000) -> None:
        log_ = (self.ledger.get_kv("cs_log") or [])[-(keep - 1):]
        self.ledger.set_kv("cs_log", log_ + [entry])

    def _cs_enter(self, results: list, now: datetime) -> bool:
        """The hourly check of the credit-spread rule (strategy/credit_spread.py) and, on a signal, the legged entry on
        the paper account: buy the long call, then sell the short call sized to what is held. Booked as one ledger
        row (notes cspread|...)."""
        s, d = self.s, now.date()
        h = cs.slot(now)
        if h is None or not s.auto_trade or self.broker is None or not self.broker.is_paper:
            return False
        if not self.ledger.alert_once(f"cs_slot:{d.isoformat()}:{h}"):
            return False                                        # this hour is already checked
        if any(cs.is_cs(t) for t in self.ledger.trades_on(d)):
            return False                                        # one spread a day
        r = dict(results).get("SPY")
        entry = {"date": d.isoformat(), "slot": h, "ts": now.isoformat(timespec="seconds")}
        if not r:
            self._cs_log({**entry, "why": "no SPY GEX profile"})
            return False
        p = r["profile"]
        bars = (r.get("mtf") or {}).get("today")
        today_open = float(bars["open"].iloc[0]) if bars is not None and len(bars) else None
        entry.update(spot=p.spot, open=today_open, net_gex=p.gex.net_gex, call_wall=p.gex.call_wall)
        why = cs.signal(p, today_open, now) or ("event blackout" if self.calendar.active_blackout(now) else "")
        sp = None
        if not why:
            sp = cs.pick(r.get("chain") or self.market.chain("SPY", d, max_dte=1), float(p.gex.call_wall), s.cs_width, d)
            why = "" if sp else f"no 0DTE calls at {p.gex.call_wall:g} / +{s.cs_width:g}"
        if why:
            self._cs_log({**entry, "why": why})
            return False
        sq, lq = self._option_bid_ask(sp.short), self._option_bid_ask(sp.long)
        credit = cs.est_credit(sq, lq)
        sleeve = self._sleeve(sl.CS)
        n = cs.qty(sleeve, s.cs_risk_pct, sp.width, credit, s.cs_max_qty)
        entry.update(short=sp.short, long=sp.long, est_credit=credit, qty=n)
        if credit < s.cs_min_credit or n < 1:
            self._cs_log({**entry, "why": f"credit {credit:.2f} / qty {n}"})
            return False
        try:
            room = reserve_room(s, self.broker.account().equity, self.broker.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("credit spread reserve check failed", exc)
            return False
        news_block = self._news_block()
        if sp.width * 100 * n > room or news_block:
            self._cs_log({**entry, "why": news_block or f"reserve room {room:,.0f}"})
            return False

        done = self._cs_execute(sp, n, lq, entry, d, f"|net_gex={p.gex.net_gex:.3g}")
        if done is None:
            return False
        sold, net = done
        risk = (sp.width - net) * 100 * sold
        self.notifier.send(
            f"🚀 OPENED SPY {sp.short_k:g}/{sp.long_k:g} call credit spread x{sold} @ {net:.2f} credit (paper)",
            table([{"Short call": sp.short, "Long call": sp.long, "Qty": sold, "Credit": net, "Max loss $": round(risk),
                    "SPY": p.spot, "Open": today_open, "Call wall": p.gex.call_wall, "Net GEX": f"{p.gex.net_gex:.3g}",
                    "Broker": f"{self.broker.name} (paper)"}])
            + f"<p>Rule: negative gamma + SPY below its open, short at the 0DTE call wall. Held to expiry; bought back "
              f"at the flatten time only if SPY is within ${s.cs_close_buffer:g} of {sp.short_k:g}.</p>",
        )
        return True

    def _cs_execute(self, sp, n: int, lq: tuple, entry: dict, d, extra_notes: str) -> tuple[int, float] | None:
        """Legged entry on the paper account: buy the long call, then sell the short call sized to the long calls
        actually held (unpaired longs are sold back). Books one ledger row; returns (spreads, net credit) or None."""
        lf = self.execution.buy_option(sp.long, n, lq[0], lq[1], requote=self._option_bid_ask, max_chase_pct=0.10,
                                       chase_rounds=3)
        if not lf.filled:
            self._cs_log({**entry, "why": "long leg did not fill"})
            self._error(f"credit spread long leg {sp.long} did not fill", RuntimeError("no fill"))
            return None
        held = {x.symbol: x.qty for x in self.broker.positions()}.get(sp.long, 0)
        k = int(min(lf.qty, held))                              # sell only against long calls actually held
        sq = self._option_bid_ask(sp.short)
        sf = self.execution.sell_option(sp.short, k, sq[0], sq[1], urgent=False) if k > 0 else None
        sold = int(sf.qty) if sf else 0
        if sold < lf.qty:                                       # never leave a long call without its short
            bq = self._option_bid_ask(sp.long)
            self.execution.sell_option(sp.long, lf.qty - sold, bq[0], bq[1], urgent=True)
            self._error(f"credit spread short leg {sp.short}: {sold} of {lf.qty:g} sold",
                        RuntimeError("the unpaired long calls were sold back"))
        if sold <= 0:
            self._cs_log({**entry, "why": "short leg did not fill"})
            return None
        net = round(sf.avg_price - lf.avg_price, 2)
        self.ledger.open_trade(
            trade_date=d.isoformat(), broker=self.broker.name, underlying="SPY", symbol=sp.short, asset_class="option",
            direction="bear", qty=sold, entry_price=net, underlying_stop=sp.short_k, signal_score=0,
            entry_order_id=sf.order_ids[-1], exit_order_ids=lf.order_ids,
            notes=cs.notes(sp, f"|long_px={lf.avg_price:g}|short_px={sf.avg_price:g}{extra_notes}"),
        )
        self._cs_log({**entry, "why": "", "filled": sold, "credit": net})
        return sold, net

    def cs_late(self, now: datetime) -> bool:
        """Late rule (strategy/credit_spread.py): 15:15-15:25 ET, sell the 0DTE SPY call nearest spot and buy the one
        cs_late_width higher, on the PAPER account only, once a day."""
        s, d = self.s, now.date()
        if not (s.cs_late and s.auto_trade and self.broker is not None and self.broker.is_paper
                and is_trading_day(d) and cs.late_slot(now)):
            return False
        if any(cs.is_late(t) for t in self.ledger.trades_on(d)):
            return False                                        # one a day
        if not self.ledger.alert_once(f"cs_late:{d.isoformat()}:{now.astimezone(ET):%H%M}"):
            return False                                        # one try per minute
        entry = {"date": d.isoformat(), "rule": "late", "ts": now.isoformat(timespec="seconds")}
        spot = self._spy_now(now, self.broker)
        if spot is None:
            self._cs_log({**entry, "why": "no SPY price"})
            return False
        sp = cs.pick_atm(self.market.chain("SPY", d, max_dte=1), spot, s.cs_late_width, d)
        entry.update(spot=spot)
        why = "" if sp else f"no 0DTE calls near {spot:.2f} / +{s.cs_late_width:g}"
        why = why or self._news_block() or ""
        if why:
            self._cs_log({**entry, "why": why})
            return False
        sq, lq = self._option_bid_ask(sp.short), self._option_bid_ask(sp.long)
        credit = cs.est_credit(sq, lq)
        sleeve = self._sleeve(sl.CS)
        n = cs.qty(sleeve, s.cs_risk_pct, sp.width, credit, s.cs_late_qty)
        entry.update(short=sp.short, long=sp.long, est_credit=credit, qty=n)
        if credit < s.cs_min_credit or n < 1:
            self._cs_log({**entry, "why": f"credit {credit:.2f} / qty {n}"})
            return False
        try:
            room = reserve_room(s, self.broker.account().equity, self.broker.positions())
        except Exception as exc:  # noqa: BLE001 - cannot verify the reserve: do not trade
            self._error("late credit spread reserve check failed", exc)
            return False
        if sp.width * 100 * n > room:
            self._cs_log({**entry, "why": f"reserve room {room:,.0f}"})
            return False
        done = self._cs_execute(sp, n, lq, entry, d, "|rule=late")
        if done is None:
            return False
        sold, net = done
        risk = (sp.width - net) * 100 * sold
        self.notifier.send(
            f"🚀 OPENED SPY {sp.short_k:g}/{sp.long_k:g} late call credit spread x{sold} @ {net:.2f} credit (paper)",
            table([{"Short call": sp.short, "Long call": sp.long, "Qty": sold, "Credit": net, "Max loss $": round(risk),
                    "SPY": round(spot, 2), "Broker": f"{self.broker.name} (paper)"}])
            + f"<p>Late rule: 15:15 ATM call spread. From the flatten time it is bought back only if SPY is at or above "
              f"{sp.short_k:g} (minus ${s.cs_late_close_buffer:g}); otherwise it expires. If SPY closes between "
              f"{sp.short_k:g} and {sp.long_k:g} the short call is assigned (short {100 * sold} SPY) and the engine "
              f"buys those shares back at the next open.</p>",
        )
        return True

    def _spy_now(self, now: datetime, broker) -> float | None:
        try:
            b = day_slice(self.market.bars("SPY", now), now.date())
            if len(b):
                return float(b["close"].iloc[-1])
        except Exception as exc:  # noqa: BLE001
            log.warning("No SPY bars for the credit spread: %s", exc)
        try:
            bid, ask = broker.quote("SPY")
            return (bid + ask) / 2 if bid > 0 and ask > 0 else None
        except Exception:  # noqa: BLE001
            return None

    def _cs_manage(self, t: dict, now: datetime, flatten_at: datetime, br, ex, force_reason: str | None) -> None:
        """Hold to expiry; at the flatten time buy it back only when SPY is near / above the short strike."""
        f = cs.parse(t["notes"])
        if force_reason is None:
            if now < flatten_at or f.get("exp", now.date()) > now.date():
                return
            spot = self._spy_now(now, br)
            buf = self.s.cs_late_close_buffer if f.get("rule") == "late" else self.s.cs_close_buffer
            if spot is not None and spot < f["short_k"] - buf:
                if self.ledger.alert_once(f"cs_hold:{t['id']}"):
                    self.ledger.log("INFO", f"Credit spread {t['symbol']}: SPY {spot:.2f} < {f['short_k']:g} - "
                                            f"{buf:g}, left to expire")
                return
        self._cs_close(t, f, force_reason or "NEAR_STRIKE_CLOSE", br, ex)

    def _cs_close(self, t: dict, f: dict, reason: str, br, ex) -> None:
        """Buy back the short call first (must complete), then sell the long call."""
        q = float(t["qty"])
        sb, sa = self._option_bid_ask(t["symbol"])
        bf = ex.buy_to_close(t["symbol"], q, sb, sa, requote=self._option_bid_ask)
        if bf.qty < q:
            self._error(f"credit spread buy-back {t['symbol']}: {bf.qty:g} of {q:g}",
                        RuntimeError("will retry next cycle"))
            return
        lb, la = self._option_bid_ask(f["long"])
        held = {x.symbol: x.qty for x in br.positions()}.get(f["long"], 0)
        lf = ex.sell_option(f["long"], min(q, held), lb, la, urgent=reason != "NEAR_STRIKE_CLOSE") if held > 0 else None
        debit = round(bf.avg_price - ((lf.avg_price * lf.qty / q) if lf and lf.qty else 0.0), 2)
        pnl = self.ledger.close_trade(t["id"], debit, reason, 100.0)
        self.ledger.update_trade(t["id"], exit_order_ids=bf.order_ids + (lf.order_ids if lf else []))
        self._trade_closed_email(t, debit, reason, pnl)

    def _cs_reconcile(self, t: dict, broker, positions: dict) -> None:
        """Short leg still held: fine (alert if its long leg is gone). Short leg gone: after expiry book the settlement
        value from SPY's close that day; before it, look for the outside closing fills."""
        f = cs.parse(t["notes"])
        today = self.clock.now().date()
        if t["symbol"] in positions:
            if f["exp"] < today and self.ledger.alert_once(f"cs_expired_listed:{t['id']}:{today.isoformat()}"):
                self._error(f"credit spread {t['symbol']} expired {f['exp']} but is still listed at the broker",
                            RuntimeError("expiry not processed yet - check the paper account"))
            if f.get("long") not in positions:
                self._error(f"credit spread {t['symbol']}: the long call {f.get('long')} is gone - the short is naked",
                            RuntimeError("check the paper account now"))
            return
        if f["exp"] < today:
            settle = None
            try:
                b = day_slice(self.market.bars("SPY", self.clock.now()), f["exp"])
                settle = float(b["close"].iloc[-1]) if len(b) else None
            except Exception as exc:  # noqa: BLE001
                log.warning("No SPY close for %s: %s", f["exp"], exc)
            if settle is None:
                self._error(f"credit spread {t['symbol']}: no SPY close for {f['exp']}", RuntimeError("left open"))
                return
            value = cs.settle_value(settle, f["short_k"], f["width"])
            reason = "EXPIRED" if value == 0 else f"EXPIRED_ITM (SPY {settle:.2f} - check for assignment)"
            pnl = self.ledger.close_trade(t["id"], value, reason, 100.0)
            self._trade_closed_email(t, value, reason, pnl)
            if 0 < value < f["width"] and self.s.cs_cover_assigned:
                # SPY closed between the strikes: the short call is assigned (short shares), the long expired
                pending = self.ledger.get_kv("cs_assign_pending") or []
                pending.append({"trade_id": t["id"], "qty": int(round(float(t["qty"]) * 100)), "settle": settle,
                                "exp": f["exp"].isoformat(), "since": today.isoformat()})
                self.ledger.set_kv("cs_assign_pending", pending)
            return
        opened = datetime.fromisoformat(t["opened_at"])
        try:
            bf = broker.closing_fill(t["symbol"], "buy", opened)
            lf = broker.closing_fill(f["long"], "sell", opened)
        except Exception:  # noqa: BLE001
            bf = lf = None
        if bf is None or not bf.filled_avg_price:
            self._error(f"credit spread {t['symbol']} is gone at the broker before expiry with no buy-back found",
                        RuntimeError("left open - check the paper account"))
            return
        debit = round(bf.filled_avg_price - (lf.filled_avg_price if lf and lf.filled_avg_price else 0.0), 2)
        pnl = self.ledger.close_trade(t["id"], debit, "CLOSED_AT_BROKER (outside order)", 100.0)
        self._trade_closed_email(t, debit, "CLOSED_AT_BROKER (outside order)", pnl)

    def _gex_broker_exit(self, t: dict, now: datetime, flatten_at: datetime, bar_px: float | None) -> str | None:
        """STOP_LOSS / TARGET when the underlying (live quote, else the last 5-min close) reaches the idea's levels."""
        if now >= flatten_at:
            return "EOD_FLATTEN"
        try:
            px = (self.market.live_prices([t["underlying"]]).get(t["underlying"]) or {}).get("price") or bar_px
        except Exception:  # noqa: BLE001
            px = bar_px
        stop, target = t.get("underlying_stop"), t.get("underlying_target")
        if not px or stop is None or target is None:
            return None
        bear = t["direction"] == "bear"
        if (px >= stop) if bear else (px <= stop):
            return "STOP_LOSS"
        if (px <= target) if bear else (px >= target):
            return "TARGET"
        return None

    def _news_block(self) -> str | None:
        """Block reason from the market-wide news check, or None. Called only right before an order is placed."""
        shock = self._market_shock()
        if shock.blocked:
            return shock.reason
        return llm_veto(shock.llm, None, self.s.news_llm_mode)

    def _market_shock(self):
        """news.market_shock(), shared across engine runs through ledger kv news_market_shock for SHOCK_TTL: each
        run is a fresh process, so the NewsAgent's in-memory cache never outlived it. Unknown results are not kept."""
        from .news_agent import NewsResult

        now = self.clock.now()
        hit = self.ledger.get_kv("news_market_shock") or {}
        try:
            fresh = now - datetime.fromisoformat(hit["at"]) < SHOCK_TTL
        except (KeyError, TypeError, ValueError):
            fresh = False
        if fresh:
            return NewsResult(**hit["result"])
        shock = self.news.market_shock()
        if shock.ok is not None:
            self.ledger.set_kv("news_market_shock", {"at": now.isoformat(timespec="seconds"), "result": asdict(shock)})
        return shock

    def _vix_tags(self) -> dict:
        """{vix, vix_vs_open, vix_chg} from one Schwab quote, {} when unavailable - recorded on GEX paper ideas."""
        try:
            q = self.market.schwab.quotes(["$VIX"]).get("$VIX") or {} if self.market.schwab else {}
        except Exception:  # noqa: BLE001 - a tag only
            return {}
        last, opn = float(q.get("lastPrice") or 0), float(q.get("openPrice") or 0)
        if last <= 0:
            return {}
        return {"vix": last, "vix_vs_open": round(last - opn, 2) if opn else None,
                "vix_chg": q.get("netChange")}

    def _gex_open(self, idea, p, now: datetime, book: list[dict], gates: dict, key: str,
                  extra: dict | None = None) -> None:
        """Append an ACTIVE idea to `book` (one open idea per ticker, first of each setup per day), risk-sized."""
        from ..strategy import gex_learn as gl

        today = now.date().isoformat()
        if idea.status != "ACTIVE" or idea.setup in self.s.gex_paper_off or any(r["ticker"] == idea.ticker for r in book):
            return
        if idea.ticker not in NOT_STOCKS and not any(idea.setup.startswith(x) for x in self.s.gex_stock_setups):
            return                                              # single stocks: only the setups that held up
        if not self.ledger.alert_once(f"{key}:{today}:{idea.ticker}:{idea.setup}"):
            return
        snap = gl.snapshot(idea, p, now.astimezone(ET))
        risk_1c = gl.risk_per_contract(p.spot, idea.stop, idea.delta, snap["bid"], idea.ask)
        qty = gl.contracts(self.s.gex_risk_per_idea, risk_1c)
        gate = gl.verdict(gates.get("gates"), idea.setup, idea.grade) if self.s.gex_gate_mode != "off" else ""
        if gate and self.s.gex_gate_mode == "enforce":
            qty = 0
        book.append({"id": f"{today}:{idea.ticker}:{idea.setup}", "date": today, "ticker": idea.ticker,
                     "opened": now.isoformat(timespec="seconds"), "side": idea.side, "setup": idea.setup,
                     "grade": idea.grade, "contract": idea.contract, "dte": idea.dte, "entry": idea.ask,
                     "spot": p.spot, "stop": idea.stop, "target": idea.target, **snap,
                     "risk_1c": risk_1c, "qty": qty, "gate": gate, "gate_mode": self.s.gex_gate_mode,
                     "votes": {k: v["score"] for k, v in idea.confluence.items()}, **(extra or {}),
                     **({"tm": self._time_machine(idea, p.spot, now)} if self.s.tm_mode == "shadow" else {})})

    def _time_machine(self, idea, spot: float, now: datetime) -> dict:
        """SHADOW: replay odds for this idea's underlying stop / target until the flatten time. Never gates or sizes;
        one replay per ticker + setup + bar, shared by the GEX books (ideas, strict, confirm)."""
        from ..strategy import timemachine as tm

        key = (idea.ticker, idea.setup, idea.stop, idea.target, int(now.timestamp() // 300))
        cache = self.__dict__.setdefault("_tm_cache", {})
        if key not in cache:
            try:
                cache[key] = tm.replay_plan(self.market.session_bars(idea.ticker, now), now,
                                            flatten_time(now, self.s), spot, idea.stop, idea.target)
            except Exception as exc:  # noqa: BLE001 - shadow data must never block an idea
                cache[key] = {"error": f"{exc}"[:200]}
        return cache[key]

    def _llm_recap(self, now: datetime, closed, total, month, sigs, plan, vrz, gex) -> str | None:
        llm = getattr(self.news, "llm", None)
        if llm is None or not llm.enabled:
            return None
        import json

        facts = _recap_facts(closed, total, month, sigs, plan, vrz, gex)
        return llm.write(RECAP_PROMPT.format(facts=json.dumps(facts, default=str)), "day recap")

    def _fallback_alert(self, now: datetime) -> None:
        """Once a day: Schwab chains failed, so option chains came from Alpaca (stocks / ETFs; no SPX / XSP)."""
        why = self.market.health.get("chains:schwab", "")
        self.status.setdefault("gates", []).append("Option chains from Alpaca (Schwab login lapsed) - no SPX / XSP")
        self.notifier.send(
            "⚠️ Schwab down - option chains from Alpaca",
            "<p>The Schwab option chains failed, so GEX levels, GEX ideas and the QQQ fade are using Alpaca's option "
            "data instead. SPX / XSP have no fallback (Alpaca has no index options) until Schwab is back.</p>"
            "<p>Re-authorize from the dashboard → Settings → Schwab connection.</p>"
            f"<pre>{html.escape(why[:500])}</pre>",
            dedupe_key=f"chain_fallback:{now.date().isoformat()}",
        )

    def _data_outage(self, now: datetime) -> None:
        detail = "; ".join(f"{k}: {v}" for k, v in self.market.health.items() if "error" in str(v) or k.startswith("scan:"))
        self.status.setdefault("gates", []).append("MARKET DATA UNAVAILABLE - entries blocked")
        self.notifier.send(
            "🛑 Market data down - no new trades",
            f"<p>All tickers failed to load. New entries are blocked; open trades are still managed on broker quotes.</p>"
            f"<p>If this is a Schwab token error, re-authorize from the dashboard → Settings → Schwab connection.</p>"
            f"<pre>{html.escape(detail[:1500])}</pre>",
            dedupe_key=f"outage:{now.date().isoformat()}",
        )

    # ------------------------------------------------------------------ emails
    def _signal_email(self, sig, note: str) -> None:
        self.notifier.send(
            f"📡 {sig.ticker} {sig.direction.upper()} VRZ signal {sig.score:.0f}%",
            f"<p><b>{html.escape(note)}</b></p>" + table([{
                "Ticker": sig.ticker, "Direction": sig.direction, "Score": sig.score, "Entry": sig.entry,
                "Stop (underlying)": sig.stop, "Target": sig.target, "R:R": sig.reward_risk,
            }]) + "<p>Components: " + html.escape(str(sig.components)) + "</p>",
            dedupe_key=f"signal:{sig.ticker}:{sig.direction}:{sig.bar_time}",
        )

    def _trade_opened_email(self, sig, symbol: str, qty: float, price: float, kind: str, stop_note: str = "",
                            target_px: float | None = None, stop_px: float | None = None) -> None:
        self.notifier.send(
            f"🚀 OPENED {symbol} x{qty:g} @ {price:.2f} ({kind})",
            f"<p><b>{html.escape(stop_note)}</b></p>" + table([{
                "Underlying": sig.ticker, "Direction": sig.direction, "Instrument": symbol, "Qty": qty, "Fill": price,
                "Stop": stop_px, "Target": target_px, "Signal score": sig.score,
                "Underlying invalidation": sig.stop, "Underlying target": sig.target,
                "Broker": f"{self.broker.name}{' (paper)' if self.broker.is_paper else ' (LIVE)'}",
            }]) + f"<p>Exits: stop/target, trailing after +{self.s.trail_activate_pct:.0%}, momentum fade, "
                  f"and every position closes {self.s.flatten_minutes_before_close} min before the bell.</p>",
        )

    def _trade_closed_email(self, t: dict, price: float, reason: str, pnl: float) -> None:
        icon = "🛑" if reason.startswith("STOP_LOSS") else "✅" if pnl >= 0 else "🔻"
        mult = 100.0 if t["asset_class"] == "option" else 1.0
        cost = float(t["entry_price"]) * float(t["qty"]) * mult
        held = ""
        try:
            held = str(datetime.now(datetime.fromisoformat(t["opened_at"]).tzinfo)
                       - datetime.fromisoformat(t["opened_at"])).split(".")[0]
        except (TypeError, ValueError):
            pass
        why = {"TARGET": "underlying reached 3x the first-candle range", "BREAKEVEN": "came back to the entry after +1x",
               "NO_PROGRESS": "had not moved enough by 10:00 CT", "EOD_FLATTEN": "end-of-day flatten"}.get(reason, reason)
        self.notifier.send(
            f"{icon} {'LIVE ' if t.get('broker') == LIVE_BROKER else ''}CLOSED {t['symbol']} {reason} P&L {pnl:+,.2f}",
            table([{"Instrument": t["symbol"], "Qty": t["qty"], "Entry": t["entry_price"], "Exit": price,
                    "Reason": why, "P&L $": pnl, "P&L %": f"{pnl / cost:+.0%}" if cost else "", "Held": held,
                    "Bot P&L total": round(self.ledger.total_realized_pnl(), 2)}]),
        )

    def daily_summary(self, now: datetime) -> None:
        if self.ledger.alert_seen(f"summary:{now.date().isoformat()}"):
            return      # already sent (this runs every cycle after the flatten time)
        trades = [t for t in self.ledger.trades_on(now.date())]
        closed = [t for t in trades if t["status"] == "CLOSED"]
        total = sum(float(t["realized_pnl"] or 0) for t in closed)
        sigs = self.ledger.signals_on(now.date())
        today = self.ledger.get_kv(f"fc_today:{now.date().isoformat()}") or {}
        month = sum(float(t["realized_pnl"] or 0) for t in self.ledger.trades(limit=5000)
                    if t["status"] == "CLOSED" and str(t["trade_date"])[:7] == now.date().isoformat()[:7])
        plan_html = ""
        if today:
            plan_html = ("<h3>Strategy today</h3>" + table([{
                "Decision": today.get("decision", "-"), "Why": today.get("reason", ""), "Profile": today.get("profile", ""),
                "Phase": today.get("phase", ""), "Size": today.get("size_mult", ""), "Pick": today.get("pick", ""),
                "Gap agrees": today.get("gap_agrees", ""), "Plan": today.get("grade", "")}]))
        vrz_today = [x for x in (self.ledger.get_kv("vrz_paper_log") or []) if x["date"] == now.date().isoformat()]
        if vrz_today:
            plan_html += "<h3>VRZ paper trades (simulated)</h3>" + table([{
                "Ticker": x["ticker"], "Side": x["direction"], "Shares": x["qty"], "Entry": x["entry_price"],
                "Exit": x["exit_price"], "Reason": x["exit_reason"], "P&L $": x["pnl"], "R": x.get("r")} for x in vrz_today])
        fomc = self.ledger.get_kv(f"fomc_paper:{now.date().isoformat()}")
        if fomc:
            plan_html += "<h3>FOMC paper trade (simulated)</h3>" + table([{
                "Status": fomc.get("status"), "Signal": fomc.get("signal", ""), "Contract": fomc.get("contract", ""),
                "Entry": fomc.get("entry", ""), "Exit": fomc.get("exit", ""), "Reason": fomc.get("exit_reason") or fomc.get("reason", ""),
                "P&L $": fomc.get("pnl", "")}])
        gex_today = [x for x in (self.ledger.get_kv("gex_ideas_log") or []) if x["date"] == now.date().isoformat()]
        if gex_today:
            sized = sum(float(x.get("pnl_sized", x["pnl"]) or 0) for x in gex_today)
            one = sum(float(x["pnl"] or 0) for x in gex_today)
            skipped = [x for x in gex_today if x.get("gate")]
            plan_html += (f"<h3>GEX ideas (paper, ${self.s.gex_risk_per_idea:,.0f} risk each)</h3>" + table([{
                "Ticker": x["ticker"], "Idea": f"{x['side']} {x['contract']}", "Setup": x["setup"], "Grade": x["grade"],
                "Qty": x.get("qty", 1), "Entry": x["entry"], "Exit": x["exit"], "Reason": x["reason"], "R": x.get("R"),
                "P&L $": x.get("pnl_sized", x["pnl"]), "Gate": x.get("gate", "")} for x in gex_today])
                + f"<p>Sized P&L <b>{sized:+,.2f}</b> · {sum(float(x.get('R') or 0) for x in gex_today):+.1f}R "
                  f"(1 contract each would be {one:+,.2f})"
                + (f" · gate ({self.s.gex_gate_mode}) flags {len(skipped)}, their 1-contract P&L "
                   f"{sum(float(x['pnl'] or 0) for x in skipped):+,.2f}" if skipped else "") + "</p>")
        strict_today = [x for x in (self.ledger.get_kv("gex_strict_log") or []) if x["date"] == now.date().isoformat()]
        if strict_today or (gex_today and self.s.gex_flip_rules == "shadow"):
            from ..strategy.gex_plan import CLASSIC_FLIP
            classic = [x for x in gex_today if x["setup"] in CLASSIC_FLIP]
            plan_html += ("<h3>Strict flip rules (shadow, not in the totals above)</h3>"
                          + (table([{"Ticker": x["ticker"], "Idea": f"{x['side']} {x['contract']}", "Setup": x["setup"],
                                     "Time": str(x.get("opened", ""))[11:16], "Qty": x.get("qty"), "Entry": x["entry"],
                                     "Exit": x["exit"], "Reason": x["reason"], "R": x.get("R"),
                                     "P&L $": x.get("pnl_sized")} for x in strict_today])
                             if strict_today else "<p>No confirmed flip rejection / reclaim today.</p>")
                          + f"<p>Strict: {len(strict_today)} trades, "
                            f"{sum(float(x.get('R') or 0) for x in strict_today):+.1f}R, "
                            f"{sum(float(x.get('pnl_sized') or 0) for x in strict_today):+,.2f} · "
                            f"classic flip: {len(classic)} trades, {sum(float(x.get('R') or 0) for x in classic):+.1f}R, "
                            f"{sum(float(x.get('pnl_sized', x['pnl']) or 0) for x in classic):+,.2f}</p>")
        confirm_today = [x for x in (self.ledger.get_kv("gex_confirm_log") or []) if x["date"] == now.date().isoformat()]
        if confirm_today or (gex_today and self.s.gex_confirm_rules == "shadow"):
            from ..strategy.gex_plan import CONFIRM_SETUPS
            unconf = [x for x in gex_today if x["setup"] in CONFIRM_SETUPS]
            plan_html += ("<h3>Confirmation rules (shadow, not in the totals above)</h3>"
                          + (table([{"Ticker": x["ticker"], "Idea": f"{x['side']} {x['contract']}", "Setup": x["setup"],
                                     "Time": str(x.get("opened", ""))[11:16], "VIX": x.get("vix"), "Qty": x.get("qty"),
                                     "Entry": x["entry"], "Exit": x["exit"], "Reason": x["reason"], "R": x.get("R"),
                                     "P&L $": x.get("pnl_sized")} for x in confirm_today])
                             if confirm_today else "<p>No confirmed flip / momentum idea today.</p>")
                          + f"<p>Confirmed: {len(confirm_today)} trades, "
                            f"{sum(float(x.get('R') or 0) for x in confirm_today):+.1f}R · "
                            f"same setups in the main book: {len(unconf)} trades, "
                            f"{sum(float(x.get('R') or 0) for x in unconf):+.1f}R, "
                            f"{sum(1 for x in unconf if x.get('confirm'))} of them unconfirmed at entry</p>")
        debate_today = [x for x in (self.ledger.get_kv("debate_log") or []) if x["date"] == now.date().isoformat()]
        debated = [x for x in (self.ledger.get_kv("debate_decisions") or []) if x["date"] == now.date().isoformat()]
        if debated:
            plan_html += ("<h3>Trade debate (bull / bear / judge, paper, not in the totals above)</h3>"
                          + (table([{"Ticker": x["ticker"], "Idea": f"{x['side']} {x['contract']}", "Setup": x["setup"],
                                     "Time": str(x.get("opened", ""))[11:16], "Conf": x.get("confidence"),
                                     "Qty": x.get("qty"), "Entry": x["entry"], "Exit": x["exit"],
                                     "Reason": x["reason"], "R": x.get("R"), "P&L $": x.get("pnl_sized"),
                                     "Why": x.get("why", "")} for x in debate_today])
                             if debate_today else "<p>The judge traded nothing today.</p>")
                          + f"<p>Debated {len(debated)} ideas, judge traded "
                            f"{sum(1 for x in debated if x['decision'] == 'TRADE')} · "
                            f"{sum(float(x.get('R') or 0) for x in debate_today):+.1f}R, "
                            f"{sum(float(x.get('pnl_sized') or 0) for x in debate_today):+,.2f}</p>")
        vol_calls = [x for x in (self.ledger.get_kv("vol_debate_decisions") or []) if x["date"] == now.date().isoformat()]
        if vol_calls:
            plan_html += ("<h3>Stock debate slice (volume scan, bull / bear / judge)</h3>" + table([{
                "Time": x["at"][11:16], "Ticker": x["ticker"], "RVOL": x.get("rvol"), "Decision": x["decision"],
                "Order": x.get("order", ""), "Why": x.get("why", "")} for x in vol_calls])
                + "<p>Its fills are in the broker table below (notes vol_debate).</p>")
        recap = self._llm_recap(now, closed, total, month, sigs, today, vrz_today, gex_today)
        if recap:
            plan_html = f"<p><i>{html.escape(recap)}</i></p>" + plan_html
        self.notifier.send(
            f"📊 Day summary {now:%a %b %d}: {len(closed)} trades, P&L {total:+,.2f}",
            plan_html + "<h3>Bot trades (broker)</h3>"
            + (table([{"Instrument": t["symbol"], "Side": t["direction"], "Qty": t["qty"], "Entry": t["entry_price"],
                       "Exit": t["exit_price"], "Reason": t["exit_reason"], "P&L $": t["realized_pnl"]} for t in closed])
               if closed else "<p>No bot trades today.</p>")
            + f"<p>Month to date: <b>{month:+,.2f}</b> · bot total: <b>{self.ledger.total_realized_pnl():+,.2f}</b></p>"
            + f"<p>Signals today: {len(sigs)} (traded {sum(1 for s in sigs if s['action'].startswith('TRADED'))}, "
              f"blocked {sum(1 for s in sigs if s['action'] == 'BLOCKED')}).</p>",
            dedupe_key=f"summary:{now.date().isoformat()}",
        )


RECAP_PROMPT = """Write a 3-5 sentence plain-English recap of this trading bot's day for its owner.
Use ONLY the facts in the JSON below - do not invent numbers, do not give advice to change risk or settings.
Mention P&L, what traded and why it exited, anything blocked, and the paper-tracked ideas if any.
Plain text, no markdown, no preamble.

{facts}"""


def _is_vol(t: dict) -> bool:
    return (t.get("notes") or "").startswith(VOL_TAG)


def _note_fields(notes: str | None) -> dict:
    """key=value parts of a ledger row's notes (tag|k=v|k=v)."""
    return dict(p.split("=", 1) for p in (notes or "").split("|")[1:] if "=" in p)


def _own_limits(t: dict) -> bool:
    """Slices with their own limits and sleeves: left out of the main engine's trade / open-position counts."""
    return _is_vol(t) or _is_gex_stock(t) or cs.is_cs(t) or sl.sleeve_of(t) in (sl.VPS, sl.TOP20)


def _is_gex_stock(t: dict) -> bool:
    """A trade of the GEX single-stock broker slice (gex_plan.stock_broker_filter)."""
    return (t.get("notes") or "").startswith(GEX_TAG) and t["underlying"] not in NOT_STOCKS


def _vol_exit_by(t: dict) -> datetime | None:
    import re

    m = re.search(r"exit_by ([^|\s]+)", t.get("notes") or "")
    try:
        return datetime.fromisoformat(m.group(1)) if m else None
    except ValueError:
        return None


def _close_gex(rec: dict, now: datetime, bid: float, spot: float, reason: str) -> dict:
    """A closed GEX paper idea: pnl per contract, R against the planned risk, sized P&L, best / worst R while open."""
    pnl = round((bid - rec["entry"]) * 100, 2)
    risk = rec.get("risk_1c")
    r_of = (lambda px: round((px - rec["entry"]) * 100 / risk, 2)) if risk else (lambda px: None)
    return {**rec, "closed": now.isoformat(timespec="seconds"), "exit": bid, "exit_spot": spot, "reason": reason,
            "pnl": pnl, "R": r_of(bid), "best_R": r_of(rec.get("hi", bid)), "worst_R": r_of(rec.get("lo", bid)),
            "pnl_sized": round(pnl * rec.get("qty", 1), 2)}


def _recap_facts(closed, total, month, sigs, plan, vrz, gex) -> dict:
    return {
        "realized_pnl_today": round(total, 2), "month_to_date": round(month, 2),
        "trades": [{k: t[k] for k in ("symbol", "direction", "entry_price", "exit_price", "exit_reason", "realized_pnl")}
                   for t in closed],
        "signals": len(sigs), "signals_blocked": [s["reason"] for s in sigs if s["action"] == "BLOCKED"][:5],
        "strategy_decision": {k: plan.get(k) for k in ("decision", "reason")} if plan else None,
        "vrz_paper": [{k: x.get(k) for k in ("ticker", "direction", "exit_reason", "pnl")} for x in vrz],
        "gex_ideas_paper": [{k: x.get(k) for k in ("ticker", "side", "setup", "grade", "reason", "R", "qty",
                                                    "pnl_sized", "gate")} for x in gex],
    }


def _json_list(raw) -> list:
    import json

    if not raw:
        return []
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
        return list(value) if isinstance(value, list) else []
    except ValueError:
        return []
