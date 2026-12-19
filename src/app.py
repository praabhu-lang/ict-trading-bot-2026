"""Command-line entry point used by the Cloud Run jobs.

  python -m src.app premarket            # 08:45 ET pre-market plan email
  python -m src.app run --minutes 14     # engine loop (scheduled every 15 min during the session)
  python -m src.app cycle                # one engine cycle (debugging)
  python -m src.app flatten              # close every bot-managed position now
  python -m src.app test-email           # verify Resend email alerts
  python -m src.app scan                 # forced post-open scan: refresh levels/signals, no orders
  python -m src.app backtest --tickers SPY,QQQ --start 2026-08-01 --end 2026-09-30
  python -m src.app gex-archive          # 18:00 ET: save today's gexbot EOD GEX archive (for future GEX backtests)
  python -m src.app nightly              # 18:15 ET: update the backtest database + greeks, re-run the smart-rule backtest
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, timedelta

from .agents.news_agent import NewsAgent
from .agents.orchestrator import LIVE_BROKER, TradingEngine
from .agents.premarket import run_premarket
from .alerts.notifier import Notifier
from .brokers import BrokerUnavailable, make_broker
from .core.clock import Clock
from .core.ledger import Ledger
from .core.settings import Settings
from .core.store import LockHeld, Store
from .data.market import MarketData
from .data.schwab import SchwabTokenStore

log = logging.getLogger("app")
LEDGER = "ledger.db"
CONTROL = "control.json"
LOCK = "locks/engine.lock"


def load_settings(store: Store) -> Settings:
    return Settings.from_overrides(store.read_json(CONTROL, {}) or {})


def _effective_broker_name(settings: Settings, ledger: Ledger) -> str:
    """Never switch platforms with positions open: finish managing them on their broker first."""
    # The live GEX slice's trades live on their own account (engine.live_broker): they never move the main engine.
    open_brokers = {t["broker"] for t in ledger.open_trades() if t["broker"] != LIVE_BROKER}
    if open_brokers and settings.broker not in open_brokers:
        name = sorted(open_brokers)[0]
        ledger.log("WARN", f"Broker switch to {settings.broker} deferred: open trades on {name}")
        return name
    return settings.broker


def _live_broker(settings: Settings, ledger: Ledger, broker, store, notifier, clock):
    """The real-money account of the single-stock GEX slice: needed while gex_stocks_live is on or a trade booked
    on it is still open. None (with an alert) when it cannot be built - never a silent fallback to paper."""
    needed = settings.gex_stocks_live or any(t["broker"] == LIVE_BROKER for t in ledger.open_trades())
    if not needed:
        return None
    if broker.name == LIVE_BROKER:
        return broker
    try:
        return make_broker(LIVE_BROKER, store)
    except BrokerUnavailable as exc:
        ledger.log("ERROR", f"Live GEX account unavailable: {exc}")
        notifier.send("🛑 Live GEX account unavailable", f"<p>{exc}</p><p>No live orders this run; open live trades "
                      f"are not managed until it is fixed.</p>", dedupe_key=f"live_broker:{clock.now().date()}:{exc}")
        return None


def cmd_run(minutes: float, single: bool = False, flatten: bool = False) -> int:
    store = Store.from_env()
    clock = Clock()
    try:
        # Wait out a short holder (e.g. the pre-market job) instead of skipping a whole session block.
        with store.lock(LOCK, ttl_seconds=int(minutes * 60) + 180, wait_seconds=180):
            store.download(LEDGER)
            ledger = Ledger(store.local_path(LEDGER))
            notifier = Notifier.from_env(ledger)
            settings = load_settings(store)
            try:
                broker = make_broker(_effective_broker_name(settings, ledger), store)
            except BrokerUnavailable as exc:
                ledger.log("ERROR", str(exc))
                notifier.send("🛑 Engine cannot start: broker unavailable", f"<p>{exc}</p>",
                              dedupe_key=f"broker:{clock.now().date()}:{exc}")
                store.upload(LEDGER)
                return 2
            live = _live_broker(settings, ledger, broker, store, notifier, clock)
            engine = TradingEngine(settings, ledger, broker, MarketData.from_env(store), NewsAgent(), notifier, clock,
                                   live_broker=live)

            def after_cycle():
                fresh = load_settings(store)
                fresh.broker = broker.name
                engine.s = fresh
                engine.calendar.custom = fresh.custom_events
                engine.calendar.buffer_minutes = fresh.event_buffer_minutes
                ctl = store.read_json(CONTROL, {}) or {}
                scan_req = ctl.get("scan_requested_at")
                if scan_req and scan_req != ledger.get_kv("scan_handled_at"):
                    ledger.set_kv("scan_handled_at", scan_req)
                    n = engine.scan_and_trade(clock.now(), trade=False)
                    ledger.log("INFO", f"Dashboard post-open scan {scan_req}: {n} tickers analysed")
                for tid, at in (ctl.get("close_requests") or {}).items():   # phone app "Close now"
                    if ledger.get_kv(f"close_handled:{tid}") == at:
                        continue
                    if engine.close_requested(int(tid)) == "done":
                        ledger.set_kv(f"close_handled:{tid}", at)
                request = ctl.get("flatten_requested_at")
                if request and request != ledger.get_kv("flatten_handled_at"):
                    ledger.log("WARN", f"Dashboard flatten request {request}")
                    engine.flatten_all("MANUAL_FLATTEN")
                    ledger.set_kv("flatten_handled_at", request)
                store.upload(LEDGER)

            if flatten:
                engine.flatten_all("MANUAL_FLATTEN")
                store.upload(LEDGER)
            elif single:
                engine.run_cycle(scan=True)
                after_cycle()
            else:
                engine.run_loop(minutes, on_cycle=after_cycle)
            ledger.close()
            return 0
    except LockHeld:
        log.warning("Another engine run holds the lock - exiting")
        return 0


def cmd_premarket(send_email: bool = True) -> int:
    store = Store.from_env()
    try:
        return _premarket_locked(store, send_email)
    except LockHeld:
        print("Engine is running (lock held) - levels are already being refreshed every 5 minutes.")
        return 0


def cmd_scan() -> int:
    """Forced post-open scan (no orders). Used by the dashboard when the engine is not running."""
    store = Store.from_env()
    try:
        with store.lock(LOCK, ttl_seconds=600, wait_seconds=20):
            store.download(LEDGER)
            ledger = Ledger(store.local_path(LEDGER))
            settings = load_settings(store)
            # Display-only: no broker needed, no orders possible.
            engine = TradingEngine(settings, ledger, None, MarketData.from_env(store), NewsAgent(),
                                   Notifier.from_env(ledger), Clock())
            n = engine.scan_and_trade(Clock().now(), trade=False)
            last = ledger.get_kv("last_scan")
            store.upload(LEDGER)
            ledger.close()
        print(json.dumps({"analysed": n, **(last or {})}, default=str))
        return 0
    except LockHeld:
        print(json.dumps({"queued": True, "message": "Engine is running - it will run this scan within ~30 s"}))
        return 0


def _premarket_locked(store: Store, send_email: bool) -> int:
    with store.lock(LOCK, ttl_seconds=900, wait_seconds=60):
        store.download(LEDGER)
        ledger = Ledger(store.local_path(LEDGER))
        settings = load_settings(store)
        report = run_premarket(settings, ledger, MarketData.from_env(store), NewsAgent(),
                               Notifier.from_env(ledger), SchwabTokenStore(store), Clock().now(), send_email)
        store.upload(LEDGER)
        ledger.close()
    print(json.dumps(report, default=str, indent=2))
    return 0


def cmd_test_email() -> int:
    from datetime import datetime, timezone

    n = Notifier.from_env()
    ok = n.send("✅ ICT Trading Bot - test alert",
                f"<p>Email alerts are working. Sent {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.</p>"
                "<p>You will receive: pre-market plan, high-convergence signals, trade opened (with stop), "
                "stop-loss / target / exit alerts, broker-stop warnings, data-outage and engine-error alerts, "
                "and an end-of-day summary.</p>")
    print("sent" if ok else f"FAILED: {n.last_error}")
    return 0 if ok else 1


def cmd_gex_archive() -> int:
    from .data.gexbot import GexbotClient, archive_eod

    client = GexbotClient()
    if not client.configured:      # no gexbot subscription: GEX comes from Schwab chains (nightly archives those)
        print("GEXBOT_API_KEY not set - gexbot EOD archive skipped")
        return 0
    store = Store.from_env()
    results = archive_eod(client, store, load_settings(store).universe)
    print(json.dumps(results, indent=2))
    failed = [t for t, r in results.items() if r.startswith("FAILED")]
    if failed:
        Notifier.from_env().send("⚠️ gexbot EOD archive failed", "<pre>" + json.dumps(results, indent=2) + "</pre>",
                                 dedupe_key=f"gexarchive:{date.today().isoformat()}")
    covered = [t for t, r in results.items() if r != "not covered by gexbot"]
    return 1 if failed and len(failed) == len(covered) else 0   # every covered ticker failed (e.g. key rejected)


def cmd_nightly() -> int:
    from .core.clock import previous_trading_day
    from .nightly import run_nightly

    store = Store.from_env()
    now = Clock().now()
    today = now.date() if now.hour >= 16 else previous_trading_day(now.date())

    def with_ledger(fn):
        with store.lock(LOCK, ttl_seconds=600, wait_seconds=300):
            store.download(LEDGER)
            ledger = Ledger(store.local_path(LEDGER))
            fn(ledger)
            ledger.log("INFO", "Nightly: ledger updated")
            store.upload(LEDGER)
            ledger.close()

    report = run_nightly(store, MarketData.from_env(store), with_ledger, today)
    replay = report.pop("gex_replay_full", None)
    print(json.dumps(report, default=str, indent=2))
    if replay and today.weekday() == 4:
        _gex_replay_email(replay, today)
    try:
        with_ledger(lambda led: led.set_kv("nightly_report", {"date": today.isoformat(), **report}))
    except Exception:  # noqa: BLE001 - the report is also in the job log
        pass
    failed = {k: v for k, v in (report.get("updates") or {}).items() if str(v).startswith("FAILED")}
    if failed or "research" in report or "housekeeping" in report or report.get("space_warnings"):
        Notifier.from_env().send("⚠️ Nightly database update needs attention",
                                 "<pre>" + json.dumps(report, default=str, indent=2) + "</pre>",
                                 dedupe_key=f"nightly:{today.isoformat()}")
    return 0


def _gex_replay_email(rep: dict, today: date) -> None:
    """Friday: the week's GEX ideas replay (what the GEX tab would have suggested, and how it went)."""
    from .alerts.notifier import table

    week = (today - timedelta(days=6)).isoformat()
    trades = [t for t in rep.get("trades", []) if t["date"] >= week]
    tot = rep.get("total") or {}
    body = (f"<p>Replayed {rep.get('ticker_days', 0)} ticker-days ({', '.join(rep.get('tickers', []))}) over the last "
            f"{len(rep.get('days', []))} sessions. All-window: {tot.get('ideas', 0)} ACTIVE ideas, "
            f"{tot.get('win_R_%', 0)}% won on the underlying, option P&L ${tot.get('opt_pnl_$', 0):,.0f} "
            f"(1 contract, SPY/QQQ priced).</p>"
            "<h3>This week's ACTIVE ideas</h3>" + (table([{k: t.get(k) for k in (
                "date", "ticker", "time", "side", "setup", "rate", "reason", "R", "contract", "pnl")} for t in trades])
                if trades else "<p>None.</p>")
            + "<h3>Every trigger by convergence rate</h3>" + table(rep.get("by_bucket") or []))
    Notifier.from_env().send(f"🧲 GEX ideas weekly replay {today:%b %d}: {len(trades)} ideas this week", body,
                             dedupe_key=f"gexreplay:{today.isoformat()}")


def cmd_backtest(tickers: list[str], start: date, end: date, capital: float, gex: str = "none") -> int:
    from .backtest.data import HistoricalData
    from .backtest.engine import Backtester
    from .backtest.gex_history import VolumeGexHistory

    store = Store.from_env()
    settings = load_settings(store)
    data = HistoricalData()
    bars = {t: data.stock_bars(t, start, end) for t in tickers}
    spy = bars["SPY"] if "SPY" in bars else data.stock_bars("SPY", start, end)  # SPY-alignment filter
    gex_fn = None
    if gex == "volume":  # GEX rebuilt from real option volume (no open-interest history exists)
        gex_fn = VolumeGexHistory()
        for t, df in bars.items():
            gex_fn.prepare(t, start, end, df.groupby(df.index.date)["close"].last())
    result = Backtester(settings, capital, bars, data.option_bars, spy_bars=spy, gex_fn=gex_fn).run(start, end)
    print(json.dumps({"stats": result["stats"], "data_sources": data.source_used}, default=str, indent=2))
    return 0


def cmd_biotech() -> int:
    """Biotech gap scanner, paper only: pre-market = scan, after 16:00 ET = settle open paper positions."""
    from .agents.biotech_scanner import run_biotech_scan

    store = Store.from_env()
    try:
        with store.lock(LOCK, ttl_seconds=600, wait_seconds=120):
            store.download(LEDGER)
            ledger = Ledger(store.local_path(LEDGER))
            settings = load_settings(store)
            market = MarketData.from_env(store)
            report = run_biotech_scan(settings, ledger, market.schwab, NewsAgent(), Notifier.from_env(ledger),
                                      Clock().now())
            store.upload(LEDGER)
            ledger.close()
    except LockHeld:
        log.warning("Another run holds the lock - biotech scan skipped")
        return 0
    print(json.dumps(report, default=str, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="python -m src.app")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--minutes", type=float, default=14)
    sub.add_parser("cycle")
    sub.add_parser("flatten")
    sub.add_parser("test-email")
    sub.add_parser("scan")
    sub.add_parser("gex-archive")
    sub.add_parser("nightly")
    sub.add_parser("biotech")
    pre = sub.add_parser("premarket")
    pre.add_argument("--no-email", action="store_true")
    bt = sub.add_parser("backtest")
    bt.add_argument("--tickers", default="SPY,QQQ")
    bt.add_argument("--start", type=date.fromisoformat, required=True)
    bt.add_argument("--end", type=date.fromisoformat, required=True)
    bt.add_argument("--capital", type=float, default=10_000)
    bt.add_argument("--gex", choices=("none", "volume"), default="none",
                    help="volume = GEX rebuilt from historical option volume (approximation)")
    a = p.parse_args(argv)

    if a.cmd == "run":
        return cmd_run(a.minutes)
    if a.cmd == "cycle":
        return cmd_run(1, single=True)
    if a.cmd == "flatten":
        return cmd_run(1, flatten=True)
    if a.cmd == "scan":
        return cmd_scan()
    if a.cmd == "gex-archive":
        return cmd_gex_archive()
    if a.cmd == "nightly":
        return cmd_nightly()
    if a.cmd == "biotech":
        return cmd_biotech()
    if a.cmd == "test-email":
        return cmd_test_email()
    if a.cmd == "premarket":
        return cmd_premarket(not a.no_email)
    return cmd_backtest([t.strip().upper() for t in a.tickers.split(",")], a.start, a.end, a.capital, a.gex)


if __name__ == "__main__":
    sys.exit(main())
