"""Phone app (iPhone + Android): one profit/loss line per strategy and per trade; tap a trade for its details.

`python -m src.mobile_app` (Cloud Run service ai-trading-app, deploy/deploy.sh). It downloads the engine's
ledger.db from the bucket every 30 s and never writes to it, and never talks to a broker. Its one control,
"Close now" on an open trade, only records a request in control.json (close_requests {trade id: time}); the
engine's next cycle closes that trade through its normal exit path (src/app.py, TradingEngine.close_requested).

Login: the same Google Authenticator code as the dashboard (MFA_SECRET); a signed, HttpOnly cookie keeps the
phone logged in for SESSION_DAYS. Five wrong codes lock the login for 5 minutes.
Installable: a web-app manifest + service worker + PNG icons, so Safari ("Add to Home Screen") and Chrome
("Install app") open it full-screen like a native app. APP_NAME sets the name shown everywhere.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import struct
import threading
import time
import zlib
from datetime import date, datetime, timezone
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs
from zoneinfo import ZoneInfo

import pyotp

from .core.settings import Settings, env
from .data.models import parse_occ
from .strategy import sleeves as sl

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
HERE = Path(__file__).parent / "mobile"
SESSION_DAYS = 30
LEDGER_TTL = 30
MAX_FAILED, LOCK_SECONDS = 5, 300
COOKIE = "app_session"

REASONS = {
    "TIME_EXIT": "Closed on time", "EOD_FLATTEN": "Closed before the market close", "STOP_LOSS": "Stop hit",
    "STOP_LOSS (broker)": "Stop hit", "TARGET": "Target hit", "TARGET (broker)": "Target hit",
    "TARGET_VWAP": "Reached the VWAP target", "OPTION_STOP": "Option lost half its value",
    "EXPIRED": "Expired worthless - kept the full credit", "NEAR_STRIKE_CLOSE": "Bought back near the strike",
    "MANUAL_FLATTEN": "Closed by hand", "SIGNAL_INVALIDATED": "Setup no longer valid",
    "MANUAL_CLOSE": "Closed by you in the app",
}
KINDS = {"long": "Long option", "debit": "Debit spread", "credit": "Credit spread"}


def app_name() -> str:
    return env("APP_NAME", "Edge Lab")


# ------------------------------------------------------------------------------------------------ auth
class Auth:
    def __init__(self, secret: str, clock=time.time):
        self.secret, self.clock = secret, clock
        self.key = hmac.new(secret.encode(), b"mobile-app-session-v1", hashlib.sha256).digest()
        self.failed, self.locked_until = 0, 0.0
        self.lock = threading.Lock()

    def code_ok(self, code: str) -> tuple[bool, str]:
        with self.lock:
            if self.clock() < self.locked_until:
                return False, f"Too many tries. Wait {int(self.locked_until - self.clock())} s."
            ok = bool(code) and code.strip().isdigit() and pyotp.TOTP(self.secret).verify(
                code.strip(), for_time=self.clock(), valid_window=1)
            if ok:
                self.failed = 0
                return True, ""
            self.failed += 1
            if self.failed >= MAX_FAILED:
                self.failed, self.locked_until = 0, self.clock() + LOCK_SECONDS
            return False, "That code didn't work. Try the current one."

    def token(self) -> str:
        exp = str(int(self.clock() + SESSION_DAYS * 86400))
        return f"{exp}.{hmac.new(self.key, exp.encode(), hashlib.sha256).hexdigest()}"

    def valid(self, token: Optional[str]) -> bool:
        if not token or "." not in token:
            return False
        exp, sig = token.split(".", 1)
        good = hmac.new(self.key, exp.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and exp.isdigit() and int(exp) > self.clock()


# ------------------------------------------------------------------------------------------------ data
def _fields(notes: str) -> dict:
    return dict(p.split("=", 1) for p in (notes or "").split("|")[1:] if "=" in p)


def _et(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(ET)


def contract_name(symbol: str) -> str:
    """SPY261222P00590000 -> 'SPY 590 put · Dec 22'."""
    p = parse_occ(symbol or "")
    if not p:
        return symbol or ""
    root, exp, pc, k = p
    return f"{root} {k:g} {'call' if pc == 'C' else 'put'} · {exp:%b} {exp.day}"


def _held(a: Optional[datetime], b: Optional[datetime]) -> Optional[str]:
    if not a or not b:
        return None
    m = int((b - a).total_seconds() // 60)
    if m < 60:
        return f"{m} min"
    if m < 24 * 60:
        return f"{m // 60} h {m % 60} min"
    return f"{m // 1440} d {(m % 1440) // 60} h"


def trade_view(t: dict) -> dict:
    """One trade for the phone: a headline and a list of (label, value) details in plain words."""
    key = sl.sleeve_of(t)
    notes = t.get("notes") or ""
    f = _fields(notes)
    opened, closed = _et(t.get("opened_at")), _et(t.get("closed_at"))
    pnl = float(t["realized_pnl"]) if t.get("realized_pnl") is not None else None
    qty = float(t.get("qty") or 0)
    entry = float(t.get("entry_price") or 0)
    exit_ = t.get("exit_price")
    side = "Bullish" if t.get("direction") == "bull" else "Bearish"
    rows: list[tuple[str, str]] = [("Strategy", sl.LABELS.get(key, "Other"))]

    if key == sl.CS:
        rows.append(("Trade", f"Sold {contract_name(t['symbol'])} / bought {contract_name(f.get('long', ''))}"))
        rows += [("Spreads", f"{qty:g}"), ("Credit received", f"${entry:.2f} per spread")]
        if exit_ is not None:
            rows.append(("Paid to close", f"${float(exit_):.2f} per spread"))
        headline, what = f"{t['underlying']} call credit spread", "Credit spread"
    elif key == sl.TOP20:
        kind = KINDS.get(f.get("kind", ""), "Option")
        legs = f"Bought {contract_name(t['symbol'])}"
        if f.get("short"):
            legs += f" / sold {contract_name(f['short'])}"
        rows += [("Trade", legs), ("Structure", kind), ("Contracts", f"{qty:g}")]
        rows.append(("Entry", f"${abs(entry):.2f} {'credit' if entry < 0 else 'debit'} per spread"
                     if f.get("short") else f"${entry:.2f} per contract"))
        if exit_ is not None:
            rows.append(("Exit", f"${float(exit_):.2f} per {'spread' if f.get('short') else 'contract'}"))
        headline, what = f"{t['underlying']} {kind.lower()}", kind
    else:
        rows += [("Contract", contract_name(t["symbol"])), ("Contracts", f"{qty:g}"),
                 ("Bought at", f"${entry:.2f}")]
        if exit_ is not None:
            rows.append(("Sold at", f"${float(exit_):.2f}"))
        p = parse_occ(t.get("symbol") or "")
        what = ("Call" if p and p[2] == "C" else "Put") if p else "Stock"
        headline = f"{t['underlying']} {what.lower()}"
    rows.append(("Direction", side))
    cost = abs(entry) * qty * 100
    if pnl is not None:
        rows.append(("Profit / loss", f"{'+' if pnl >= 0 else '-'}${abs(pnl):,.2f}"))
        if cost > 0 and key not in (sl.CS,) and not f.get("short"):
            rows.append(("Return on premium", f"{100 * pnl / cost:+.0f}%"))
    if opened:
        rows.append(("Opened", f"{opened:%a %b} {opened.day}, {opened:%I:%M %p} ET".replace(" 0", " ")))
    if closed:
        rows.append(("Closed", f"{closed:%a %b} {closed.day}, {closed:%I:%M %p} ET".replace(" 0", " ")))
    held = _held(opened, closed)
    if held:
        rows.append(("Held for", held))
    if t.get("exit_reason"):
        r = t["exit_reason"]
        rows.append(("Why it closed", REASONS.get(r, r.replace("_", " ").capitalize())))
    if t.get("underlying_stop") is not None and key in (sl.VPS, sl.GEX_INDEX, sl.GEX_STOCK):
        rows.append((f"{t['underlying']} stop", f"{float(t['underlying_stop']):.2f}"))
    if t.get("underlying_target") is not None and key in (sl.VPS, sl.GEX_INDEX, sl.GEX_STOCK):
        rows.append((f"{t['underlying']} target", f"{float(t['underlying_target']):.2f}"))
    if key in (sl.GEX_INDEX, sl.GEX_STOCK):
        parts = notes.split("|")
        if len(parts) > 1:
            rows.append(("Setup", parts[1]))
    if key == sl.VPS and f.get("level"):
        rows.append(("Setup", f"Swept {f['level']} and reclaimed it"))
    if key == sl.TOP20:
        rows.append(("Signal score", f"{t.get('signal_score')}"))
    return {"id": t["id"], "sleeve": key, "ticker": t.get("underlying"), "headline": headline, "what": what,
            "status": t.get("status"), "pnl": pnl, "date": (opened or closed).date().isoformat() if (opened or closed)
            else t.get("trade_date"), "time": f"{opened:%I:%M %p}".lstrip("0") if opened else "",
            "details": [{"label": a, "value": b} for a, b in rows]}


def curve(trades: list[dict], capital: float, start: str) -> list[dict]:
    """Balance after each closed trade, from capital at the start date: [{t: ISO time ET, v: balance}]."""
    pts = [{"t": f"{start}T09:30:00", "v": round(capital, 2)}]
    eq = capital
    for t in sorted((t for t in trades if t.get("status") == "CLOSED"), key=lambda t: t.get("closed_at") or ""):
        eq += float(t.get("realized_pnl") or 0)
        when = _et(t.get("closed_at"))
        pts.append({"t": when.strftime("%Y-%m-%dT%H:%M:00") if when else pts[-1]["t"], "v": round(eq, 2)})
    return pts


def build(trades: list[dict], s: Settings, today: date, close_requests: Optional[dict] = None) -> dict:
    mine = [t for t in trades if sl.sleeve_of(t) and sl.counted(t, s.sleeve_start)]
    pending = {str(k) for k in (close_requests or {})}
    rows = sl.summary(mine, s.sleeve_capital, s.sleeve_start, today)
    views = sorted((dict(trade_view(t), close_pending=t.get("status") == "OPEN" and str(t["id"]) in pending)
                    for t in mine), key=lambda v: (v["status"] != "OPEN", v["date"] or "", v["id"]),
                   reverse=False)
    open_ = [v for v in views if v["status"] == "OPEN"]
    closed = sorted((v for v in views if v["status"] != "OPEN"), key=lambda v: (v["date"] or "", v["id"]),
                    reverse=True)
    total = round(sum(r.pnl for r in rows), 2)
    capital = s.sleeve_capital * len(rows)
    start = date.fromisoformat(s.sleeve_start)
    return {
        "app": app_name(), "as_of": datetime.now(ET).strftime("%I:%M %p ET").lstrip("0"),
        "start": f"{start:%b} {start.day}", "capital": s.sleeve_capital,
        "total": {"pnl": total, "return_pct": round(100 * total / capital, 2) if capital else 0.0,
                  "today": round(sum(r.today_pnl for r in rows), 2), "trades": sum(r.trades for r in rows),
                  "open": len(open_), "curve": curve(mine, capital, s.sleeve_start)},
        "strategies": [{"key": r.key, "label": r.label, "pnl": r.pnl, "equity": r.equity, "return_pct": r.return_pct,
                        "trades": r.trades, "wins": r.wins, "open": r.open, "drawdown_pct": r.max_drawdown_pct,
                        "today": r.today_pnl,
                        "curve": curve([t for t in mine if sl.sleeve_of(t) == r.key], s.sleeve_capital,
                                       s.sleeve_start)} for r in rows],
        "trades": open_ + closed,
    }


class Data:
    """The engine's ledger.db from the bucket, refreshed at most every LEDGER_TTL seconds."""

    def __init__(self, store=None):
        from .core.store import Store

        self.store = store or Store.from_env(os.getenv("APP_STATE_DIR", "data/app"))
        self.lock = threading.Lock()
        self.at, self.cache = 0.0, None

    def payload(self, fresh: bool = False) -> dict:
        with self.lock:
            if fresh or self.cache is None or time.time() - self.at > LEDGER_TTL:
                self.cache, self.at = self._load(), time.time()
            return self.cache

    def request_close(self, trade_id: int) -> tuple[bool, str]:
        """Record "Close now" for an OPEN bot trade in control.json; the engine does the closing."""
        t = next((x for x in self.payload(fresh=True)["trades"] if x["id"] == trade_id), None)
        if t is None or t["status"] != "OPEN":
            return False, "This trade is not open any more."
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.store.update_json("control.json", lambda c: {
            **(c or {}), "close_requests": {**((c or {}).get("close_requests") or {}), str(trade_id): stamp}})
        self.cache = None
        log.warning("App close request for trade %s (%s)", trade_id, t["headline"])
        return True, "Close requested. The bot closes it at its next check (within about 30 s while the market is open)."

    def _load(self) -> dict:
        from .app import load_settings
        from .core.ledger import Ledger

        s = load_settings(self.store)
        requests = (self.store.read_json("control.json", {}) or {}).get("close_requests") or {}
        trades: list[dict] = []
        if self.store.download("ledger.db", "app_ledger.db") or os.path.exists(self.store.local_path("app_ledger.db")):
            led = Ledger(self.store.local_path("app_ledger.db"))
            try:
                trades = led.trades(limit=50_000)
            finally:
                led.conn.close()
        return build(trades, s, datetime.now(ET).date(), requests)


# ------------------------------------------------------------------------------------------------ icons
def png(size: int) -> bytes:
    """App icon: deep green rounded square with three rising white bars (no image libraries needed)."""
    r = size * 0.22
    bars = [(0.22, 0.58), (0.42, 0.42), (0.62, 0.24)]            # (left x, top y) as a share of the size
    bw, bottom = 0.16, 0.78
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            cx = min(max(x, r), size - 1 - r)
            cy = min(max(y, r), size - 1 - r)
            inside = (x - cx) ** 2 + (y - cy) ** 2 <= r * r
            if not inside:
                row += b"\x00\x00\x00\x00"
                continue
            t = y / size
            col = (int(16 + 8 * t), int(122 - 40 * t), int(84 - 20 * t))
            for bx, top in bars:
                if bx * size <= x < (bx + bw) * size and top * size <= y < bottom * size:
                    col = (255, 255, 255)
            row += bytes(col) + b"\xff"
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


_ICONS: dict[int, bytes] = {}


def icon(size: int) -> bytes:
    if size not in _ICONS:
        _ICONS[size] = png(size)
    return _ICONS[size]


def manifest() -> dict:
    name = app_name()
    return {"name": name, "short_name": name[:12], "start_url": "/", "scope": "/", "display": "standalone",
            "background_color": "#f4f5f2", "theme_color": "#0f6b4f",
            "icons": [{"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
                      {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"},
                      {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}]}


SW = """const C='app-v2';
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(['/'])));self.skipWaiting();});
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);
 if(e.request.method!=='GET'||u.pathname.startsWith('/api/'))return;
 e.respondWith(fetch(e.request).then(r=>{const k=r.clone();caches.open(C).then(c=>c.put(e.request,k));return r;})
 .catch(()=>caches.match(e.request)));});
"""


# ------------------------------------------------------------------------------------------------ server
def page(name: str) -> str:
    return (HERE / name).read_text(encoding="utf-8").replace("{{APP_NAME}}", _html(app_name()))


def _html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_handler(auth: Auth, data):
    class Handler(BaseHTTPRequestHandler):
        server_version = "app"

        def log_message(self, fmt, *args):  # noqa: D401 - quiet access log
            log.debug(fmt, *args)

        def _cookie(self) -> Optional[str]:
            c = cookies.SimpleCookie(self.headers.get("Cookie") or "")
            return c[COOKIE].value if COOKIE in c else None

        def _send(self, code: int, body: bytes, ctype: str, headers: Optional[dict] = None, cache: str = "no-store"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/manifest.webmanifest":
                return self._send(200, json.dumps(manifest()).encode(), "application/manifest+json", cache="max-age=3600")
            if path == "/sw.js":
                return self._send(200, SW.encode(), "text/javascript")
            if path in ("/icon-192.png", "/icon-512.png", "/apple-touch-icon.png"):
                size = {"/icon-192.png": 192, "/icon-512.png": 512}.get(path, 180)
                return self._send(200, icon(size), "image/png", cache="max-age=86400")
            if path == "/healthz":
                return self._send(200, b"ok", "text/plain")
            authed = auth.valid(self._cookie())
            if path == "/api/data":
                if not authed:
                    return self._send(401, b'{"error":"login"}', "application/json")
                try:
                    body = json.dumps(data.payload()).encode()
                except Exception as exc:  # noqa: BLE001
                    log.exception("data load failed")
                    return self._send(503, json.dumps({"error": str(exc)[:200]}).encode(), "application/json")
                return self._send(200, body, "application/json")
            if path == "/logout":
                return self._send(303, b"", "text/plain", {"Location": "/", "Set-Cookie": f"{COOKIE}=; Max-Age=0; Path=/"})
            if path == "/":
                return self._send(200, page("app.html" if authed else "login.html").encode(), "text/html; charset=utf-8")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/api/close":
                # cookie (SameSite=Lax) + a custom header a cross-site form cannot send
                if not auth.valid(self._cookie()) or self.headers.get("X-Requested-With") != "edge-lab":
                    return self._send(401, b'{"error":"login"}', "application/json")
                n = min(int(self.headers.get("Content-Length") or 0), 1000)
                try:
                    tid = int(json.loads(self.rfile.read(n) or b"{}").get("id"))
                except (ValueError, TypeError, AttributeError):
                    return self._send(400, b'{"error":"bad request"}', "application/json")
                ok, msg = data.request_close(tid)
                return self._send(200 if ok else 409, json.dumps({"ok": ok, "message": msg}).encode(),
                                  "application/json")
            if path != "/login":
                return self._send(404, b"not found", "text/plain")
            n = min(int(self.headers.get("Content-Length") or 0), 1000)
            code = (parse_qs(self.rfile.read(n).decode(errors="ignore")).get("code") or [""])[0]
            ok, why = auth.code_ok(code)
            if not ok:
                return self._send(401, json.dumps({"error": why}).encode(), "application/json")
            secure = "; Secure" if (self.headers.get("X-Forwarded-Proto") or "") == "https" else ""
            cookie = f"{COOKIE}={auth.token()}; Max-Age={SESSION_DAYS * 86400}; Path=/; HttpOnly; SameSite=Lax{secure}"
            return self._send(200, b'{"ok":true}', "application/json", {"Set-Cookie": cookie})
    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    secret = env("MFA_SECRET")
    if not secret:
        raise SystemExit("MFA_SECRET is not set: refusing to start without Google Authenticator protection")
    port = int(os.getenv("PORT", "8080"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), make_handler(Auth(secret), Data()))
    log.info("%s on :%d", app_name(), port)
    srv.serve_forever()


if __name__ == "__main__":
    main()
