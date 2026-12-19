"""Phone app (src/mobile_app.py): login, read-only data, trade details in plain words."""
import json
import threading
import urllib.error
import urllib.request
from datetime import date
from http.server import ThreadingHTTPServer

import pyotp
import pytest

from src import mobile_app as ma
from src.core.settings import Settings

SECRET = pyotp.random_base32()


def tr(i, notes, pnl, status="CLOSED", underlying="SPY", symbol="SPY261222P00590000", entry=1.5, exit_=2.0, **kw):
    return {"id": i, "notes": notes, "realized_pnl": pnl, "status": status, "underlying": underlying,
            "symbol": symbol, "qty": 2, "entry_price": entry, "exit_price": exit_ if status == "CLOSED" else None,
            "direction": "bear", "trade_date": "2026-12-22", "opened_at": "2026-12-22T15:05:00+00:00",
            "closed_at": "2026-12-22T17:35:00+00:00" if status == "CLOSED" else None,
            "exit_reason": "TARGET_VWAP" if status == "CLOSED" else None, "underlying_stop": 591.2,
            "underlying_target": 588.0, "signal_score": 4, **kw}


TRADES = [tr(1, "vp_sweep|side=short|stop=591.2|level=pVAH 590.5", 100.0),
          tr(2, "top20|book=base|kind=credit|short=AAPL261226P00240000|or_hi=1|or_lo=0", None, status="OPEN",
             underlying="AAPL", symbol="AAPL261226P00235000", entry=-1.2),
          tr(3, "cspread|long=SPY261222C00600000|short_k=598", -80.0, symbol="SPY261222C00598000", entry=0.4, exit_=0.8),
          tr(4, "imported|manual", 999.0),
          tr(5, "vp_sweep|side=long", -500.0, trade_date="2026-12-18")]


def test_auth_codes_cookie_and_lockout():
    now = [1_800_000_000.0]
    a = ma.Auth(SECRET, clock=lambda: now[0])
    good = pyotp.TOTP(SECRET).at(now[0])
    assert a.code_ok(good) == (True, "")
    tok = a.token()
    assert a.valid(tok) and not a.valid(tok[:-1] + ("0" if tok[-1] != "0" else "1")) and not a.valid(None)
    now[0] += ma.SESSION_DAYS * 86400 + 1
    assert not a.valid(tok)                                             # expired
    for _ in range(ma.MAX_FAILED):
        assert a.code_ok("000000")[0] is False
    assert "Too many" in a.code_ok(pyotp.TOTP(SECRET).at(now[0]))[1]   # locked even for a good code


def test_build_counts_only_sleeve_trades_since_the_start():
    out = ma.build(TRADES, Settings(sleeve_start="2026-12-21"), date(2026, 12, 22))
    assert [t["id"] for t in out["trades"]] == [2, 3, 1]                # open first, then newest closed
    vps = next(s for s in out["strategies"] if s["key"] == "vps")
    assert vps["pnl"] == 100.0 and vps["trades"] == 1 and vps["return_pct"] == 1.0
    assert out["total"]["pnl"] == 20.0 and out["total"]["open"] == 1 and out["capital"] == 10_000


def det(v):
    return {x["label"]: x["value"] for x in v["details"] if "label" in x}


def test_trade_details_are_plain_words_in_sections():
    v = ma.trade_view(TRADES[0])
    d = det(v)
    assert [x["section"] for x in v["details"] if "section" in x] == ["Trade", "Prices", "Result", "Timing", "Setup"]
    assert v["headline"] == "SPY put" and d["Contract"] == "SPY 590 put · Dec 22" and d["Contracts"] == "2"
    assert d["Entry price"] == "$1.50  ($300.00 paid)" and d["Exit price"] == "$2.00  ($400.00 received)"
    assert d["Profit / loss"] == "+$100.00" and d["Return on risk"] == "+33%" and d["Max loss"].startswith("$300.00")
    assert d["Why it closed"] == "Reached the VWAP target" and d["Held for"] == "2 h 30 min"
    assert d["Opened"].startswith("Tue Dec 22, 10:05 AM") and d["Setup"] == "Swept pVAH 590.5 and reclaimed it"
    assert d["SPY stop"] == "$591.20" and d["Expiry"] == "Tue Dec 22"
    s = det(ma.trade_view(TRADES[2]))
    assert s["Credit received"].startswith("$0.40 per spread") and s["Profit / loss"] == "-$80.00"


def test_open_trades_show_live_prices_and_unrealized_pnl():
    live = {"options": {"AAPL261226P00235000": (0.30, 0.34), "AAPL261226P00240000": (1.00, 1.10)},
            "stocks": {"AAPL": 251.5}}
    v = ma.trade_view(TRADES[1], live)
    d = det(v)
    # credit put spread: entry -1.20 (credit); value now long 0.32 - short 1.05 = -0.73 -> +0.47 x 2 x 100
    assert v["pnl"] is None and v["upnl"] == 94.0 and d["Profit / loss now"] == "+$94.00"
    assert d["Entry (credit)"].startswith("$1.20 per spread") and d["Value now"].startswith("$0.73 credit")
    assert d["AAPL now"] == "$251.50"
    one = dict(TRADES[0], status="OPEN", realized_pnl=None, exit_price=None, closed_at=None, exit_reason=None)
    d1 = det(ma.trade_view(one, {"options": {"SPY261222P00590000": (1.70, 1.80)}}))
    assert d1["Price now"].startswith("$1.75") and d1["Profit / loss now"] == "+$50.00"
    assert det(ma.trade_view(one))["Profit / loss now"] == "no live price yet"


def test_history_is_the_bot_trades_before_the_start_in_dollars():
    out = ma.build(TRADES, Settings(sleeve_start="2026-12-21"), date(2026, 12, 22))
    h = out["history"]
    assert [t["id"] for t in h["trades"]] == [5]                         # imported row left out
    assert h["total"]["pnl"] == -500.0 and h["total"]["return_pct"] is None and h["capital"] is None
    assert [p["v"] for p in h["total"]["curve"]] == [0.0, -500.0]
    assert h["strategies"][0]["key"] == "vps" and h["strategies"][0]["pnl"] == -500.0


def test_icons_are_valid_pngs():
    p = ma.icon(64)
    assert p.startswith(b"\x89PNG\r\n\x1a\n") and b"IHDR" in p and b"IEND" in p
    assert ma.manifest()["display"] == "standalone"


class FakeData:
    def payload(self):
        return ma.build(TRADES, Settings(sleeve_start="2026-12-21"), date(2026, 12, 22))


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ma.make_handler(ma.Auth(SECRET), FakeData()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def get(url, cookie=None):
    req = urllib.request.Request(url, headers={"Cookie": cookie} if cookie else {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def test_server_login_then_data(server):
    code, body, _ = get(server + "/")
    assert code == 200 and b"Google Authenticator" in body and b"Edge Lab" in body
    assert get(server + "/api/data")[0] == 401
    bad = urllib.request.Request(server + "/login", data=b"code=000000", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(bad)
    assert e.value.code == 401
    ok = urllib.request.Request(server + "/login", data=f"code={pyotp.TOTP(SECRET).now()}".encode(), method="POST")
    with urllib.request.urlopen(ok) as r:
        cookie = r.headers["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in r.headers["Set-Cookie"]
    code, body, _ = get(server + "/api/data", cookie)
    data = json.loads(body)
    assert code == 200 and data["app"] == "Edge Lab" and len(data["strategies"]) == 6
    code, body, _ = get(server + "/", cookie)
    assert b'id="app"' in body
    assert get(server + "/manifest.webmanifest")[0] == 200 and get(server + "/apple-touch-icon.png")[0] == 200
    assert get(server + "/nope")[0] == 404


def test_curve_starts_at_capital_and_steps_by_closed_trades():
    out = ma.build(TRADES, Settings(sleeve_start="2026-12-21"), date(2026, 12, 22), {"2": "x"})
    assert [p["v"] for p in out["total"]["curve"]] == [60_000, 60_100, 60_020]       # one point per closed trade
    vps = next(s for s in out["strategies"] if s["key"] == "vps")
    assert [p["v"] for p in vps["curve"]] == [10_000, 10_100]
    assert next(t for t in out["trades"] if t["id"] == 2)["close_pending"] is True
    assert next(t for t in out["trades"] if t["id"] == 1)["close_pending"] is False


class CloseData(FakeData):
    def __init__(self):
        self.asked = []

    def request_close(self, tid):
        self.asked.append(tid)
        return (tid == 2), ("Close requested." if tid == 2 else "This trade is not open any more.")


def test_close_endpoint_needs_login_and_the_app_header(server_close):
    base, data = server_close
    req = lambda body, headers: urllib.request.Request(base + "/api/close", data=body, method="POST", headers=headers)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req(b'{"id": 2}', {"X-Requested-With": "edge-lab"}))
    assert e.value.code == 401 and not data.asked                          # no cookie
    cookie = f"{ma.COOKIE}={ma.Auth(SECRET).token()}"
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req(b'{"id": 2}', {"Cookie": cookie}))
    assert e.value.code == 401 and not data.asked                          # no app header (cross-site form)
    with urllib.request.urlopen(req(b'{"id": 2}', {"Cookie": cookie, "X-Requested-With": "edge-lab"})) as r:
        assert json.loads(r.read())["ok"] is True
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req(b'{"id": 1}', {"Cookie": cookie, "X-Requested-With": "edge-lab"}))
    assert e.value.code == 409 and data.asked == [2, 1]


@pytest.fixture
def server_close():
    data = CloseData()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ma.make_handler(ma.Auth(SECRET), data))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", data
    srv.shutdown()


def test_request_close_writes_control_json_only_for_open_trades():
    class Store:
        def __init__(self):
            self.objs = {"control.json": {"reserve_capital": 40000.0}}

        def read_json(self, name, default=None):
            return self.objs.get(name, default)

        def update_json(self, name, mutate, default=None, retries=5):
            self.objs[name] = mutate(self.objs.get(name, default))

    d = ma.Data.__new__(ma.Data)
    d.store, d.lock, d.at, d.cache = Store(), threading.Lock(), 0.0, None
    d._load = lambda: ma.build(TRADES, Settings(sleeve_start="2026-12-21"), date(2026, 12, 22))
    assert d.request_close(1)[0] is False and "close_requests" not in d.store.objs["control.json"]
    ok, msg = d.request_close(2)
    assert ok and "next check" in msg
    c = d.store.objs["control.json"]
    assert list(c["close_requests"]) == ["2"] and c["reserve_capital"] == 40000.0
