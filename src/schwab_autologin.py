"""Schwab auto-login (`python -m src.schwab_autologin`, Cloud Run job ai-trading-schwab-login, daily 07:00 ET).

Schwab refresh tokens die 7 days after a browser login and cannot be extended through the API. This job does that
browser login itself when the saved token has less than RENEW_DAYS left:

  1. headless Chromium (Playwright) opens the OAuth authorize URL and signs in with SCHWAB_LOGIN_ID /
     SCHWAB_PASSWORD; the second step is a Symantec VIP security-token code generated from SCHWAB_TOTP_SECRET
     (deploy/schwab_vip_setup.sh registers that token once; Schwab's text/app codes cannot be automated)
  2. the consent pages (terms, accounts, Done) are clicked through
  3. Schwab's redirect to SCHWAB_REDIRECT_URI is intercepted in the browser (it never reaches the dashboard),
     the ~30 s code is exchanged for a refresh token, saved to secrets/schwab_token.json, and tested with a quote
  4. an email says it worked, or why not (the manual dashboard login still works as the fallback)

The three secrets come from Google Secret Manager as env vars (gcloud run jobs deploy --set-secrets); never logged.
One login attempt per run and no job retries: repeated failed logins can lock the Schwab account.

Laptop mode (`python -m src.schwab_autologin --laptop`, Windows Task Scheduler via deploy/windows/): Schwab's Akamai
blocks headless Chromium from GCP, so the same login runs in the user's real Google Chrome, in a visible window, with
its own Chrome profile (no user-agent or automation-flag changes). Credentials come from env, else Secret Manager
through the user's own gcloud login; whatever is missing (password, VIP secret, or Schwab showing a text/call code
page) the user finishes by hand in that window, and the script only waits for the redirect. The token is saved to
the bucket with the user's gcloud application-default login.
Read-only toward the broker: it only logs in to Schwab market data; it places no orders.
"""
from __future__ import annotations

import html
import logging
import os
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import pyotp

from .core.settings import env

log = logging.getLogger(__name__)
RENEW_DAYS = 1.5              # renew when less than this is left (daily runs: ~once a week, retried next day)
STEP_TIMEOUT_MS = 30_000
MAX_CONSENT_STEPS = 8
CONTINUE_WORDS = ("Accept", "Allow", "Continue", "Agree", "Done", "Submit", "Next", "Confirm")


@dataclass
class LoginResult:
    redirect_url: Optional[str] = None
    steps: list[str] = field(default_factory=list)
    screenshot: Optional[bytes] = None
    error: Optional[str] = None


LAPTOP_RENEW_DAYS = 2.5      # laptop may be off some days: start trying earlier
LAPTOP_WAIT_MIN = 10         # how long the window waits for the user to finish by hand


def due(days_left: Optional[float], force: bool = False, renew_days: float = RENEW_DAYS) -> bool:
    """Log in when forced, when the token age is unknown, or when less than renew_days remain."""
    return force or days_left is None or days_left < renew_days


def is_redirect(url: str, redirect_uri: str) -> bool:
    """The browser request that carries the code back to our redirect URI."""
    a, b = urllib.parse.urlparse(url), urllib.parse.urlparse(redirect_uri)
    return (a.scheme, a.netloc) == (b.scheme, b.netloc) and "code=" in (a.query or "")


def totp_code(secret: str, at: Optional[float] = None) -> str:
    """Symantec VIP tokens are standard 6-digit, 30-second TOTP (SHA-1)."""
    return pyotp.TOTP(secret).at(at if at is not None else time.time())


def fresh_code(secret: str, min_seconds_left: int = 8, sleep=time.sleep, clock=time.time) -> str:
    """A code with enough life left to be typed and submitted."""
    left = 30 - int(clock()) % 30
    if left < min_seconds_left:
        sleep(left + 1)
    return totp_code(secret, clock())


# ------------------------------------------------------------------------------------------------ browser
def browser_login(auth_url: str, redirect_uri: str, login_id: str, password: str, totp_secret: str,
                  headless: bool = True) -> LoginResult:
    """Drive Schwab's OAuth pages; returns the intercepted redirect URL (with ?code=) or the error + a screenshot.
    Selectors are matched loosely (labels, placeholders, ids seen on Schwab's login pages) because Schwab changes
    its pages; a failure saves a screenshot for the email."""
    from playwright.sync_api import TimeoutError as PWTimeout, sync_playwright

    res = LoginResult()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless, args=["--disable-blink-features=AutomationControlled"])
        ctx = browser.new_context(
            viewport={"width": 1280, "height": 900}, locale="en-US", timezone_id="America/New_York",
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/131.0.0.0 Safari/537.36")

        def catch(route, request):
            if is_redirect(request.url, redirect_uri) and res.redirect_url is None:
                res.redirect_url = request.url
                res.steps.append("redirect captured")
            route.fulfill(status=200, body="Schwab login captured by the bot. You can close this page.")

        host = urllib.parse.urlparse(redirect_uri)
        ctx.route(f"{host.scheme}://{host.netloc}/**", catch)
        page = ctx.new_page()
        page.set_default_timeout(STEP_TIMEOUT_MS)
        try:
            page.goto(auth_url, wait_until="domcontentloaded")
            res.steps.append("authorize page")
            _sign_in(page, login_id, password, res)
            _second_step(page, totp_secret, res)
            _consent(page, res)
            if not res.redirect_url:
                raise RuntimeError("no redirect back from Schwab after the consent pages")
        except (PWTimeout, RuntimeError) as exc:
            res.error = f"{type(exc).__name__}: {str(exc)[:300]} (after: {', '.join(res.steps) or 'start'})"
            try:
                res.screenshot = page.screenshot(full_page=True)
            except Exception:  # noqa: BLE001
                pass
        finally:
            browser.close()
    return res


def _frames(page):
    """The page and its iframes (Schwab's login form has lived in an iframe before)."""
    return [page.main_frame, *[f for f in page.frames if f is not page.main_frame]]


def _first_visible(page, selectors: list[str], wait_ms: int = STEP_TIMEOUT_MS):
    deadline = time.time() + wait_ms / 1000
    while time.time() < deadline:
        for fr in _frames(page):
            for sel in selectors:
                try:
                    loc = fr.locator(sel).first
                    if loc.count() and loc.is_visible():
                        return loc
                except Exception:  # noqa: BLE001 - detached frame, bad selector for this page
                    continue
        page.wait_for_timeout(500)
    return None


LOGIN_ID_SEL = ["#loginIdInput", "input[name='loginId']", "input[placeholder*='Login ID' i]",
                "input[aria-label*='Login ID' i]", "input[autocomplete='username']"]
PASSWORD_SEL = ["#passwordInput", "input[name='password']", "input[type='password']"]
LOGIN_BTN_SEL = ["#btnLogin", "button[type='submit']", "button:has-text('Log in')", "button:has-text('Log In')"]
TOKEN_CHOICE_SEL = ["text=/Symantec/i", "text=/security token/i", "text=/VIP/i"]
CODE_SEL = ["input[autocomplete='one-time-code']", "#securityCode", "#otp", "input[name*='code' i]",
            "input[id*='code' i]", "input[placeholder*='code' i]", "input[type='tel']"]


def _sign_in(page, login_id: str, password: str, res: LoginResult) -> None:
    user = _first_visible(page, LOGIN_ID_SEL)
    if user is None:
        raise RuntimeError("login form not found")
    user.fill(login_id)
    pw = _first_visible(page, PASSWORD_SEL, 5_000)
    if pw is None:
        raise RuntimeError("password field not found")
    pw.fill(password)
    btn = _first_visible(page, LOGIN_BTN_SEL, 5_000)
    (btn.click() if btn is not None else pw.press("Enter"))
    res.steps.append("credentials sent")
    page.wait_for_timeout(4_000)


def _second_step(page, totp_secret: str, res: LoginResult) -> None:
    """Security-token code page: pick the security-token method if Schwab offers a choice, then enter the code.
    Skipped when Schwab goes straight to the consent pages (trusted device)."""
    if res.redirect_url:
        return
    if _first_visible(page, ["text=/incorrect|invalid|locked|try again/i"], 1_000) is not None:
        raise RuntimeError("Schwab rejected the login ID or password (not retried: avoid an account lock)")
    choice = _first_visible(page, TOKEN_CHOICE_SEL, 6_000)
    if choice is not None:
        choice.click()
        res.steps.append("security token chosen")
        page.wait_for_timeout(1_500)
    box = _first_visible(page, CODE_SEL, 8_000)
    if box is None:
        if _first_visible(page, ["text=/text me|call me|send code|mobile app/i"], 1_000) is not None:
            raise RuntimeError("Schwab offered only text/call/app verification: register the VIP token "
                               "(deploy/schwab_vip_setup.sh)")
        res.steps.append("no code page")
        return
    box.fill(fresh_code(totp_secret))
    trust = _first_visible(page, ["text=/trust this device|remember this device/i"], 1_000)
    if trust is not None:
        try:
            trust.check()
        except Exception:  # noqa: BLE001 - a label, not a checkbox
            trust.click()
    btn = _first_visible(page, ["button[type='submit']", "button:has-text('Continue')", "button:has-text('Verify')",
                                "button:has-text('Submit')"], 3_000)
    (btn.click() if btn is not None else box.press("Enter"))
    res.steps.append("security code sent")
    page.wait_for_timeout(4_000)


def _consent(page, res: LoginResult) -> None:
    """Terms checkbox, account selection, Continue / Accept / Done until the redirect is captured."""
    for _ in range(MAX_CONSENT_STEPS):
        if res.redirect_url:
            return
        for fr in _frames(page):
            try:
                for cb in fr.locator("input[type='checkbox']:visible").all():
                    if not cb.is_checked():
                        cb.check()
            except Exception:  # noqa: BLE001
                continue
        clicked = False
        for word in CONTINUE_WORDS:
            btn = _first_visible(page, [f"button:has-text('{word}')", f"input[type='submit'][value*='{word}' i]"],
                                 500)
            if btn is not None and btn.is_enabled():
                btn.click()
                res.steps.append(f"clicked {word}")
                clicked = True
                break
        page.wait_for_timeout(3_000 if clicked else 2_000)


# ------------------------------------------------------------------------------------------------ laptop
def chrome_profile_dir() -> str:
    base = os.getenv("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "ict-bot", "schwab-chrome")


def laptop_login(auth_url: str, redirect_uri: str, login_id: Optional[str], password: Optional[str],
                 totp_secret: Optional[str], wait_min: float = LAPTOP_WAIT_MIN) -> LoginResult:
    """Real Chrome, visible, own persistent profile (keeps "trust this device"). Fills what it knows; the user
    does the rest by hand. Never clicks on a page the user may be typing in."""
    from playwright.sync_api import TimeoutError as PWTimeout, sync_playwright

    res = LoginResult()
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(chrome_profile_dir(), channel="chrome", headless=False,
                                                    no_viewport=True)

        def catch(route, request):
            if is_redirect(request.url, redirect_uri) and res.redirect_url is None:
                res.redirect_url = request.url
                res.steps.append("redirect captured")
            route.fulfill(status=200, content_type="text/html",
                          body="<h2>Schwab login captured by the bot.</h2><p>This window closes by itself.</p>")

        host = urllib.parse.urlparse(redirect_uri)
        ctx.route(f"{host.scheme}://{host.netloc}/**", catch)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.set_default_timeout(STEP_TIMEOUT_MS)
        try:
            page.goto(auth_url, wait_until="domcontentloaded")
            res.steps.append("authorize page")
            auto = bool(login_id and password)
            if auto and _first_visible(page, LOGIN_ID_SEL, 15_000) is not None:
                _sign_in(page, login_id, password, res)
                if totp_secret:
                    try:
                        _second_step(page, totp_secret, res)
                        _consent(page, res)
                    except RuntimeError as exc:
                        if "rejected" in str(exc):
                            raise
                        res.steps.append("security token not offered")  # the user finishes by hand
                elif _first_visible(page, ["text=/incorrect|invalid|locked|try again/i"], 1_000) is not None:
                    raise RuntimeError("Schwab rejected the login ID or password (not retried: avoid an account lock)")
            if not res.redirect_url:
                res.steps.append("waiting for you to finish in the Chrome window")
                log.info("Finish the Schwab login in the Chrome window (up to %s min)", wait_min)
                deadline = time.time() + wait_min * 60
                while not res.redirect_url and time.time() < deadline:
                    if not ctx.pages:
                        raise RuntimeError("the Chrome window was closed before the login finished")
                    ctx.pages[0].wait_for_timeout(1_000)
            if not res.redirect_url:
                raise RuntimeError(f"no redirect back from Schwab within {wait_min} min")
            page.wait_for_timeout(1_500)
        except (PWTimeout, RuntimeError) as exc:
            res.error = f"{type(exc).__name__}: {str(exc)[:300]} (after: {', '.join(res.steps) or 'start'})"
            try:
                res.screenshot = page.screenshot(full_page=True)
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                ctx.close()
            except Exception:  # noqa: BLE001
                pass
    return res


GCLOUD_SECRETS = {"SCHWAB_LOGIN_ID": "schwab-login-id", "SCHWAB_PASSWORD": "schwab-password",
                  "SCHWAB_TOTP_SECRET": "schwab-totp-secret"}


def load_env_yaml(path: str) -> list[str]:
    """Flat `KEY: "value"` lines of the deploy env.yaml into os.environ (existing env wins). Returns keys set."""
    if not os.path.exists(path):
        return []
    done = []
    with open(path, encoding="utf-8-sig") as f:  # PowerShell 5 writes a BOM
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            if k and not os.getenv(k):
                os.environ[k] = v
                done.append(k)
    return done


def gcloud_secret(name: str, project: str, runner=None) -> Optional[str]:
    """Secret Manager value via the user's gcloud login; None if absent or not allowed. Never logged."""
    import shutil
    import subprocess

    exe = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if runner is None and not exe:
        return None
    run_ = runner or (lambda args: subprocess.run(args, capture_output=True, text=True, timeout=60))
    try:
        out = run_([exe or "gcloud", "secrets", "versions", "access", "latest", f"--secret={name}",
                    f"--project={project}"])
    except Exception:  # noqa: BLE001
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def load_laptop_secrets(project: str, runner=None) -> list[str]:
    """Fill the three login secrets from Secret Manager when not already set. Returns names found."""
    found = []
    for key, name in GCLOUD_SECRETS.items():
        if env(key):
            found.append(key)
            continue
        val = gcloud_secret(name, project, runner)
        if val:
            os.environ[key] = val
            found.append(key)
    return found


# ------------------------------------------------------------------------------------------------ job
def run(store, notifier, force: bool = False, login: Optional[Callable[..., LoginResult]] = None,
        check: Optional[Callable] = None, laptop: bool = False) -> dict:
    from .data.schwab import SchwabClient, SchwabTokenStore

    login = login or (laptop_login if laptop else browser_login)
    tokens = SchwabTokenStore(store)
    days_left = tokens.days_left()
    if not due(days_left, force, LAPTOP_RENEW_DAYS if laptop else RENEW_DAYS):
        return {"action": "skip", "days_left": round(days_left, 2)}
    needed = ("SCHWAB_CLIENT_ID", "SCHWAB_CLIENT_SECRET") if laptop else (
        "SCHWAB_LOGIN_ID", "SCHWAB_PASSWORD", "SCHWAB_TOTP_SECRET", "SCHWAB_CLIENT_ID", "SCHWAB_CLIENT_SECRET")
    missing = [k for k in needed if not env(k)]
    if missing:
        msg = f"missing settings: {', '.join(missing)}"
        notifier.send("⚠️ Schwab auto-login not set up", f"<p>{html.escape(msg)}</p>{_manual(days_left)}",
                      dedupe_key=f"schwab-autologin:{datetime.now(timezone.utc):%Y-%m-%d}")
        return {"action": "failed", "error": msg}
    res = login(tokens.auth_url(), tokens.redirect_uri, env("SCHWAB_LOGIN_ID"), env("SCHWAB_PASSWORD"),
                env("SCHWAB_TOTP_SECRET"))
    if res.redirect_url:
        try:
            tokens.exchange_redirect(res.redirect_url)
            (check or (lambda: SchwabClient(tokens).quotes(["SPY"])))()
        except Exception as exc:  # noqa: BLE001
            res.error = f"code exchange / check failed: {exc}"[:300]
    if res.error or not res.redirect_url:
        shot = ""
        if res.screenshot:
            name = f"diag/schwab_login_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.png"
            try:
                store.put_bytes(name, res.screenshot, "image/png")
                shot = f"<p>Screenshot of the page it stopped on: bucket object <code>{name}</code></p>"
            except Exception:  # noqa: BLE001
                pass
        notifier.send("⚠️ Schwab auto-login failed" + (" (laptop)" if laptop else ""),
                      f"<p>{html.escape(res.error or 'no redirect')}</p><p>Steps: {html.escape(', '.join(res.steps))}"
                      f"</p>{shot}{_manual(days_left, laptop)}")
        return {"action": "failed", "error": res.error, "steps": res.steps}
    left = tokens.days_left()
    where = "on your laptop" if laptop else "by the bot"
    notifier.send(f"✅ Schwab login renewed {where}",
                  f"<p>New Schwab login saved; it is good for {left:.1f} days. The bot renews it again before then.</p>")
    return {"action": "renewed", "days_left": round(left, 2), "steps": res.steps}


def _manual(days_left: Optional[float], laptop: bool = False) -> str:
    left = "unknown time" if days_left is None else f"{days_left:.1f} days"
    nxt = "the laptop's next daily try" if laptop else "the next daily try (07:00 ET)"
    return (f"<p>The current login has {left} left. Renew it by hand on the dashboard (Schwab connection) "
            f"if {nxt} does not fix it.</p>")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .alerts.notifier import Notifier
    from .core.store import Store

    argv = sys.argv[1:] if argv is None else argv
    laptop = "--laptop" in argv
    if laptop:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        load_env_yaml(os.path.join(root, "env.yaml"))
        found = load_laptop_secrets(os.getenv("PROJECT", "ai-trading-bot-507921"))
        log.info("laptop mode; login secrets available: %s", ", ".join(found) or "none (you log in by hand)")
    out = run(Store.from_env(), Notifier.from_env(), force="--force" in argv, laptop=laptop)
    print(out)
    return 0 if out["action"] != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
