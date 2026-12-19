"""Schwab auto-login job (src/schwab_autologin.py): when it logs in, what it saves, what it emails. No browser."""
from datetime import datetime, timedelta, timezone

import pyotp
import pytest

from src import schwab_autologin as al
from src.data import schwab


class Store:
    def __init__(self, token=None):
        self.objs = {schwab.TOKEN_KEY: token} if token else {}

    def read_json(self, name, default=None):
        return self.objs.get(name, default)

    def update_json(self, name, mutate, default=None, retries=5):
        self.objs[name] = mutate(self.objs.get(name, default))

    def put_bytes(self, name, data, content_type="application/octet-stream"):
        self.objs[name] = data


class Notifier:
    def __init__(self):
        self.sent = []

    def send(self, subject, body, dedupe_key=None):
        self.sent.append((subject, body))
        return True


def issued(days_ago):
    return {"refresh_token": "old", "issued_at": (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()}


@pytest.fixture(autouse=True)
def creds(monkeypatch):
    for k, v in {"SCHWAB_LOGIN_ID": "me", "SCHWAB_PASSWORD": "pw", "SCHWAB_TOTP_SECRET": pyotp.random_base32(),
                 "SCHWAB_CLIENT_ID": "cid", "SCHWAB_CLIENT_SECRET": "cs",
                 "SCHWAB_REDIRECT_URI": "https://dash.example.run.app/"}.items():
        monkeypatch.setenv(k, v)


def test_due_only_when_close_to_expiry():
    assert not al.due(3.0) and not al.due(1.6)
    assert al.due(1.4) and al.due(None) and al.due(5.0, force=True)


def test_redirect_match_needs_our_host_and_a_code():
    uri = "https://dash.example.run.app/"
    assert al.is_redirect("https://dash.example.run.app/?code=AB%40C&session=x", uri)
    assert not al.is_redirect("https://dash.example.run.app/", uri)
    assert not al.is_redirect("https://sws-gateway.schwab.com/?code=x", uri)


def test_totp_and_fresh_code_waits_out_a_dying_code():
    secret = pyotp.random_base32()
    assert al.totp_code(secret, 59) == pyotp.TOTP(secret).at(59)
    slept = []
    now = [58.0]
    code = al.fresh_code(secret, sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)),
                         clock=lambda: now[0])
    assert slept == [3] and code == pyotp.TOTP(secret).at(61)


def test_skips_while_the_token_is_fresh():
    calls = []
    out = al.run(Store(issued(2)), Notifier(), login=lambda *a: calls.append(a))
    assert out["action"] == "skip" and not calls


def test_renews_saves_token_and_emails(monkeypatch):
    store, note = Store(issued(6)), Notifier()
    monkeypatch.setattr(schwab.SchwabTokenStore, "exchange_redirect",
                        lambda self, url, key=schwab.TOKEN_KEY: self.store.update_json(
                            key, lambda _: {"refresh_token": "new",
                                            "issued_at": datetime.now(timezone.utc).isoformat()}))
    seen = {}

    def login(url, redirect, user, pw, totp):
        seen.update(url=url, redirect=redirect, user=user)
        return al.LoginResult(redirect_url=redirect + "?code=abc", steps=["redirect captured"])

    out = al.run(store, note, login=login, check=lambda: None)
    assert out["action"] == "renewed" and out["days_left"] > 6.9
    assert store.objs[schwab.TOKEN_KEY]["refresh_token"] == "new"
    assert seen["redirect"] == "https://dash.example.run.app/" and "client_id=cid" in seen["url"]
    assert note.sent[0][0].startswith("✅")


def test_failure_keeps_old_token_saves_screenshot_and_emails():
    store, note = Store(issued(6)), Notifier()
    out = al.run(store, note, login=lambda *a: al.LoginResult(error="RuntimeError: login form not found",
                                                              steps=["authorize page"], screenshot=b"png"))
    assert out["action"] == "failed"
    assert store.objs[schwab.TOKEN_KEY]["refresh_token"] == "old"
    assert any(k.startswith("diag/schwab_login_") for k in store.objs)
    subject, body = note.sent[0]
    assert "failed" in subject and "login form not found" in body and "dashboard" in body


def test_bad_code_exchange_is_a_failure(monkeypatch):
    def boom(self, url, key=schwab.TOKEN_KEY):
        raise schwab.SchwabAuthError("Token exchange failed (400)")
    monkeypatch.setattr(schwab.SchwabTokenStore, "exchange_redirect", boom)
    note = Notifier()
    out = al.run(Store(issued(6)), note, login=lambda *a: al.LoginResult(redirect_url="https://x/?code=1"))
    assert out["action"] == "failed" and "exchange" in out["error"]


def test_missing_secrets_email_instead_of_trying(monkeypatch):
    monkeypatch.delenv("SCHWAB_TOTP_SECRET")
    note, calls = Notifier(), []
    out = al.run(Store(issued(6.5)), note, login=lambda *a: calls.append(a))
    assert out["action"] == "failed" and "SCHWAB_TOTP_SECRET" in out["error"] and not calls
    assert "not set up" in note.sent[0][0]


# ------------------------------------------------------------------ laptop mode (Windows, real Chrome)
def test_laptop_mode_needs_only_the_app_keys_and_renews_earlier(monkeypatch):
    for k in ("SCHWAB_LOGIN_ID", "SCHWAB_PASSWORD", "SCHWAB_TOTP_SECRET"):
        monkeypatch.delenv(k)
    monkeypatch.setattr(schwab.SchwabTokenStore, "exchange_redirect",
                        lambda self, url, key=schwab.TOKEN_KEY: self.store.update_json(
                            key, lambda _: {"refresh_token": "new",
                                            "issued_at": datetime.now(timezone.utc).isoformat()}))
    seen = []

    def login(url, redirect, user, pw, totp):
        seen.append((user, pw, totp))
        return al.LoginResult(redirect_url=redirect + "?code=abc")

    assert al.run(Store(issued(4.4)), Notifier(), login=login, laptop=True)["action"] == "skip"   # 2.6 d left
    note = Notifier()
    out = al.run(Store(issued(5)), note, login=login, check=lambda: None, laptop=True)            # 2.0 d left
    assert out["action"] == "renewed" and seen == [(None, None, None)]
    assert "laptop" in note.sent[0][0]


def test_laptop_failure_email_says_laptop():
    note = Notifier()
    out = al.run(Store(issued(6)), note, laptop=True,
                 login=lambda *a: al.LoginResult(error="RuntimeError: no redirect back from Schwab within 10 min"))
    assert out["action"] == "failed" and "(laptop)" in note.sent[0][0] and "laptop's next" in note.sent[0][1]


def test_env_yaml_loader_strips_quotes_and_bom_and_keeps_existing(tmp_path, monkeypatch):
    f = tmp_path / "env.yaml"
    f.write_bytes('\ufeffGCS_BUCKET_NAME: "bkt"\n# note\nSCHWAB_CLIENT_ID: "x:y"\nALERT_EMAIL_TO: \'me@x\'\n'
                  .encode("utf-8"))
    monkeypatch.setenv("SCHWAB_CLIENT_ID", "kept")
    monkeypatch.delenv("GCS_BUCKET_NAME", raising=False)
    monkeypatch.delenv("ALERT_EMAIL_TO", raising=False)
    assert sorted(al.load_env_yaml(str(f))) == ["ALERT_EMAIL_TO", "GCS_BUCKET_NAME"]
    import os
    assert os.environ["GCS_BUCKET_NAME"] == "bkt" and os.environ["ALERT_EMAIL_TO"] == "me@x"
    assert os.environ["SCHWAB_CLIENT_ID"] == "kept"
    assert al.load_env_yaml(str(tmp_path / "missing.yaml")) == []


def test_laptop_secrets_from_gcloud_fill_only_what_is_missing(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("SCHWAB_PASSWORD")
    monkeypatch.delenv("SCHWAB_TOTP_SECRET")
    asked = []

    def runner(args):
        name = [a for a in args if a.startswith("--secret=")][0][9:]
        asked.append(name)
        return SimpleNamespace(returncode=0, stdout="pw2\n") if name == "schwab-password" else \
            SimpleNamespace(returncode=1, stdout="")

    found = al.load_laptop_secrets("proj", runner=runner)
    assert asked == ["schwab-password", "schwab-totp-secret"]       # login id already set: not fetched
    assert found == ["SCHWAB_LOGIN_ID", "SCHWAB_PASSWORD"]
    import os
    assert os.environ["SCHWAB_PASSWORD"] == "pw2" and not os.getenv("SCHWAB_TOTP_SECRET")
