"""Offline tests for Sign in with ChatGPT OAuth and Responses integration."""

from __future__ import annotations

import base64
import hashlib
import http.server
import socket
import threading
import urllib.parse
from types import SimpleNamespace

import httpx
import pytest

from lingcore.config import LLMCfg
from lingcore.errors import ConfigError, LLMStreamError
from lingcore.llm_responses import SIWCResponsesLLMClient
from lingcore.message import Message, ToolCall
from lingcore.siwc import (
    SIWC_PLAN_SCOPE,
    SIWCAuth,
    SIWCCredentialStore,
    SIWCError,
    login_command,
)

_TEST_JWK = {
    "kty": "RSA",
    "kid": "siwc-test-key",
    "use": "sig",
    "alg": "RS256",
    "n": (
        "pLf4cMUIobUhUvZr2RdTGHvCpLU_ad0IO0bLqF9gOC7q2-Bi3PMzpr2FhUBJE0-N"
        "iv_1jBe5-Fyxk_qoMawLU6_W96qIUOg-icuBTDpbAHmioEcJC-ns4M9SyxY6cPEa_"
        "N2Qgmb8tVCTocplpf0V2xnIKDDKDWD4vhzIuDXD8LbStA4Jg5ZGnHzSPTwJ2SZSkEr"
        "D--5e7gNF79aSUqCiE7Kd7ldxTZI-lK9kwUMQjyuwzHgoNYNe6UJgGgRYcAbDk8oT"
        "znQnKrP2xmMdTF9-RjMVehPC0dabfp5Ts1zdCxQGwpxeXtY3hOTynm0nYvekxJElX"
        "VHjMhG3eKnwbMQgpQ"
    ),
    "e": "AQAB",
}
_TEST_ID_TOKEN = (
    "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6InNpd2MtdGVzdC1rZXkifQ."
    "eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSIsImF1ZCI6Im9haWFwcF90ZXN0X2"
    "NsaWVudCIsInN1YiI6InRlc3Qtc3ViamVjdCIsIm5vbmNlIjoidGVzdC1ub25jZSIsImlh"
    "dCI6MTc2MDAwMDAwMCwiZXhwIjo0MTAyNDQ0ODAwLCJlbWFpbCI6InNpd2NAZXhhbXBsZS"
    "50ZXN0In0."
    "eEQLbumZJULXmbmN6MlhujlqQg3taCl_18Rj8vBwTJUMQs9cvPEKU0eyLgEpCa8PrXwLC"
    "q7sIFrZ5dhSHHVcohQBtUzWUhzJL1DwWdkplo78Nxq1Ed62szB7Qmp7v_H9znzf75w9Dl"
    "zPPKFQ1JfJ-xnp8oOCu9JHAedmhtlBpI7LuZ9xsasbjGGBdbiQIhj-8gljSPNdcpGnKST"
    "KNXKhl8kK817y67C7pj-Y0TzvG_Mani5iEiWysm45F3s3iRfzczuvAeUKHSAlpYpHcWrz"
    "3bVi87ayJzk2KoG4J6s2aixM1cJL2X56FLdqGlgihdfyUV9LcMBcQuxA2Se0n4JFMw"
)


def _fake_account(client_id: str = "oaiapp_test_client") -> dict:
    return {
        "client_id": client_id,
        "issuer": "https://auth.openai.com",
        "subject": "subject-" + client_id,
        "email": client_id + "@example.test",
        "ext_agent_host_id": "urn:uuid:fixed-host-id",
        "id_token": "id-token",
        "access_token": "access-token",
        "refresh_token": "refresh-token",
        "token_type": "Bearer",
        "access_token_expires_at": 4_100_000_000,
        "earliest_refresh_at": 0,
        "scopes": [
            "openid",
            "profile",
            "email",
            "offline_access",
            "resource.invoke",
            "chatgpt.tokens.use.direct",
        ],
        "saved_at": 1_800_000_000,
    }


def test_credential_store_persists_separate_accounts_with_private_atomic_file(tmp_path):
    store = SIWCCredentialStore(tmp_path / "siwc")
    host_id = store.ensure_host_id()
    assert host_id.startswith("urn:uuid:")
    assert store.ensure_host_id() == host_id
    store.save_account(_fake_account())
    store.save_account(_fake_account("oaiapp_second"))

    assert store.path.stat().st_mode & 0o777 == 0o600
    assert store.directory.stat().st_mode & 0o777 == 0o700
    assert [item["client_id"] for item in store.list_accounts()] == [
        "oaiapp_test_client",
        "oaiapp_second",
    ]
    store.set_active("oaiapp_second")
    assert store.account()["client_id"] == "oaiapp_second"
    assert store.account("oaiapp_test_client")["email"] == (
        "oaiapp_test_client@example.test"
    )


def test_credential_store_accepts_symlinked_config_root_and_rejects_child_link(
    tmp_path,
):
    from lingcore.errors import ConfigError

    real_config = tmp_path / "real-config"
    real_config.mkdir()
    config_alias = tmp_path / "config"
    config_alias.symlink_to(real_config, target_is_directory=True)
    store = SIWCCredentialStore(config_alias / "lingcore" / "siwc")
    store.ensure_host_id()
    assert store.directory.is_dir()

    unsafe_config = tmp_path / "unsafe-config"
    unsafe_config.mkdir()
    real_state = tmp_path / "outside" / "lingcore"
    real_state.mkdir(parents=True)
    (unsafe_config / "lingcore").symlink_to(real_state, target_is_directory=True)
    unsafe = SIWCCredentialStore(unsafe_config / "lingcore" / "siwc")
    with pytest.raises(ConfigError, match="symlink"):
        unsafe.state()


def test_credential_store_lock_wait_has_a_deadline(tmp_path, monkeypatch):
    import lingcore.siwc as siwc
    from lingcore.paths import ConfinedLockFile

    moments = iter((0.0, 31.0))
    monkeypatch.setattr(siwc.time, "monotonic", lambda: next(moments))
    monkeypatch.setattr(siwc.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(ConfinedLockFile, "try_acquire", lambda _lock: False)
    store = SIWCCredentialStore(tmp_path / "siwc")

    with pytest.raises(SIWCError, match="timed out waiting"):
        store.ensure_host_id()


def test_authorization_url_uses_dynamic_registration_pkce_and_host_id(tmp_path):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    transaction = auth._transaction("http://127.0.0.1:1455/auth/callback")
    url = urllib.parse.urlsplit(
        auth._authorization_url(
            transaction,
            "urn:uuid:stable-host",
            account=None,
            consent=False,
        )
    )
    params = urllib.parse.parse_qs(url.query)
    challenge = (
        base64.urlsafe_b64encode(
            hashlib.sha256(transaction["code_verifier"].encode()).digest()
        )
        .rstrip(b"=")
        .decode()
    )
    assert url.scheme == "https" and url.netloc == "auth.openai.com"
    assert params["client_id"] == ["dynamic_agent_client"]
    assert params["agent_name_hint"] == ["LingCore"]
    assert params["ext_agent_host_id"] == ["urn:uuid:stable-host"]
    assert params["redirect_uri"] == ["http://127.0.0.1:1455/auth/callback"]
    assert params["code_challenge"] == [challenge]
    assert params["code_challenge_method"] == ["S256"]
    assert "chatgpt.tokens.use.direct" in params["scope"][0]
    assert params["resource"] == ["https://api.openai.com/v1"]


def test_reauthorization_reuses_the_issued_client_and_id_token_hint(tmp_path):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    transaction = auth._transaction("http://127.0.0.1:1455/auth/callback")
    url = urllib.parse.urlsplit(
        auth._authorization_url(
            transaction,
            "urn:uuid:stable-host",
            account=_fake_account(),
            consent=True,
        )
    )
    params = urllib.parse.parse_qs(url.query)
    assert params["client_id"] == ["oaiapp_test_client"]
    assert params["id_token_hint"] == ["id-token"]
    assert params["login_hint"] == ["oaiapp_test_client@example.test"]
    assert params["prompt"] == ["consent"]
    assert "agent_name_hint" not in params


def test_consent_login_reuses_the_active_registration(tmp_path, monkeypatch):
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())
    auth = SIWCAuth(store=store)
    requested_url: list[str] = []

    class StubServer:
        server_port = 1455

        def server_close(self) -> None:
            return

    monkeypatch.setattr(
        "lingcore.siwc.http.server.HTTPServer",
        lambda *_args, **_kwargs: StubServer(),
    )

    def receive(url: str, *_args, **_kwargs):
        requested_url.append(url)
        raise RuntimeError("stop after checking the authorization request")

    monkeypatch.setattr(auth, "_receive_callback", receive)
    with pytest.raises(RuntimeError, match="checking"):
        auth.sign_in(consent=True, output=lambda _message: None)

    params = urllib.parse.parse_qs(urllib.parse.urlsplit(requested_url[0]).query)
    assert params["client_id"] == ["oaiapp_test_client"]
    assert params["prompt"] == ["consent"]


def test_consent_login_without_an_active_account_fails_before_registration(tmp_path):
    store = SIWCCredentialStore(tmp_path / "siwc")
    with pytest.raises(SIWCError, match="no SIWC account"):
        SIWCAuth(store=store).sign_in(consent=True)
    assert not store.directory.exists()


def test_id_token_checks_rs256_signature_issuer_audience_expiry_and_nonce(
    tmp_path, monkeypatch
):
    import lingcore.siwc as siwc

    monkeypatch.setattr(siwc.time, "time", lambda: 1_800_000_000)
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    monkeypatch.setattr(auth, "_jwks", lambda refresh=False: [_TEST_JWK])
    claims = auth.verify_id_token(_TEST_ID_TOKEN, "test-nonce", "oaiapp_test_client")
    assert claims["sub"] == "test-subject"
    assert claims["email"] == "siwc@example.test"

    malformed = _TEST_ID_TOKEN[:-1] + ("A" if _TEST_ID_TOKEN[-1] != "A" else "B")
    with pytest.raises(SIWCError, match="signature"):
        auth.verify_id_token(malformed, "test-nonce", "oaiapp_test_client")
    with pytest.raises(SIWCError, match="claims"):
        auth.verify_id_token(_TEST_ID_TOKEN, "wrong-nonce", "oaiapp_test_client")


@pytest.mark.parametrize(
    "claims",
    [
        {"sub": "subject", "iat": True, "exp": 4_102_444_800},
        {"sub": "subject", "iat": 1_800_000_000, "exp": True},
        {
            "sub": "subject",
            "iat": 1_800_000_000,
            "exp": 4_102_444_800,
            "nbf": True,
        },
    ],
)
def test_id_token_rejects_boolean_timestamps(tmp_path, monkeypatch, claims):
    import lingcore.siwc as siwc

    monkeypatch.setattr(siwc.time, "time", lambda: 1_800_000_000)
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    monkeypatch.setattr(auth, "_jwks", lambda refresh=False: [_TEST_JWK])
    monkeypatch.setattr(siwc.jwt, "decode", lambda *_args, **_kwargs: claims)
    with pytest.raises(SIWCError, match="claims|active"):
        auth.verify_id_token(_TEST_ID_TOKEN, None, "oaiapp_test_client")


@pytest.mark.parametrize(
    "configuration",
    [
        {"issuer": "https://auth.openai.com", "jwks_uri": None},
        {
            "issuer": "https://auth.openai.com",
            "jwks_uri": "https://auth.openai.com:444/.well-known/jwks.json",
        },
        {
            "issuer": "https://auth.openai.com",
            "jwks_uri": "https://user@auth.openai.com/.well-known/jwks.json",
        },
        {
            "issuer": "https://auth.openai.com",
            "jwks_uri": "https://auth.openai.com/.well-known/jwks.json",
            "revocation_endpoint": "https://auth.openai.com:444/revoke",
        },
    ],
)
def test_oidc_discovery_rejects_missing_or_unsafe_endpoints(
    tmp_path, monkeypatch, configuration
):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    monkeypatch.setattr(
        auth, "_json_request", lambda *_args, **_kwargs: (configuration, None)
    )
    with pytest.raises(SIWCError, match="endpoint"):
        auth._openid_configuration()


def test_callback_accepts_state_bound_code_and_rejects_duplicate_parameters(tmp_path):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))

    def receive(query: str, *, timeout: float):
        server = http.server.HTTPServer(
            ("127.0.0.1", 0), http.server.BaseHTTPRequestHandler
        )
        redirect_uri = f"http://127.0.0.1:{server.server_port}/auth/callback"
        responses: list[int] = []
        workers: list[threading.Thread] = []

        def browser_open(_url: str) -> bool:
            def request() -> None:
                try:
                    response = httpx.get(
                        redirect_uri + "?" + query,
                        timeout=3,
                    )
                    responses.append(response.status_code)
                except httpx.HTTPError:
                    return

            worker = threading.Thread(target=request, daemon=True)
            workers.append(worker)
            worker.start()
            return True

        try:
            callback = auth._receive_callback(
                "https://auth.openai.com/authorize",
                redirect_uri,
                "expected-state",
                server,
                timeout=timeout,
                browser_open=browser_open,
                output=lambda _message: None,
            )
        except SIWCError as exc:
            callback = exc
        for worker in workers:
            worker.join(timeout=1)
        return callback, responses

    callback, responses = receive(
        "state=expected-state&code=authorization-code", timeout=2
    )
    assert callback == {"state": "expected-state", "code": "authorization-code"}
    assert responses == [200]

    callback, responses = receive(
        "state=expected-state&state=expected-state&code=authorization-code",
        timeout=0.05,
    )
    assert isinstance(callback, SIWCError) and "timed out" in str(callback)
    assert responses == [400]

    callback, responses = receive(
        "state=unexpected-state&code=authorization-code", timeout=0.05
    )
    assert isinstance(callback, SIWCError) and "timed out" in str(callback)
    assert responses == [400]


def test_sign_in_reports_user_declined_plan_consent_without_token_exchange(tmp_path):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    responses: list[int] = []
    workers: list[threading.Thread] = []

    def browser_open(authorize_url: str) -> bool:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(authorize_url).query)

        def request() -> None:
            response = httpx.get(
                params["redirect_uri"][0],
                params={"state": params["state"][0], "error": "access_denied"},
                timeout=3,
            )
            responses.append(response.status_code)

        # The callback server answers only after browser_open returns.
        workers.append(threading.Thread(target=request, daemon=True))
        workers[0].start()
        return True

    with pytest.raises(SIWCError, match="plan permission was declined"):
        auth.sign_in(browser_open=browser_open, output=lambda _message: None)
    workers[0].join(3)
    assert responses == [200]


def test_callback_idle_connection_is_bounded(tmp_path):
    auth = SIWCAuth(store=SIWCCredentialStore(tmp_path / "siwc"))
    server = http.server.HTTPServer(
        ("127.0.0.1", 0), http.server.BaseHTTPRequestHandler
    )
    redirect_uri = f"http://127.0.0.1:{server.server_port}/auth/callback"
    connected = threading.Event()
    sockets: list[socket.socket] = []
    outcome: list[Exception] = []

    def browser_open(_url: str) -> bool:
        connection = socket.create_connection(("127.0.0.1", server.server_port))
        sockets.append(connection)
        connected.set()
        return True

    def receive() -> None:
        try:
            auth._receive_callback(
                "https://auth.openai.com/authorize",
                redirect_uri,
                "expected-state",
                server,
                timeout=0.1,
                browser_open=browser_open,
                output=lambda _message: None,
            )
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=receive, daemon=True)
    try:
        worker.start()
        assert connected.wait(timeout=1)
        worker.join(timeout=6)
        finished = not worker.is_alive()
    finally:
        for connection in sockets:
            connection.close()
        server.server_close()
        worker.join(timeout=1)
    assert finished
    assert len(outcome) == 1 and isinstance(outcome[0], SIWCError)


def test_sign_in_callback_exchange_and_token_rotation_are_offline(
    tmp_path, monkeypatch
):
    store = SIWCCredentialStore(tmp_path / "siwc")
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path == "/api/accounts/oauth/token":
            form = urllib.parse.parse_qs(request.content.decode())
            if form.get("grant_type") == ["authorization_code"]:
                assert form["client_id"] == ["oaiapp_test_client"]
                assert form["resource"] == ["https://api.openai.com/v1"]
                assert form["redirect_uri"][0].startswith("http://127.0.0.1:")
                return httpx.Response(
                    200,
                    json={
                        "access_token": "initial-access",
                        "refresh_token": "initial-refresh",
                        "id_token": _TEST_ID_TOKEN,
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "earliest_refresh_at": 1800000100,
                        "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
                    },
                )
            assert form["grant_type"] == ["refresh_token"]
            assert form["refresh_token"] == ["initial-refresh"]
            assert "scope" not in form
            return httpx.Response(
                200,
                json={
                    "access_token": "rotated-access",
                    "refresh_token": "rotated-refresh",
                    "expires_in": 3600,
                    "scope": "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct",
                },
            )
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.openai.com",
                    "jwks_uri": "https://auth.openai.com/.well-known/jwks.json",
                    "revocation_endpoint": "https://auth.openai.com/revoke",
                },
            )
        if request.url.path == "/.well-known/jwks.json":
            return httpx.Response(200, json={"keys": [_TEST_JWK]})
        if request.url.path == "/v1/models":
            assert request.headers["authorization"] == "Bearer rotated-access"
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "slug": "gpt-listed",
                            "display_name": "Listed",
                            "visibility": "list",
                        },
                        {
                            "slug": "gpt-hidden",
                            "display_name": "Hidden",
                            "visibility": "hidden",
                        },
                    ]
                },
            )
        raise AssertionError(f"unexpected endpoint: {request.url}")

    def factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handle))

    auth = SIWCAuth(store=store, http_client_factory=factory)

    class StubServer:
        server_port = 1455

        def server_close(self) -> None:
            return

    monkeypatch.setattr(
        "lingcore.siwc.http.server.HTTPServer",
        lambda *_args, **_kwargs: StubServer(),
    )
    observed_nonce: dict[str, str] = {}

    def verify_token(raw_token: str, nonce: str, client_id: str) -> dict[str, str]:
        assert raw_token == _TEST_ID_TOKEN
        assert nonce == observed_nonce["nonce"]
        assert client_id == "oaiapp_test_client"
        return {"sub": "test-subject", "email": "siwc@example.test"}

    monkeypatch.setattr(auth, "verify_id_token", verify_token)

    def open_authorize(url: str) -> bool:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        assert params["client_id"] == ["dynamic_agent_client"]
        assert params["agent_name_hint"] == ["LingCore"]
        return True

    def receive_callback(
        authorize_url: str,
        redirect_uri: str,
        expected_state: str,
        _server: StubServer,
        **_kwargs: object,
    ) -> dict[str, str]:
        params = urllib.parse.parse_qs(urllib.parse.urlsplit(authorize_url).query)
        assert params["redirect_uri"] == [redirect_uri]
        observed_nonce["nonce"] = params["nonce"][0]
        return {
            "code": "one-time-code",
            "state": expected_state,
            "client_id": "oaiapp_test_client",
        }

    monkeypatch.setattr(auth, "_receive_callback", receive_callback)

    result = auth.sign_in(browser_open=open_authorize, output=lambda _message: None)
    assert result == {
        "client_id": "oaiapp_test_client",
        "email": "siwc@example.test",
        "plan_enabled": True,
    }
    assert store.path.stat().st_mode & 0o777 == 0o600
    saved = store.account()
    assert saved["access_token"] == "initial-access"
    assert saved["ext_agent_host_id"] == store.ensure_host_id()
    store.update_account(
        "oaiapp_test_client",
        {"access_token_expires_at": 0, "earliest_refresh_at": 0},
    )
    assert auth.access_token() == "rotated-access"
    assert store.account()["refresh_token"] == "rotated-refresh"
    assert auth.models() == [{"slug": "gpt-listed", "display_name": "Listed"}]
    assert len([request for request in calls if request.url.path == "/v1/models"]) == 1


def test_expired_siwc_token_waits_until_earliest_refresh_time(tmp_path, monkeypatch):
    import lingcore.siwc as siwc

    now = 1_800_000_000
    monkeypatch.setattr(siwc.time, "time", lambda: now)
    store = SIWCCredentialStore(tmp_path / "siwc")
    account = _fake_account()
    account.update(access_token_expires_at=now - 1, earliest_refresh_at=now + 60)
    store.save_account(account)

    with pytest.raises(SIWCError, match="before refresh is available"):
        SIWCAuth(store=store).access_token()


def _refresh_auth(store, payload, request_count):
    def handle(request: httpx.Request) -> httpx.Response:
        request_count.append(request)
        assert request.url.path == "/api/accounts/oauth/token"
        return httpx.Response(200, json=payload)

    def factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handle))

    return SIWCAuth(store=store, http_client_factory=factory)


def test_refresh_does_not_publish_access_token_before_id_token_verification(
    tmp_path, monkeypatch
):
    import lingcore.siwc as siwc

    now = 4_100_000_000
    monkeypatch.setattr(siwc.time, "time", lambda: now)
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())
    requests: list[httpx.Request] = []
    auth = _refresh_auth(
        store,
        {
            "access_token": "unverified-access",
            "refresh_token": "rotated-refresh",
            "id_token": "unverified-id-token",
            "expires_in": 3600,
            "scope": None,
        },
        requests,
    )

    def reject_id_token(*_args):
        raise SIWCError("the SIWC identity token signature is invalid")

    monkeypatch.setattr(auth, "verify_id_token", reject_id_token)
    for _ in range(2):
        with pytest.raises(SIWCError, match="signature"):
            auth.access_token()
        saved = store.account()
        assert saved["refresh_token"] == "rotated-refresh"
        assert saved["access_token"] == "access-token"
        assert saved["access_token_expires_at"] == now
        assert SIWC_PLAN_SCOPE in saved["scopes"]
    assert len(requests) == 2


def test_refresh_subject_mismatch_clears_rotated_credentials(tmp_path, monkeypatch):
    import lingcore.siwc as siwc

    now = 4_100_000_000
    monkeypatch.setattr(siwc.time, "time", lambda: now)
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())
    auth = _refresh_auth(
        store,
        {
            "access_token": "foreign-access",
            "refresh_token": "foreign-refresh",
            "id_token": "foreign-id-token",
            "expires_in": 3600,
        },
        [],
    )
    monkeypatch.setattr(
        auth,
        "verify_id_token",
        lambda *_args: {"sub": "foreign-subject"},
    )

    with pytest.raises(SIWCError, match="different account"):
        auth.access_token()
    saved = store.account()
    assert saved["access_token"] == ""
    assert saved["refresh_token"] == ""
    assert saved["access_token_expires_at"] == 0
    assert saved["scopes"] == []


def test_refresh_rejects_boolean_ttl_without_discarding_rotated_refresh_token(
    tmp_path, monkeypatch
):
    import lingcore.siwc as siwc

    now = 4_100_000_000
    monkeypatch.setattr(siwc.time, "time", lambda: now)
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())
    auth = _refresh_auth(
        store,
        {
            "access_token": "unusable-access",
            "refresh_token": "rotated-refresh",
            "expires_in": True,
            "scope": None,
        },
        [],
    )

    with pytest.raises(SIWCError, match="incomplete"):
        auth.access_token()
    saved = store.account()
    assert saved["refresh_token"] == "rotated-refresh"
    assert saved["access_token"] == "access-token"
    assert set(saved["scopes"]) == set(_fake_account()["scopes"])


def test_invalid_grant_clears_local_refresh_and_access_tokens(tmp_path, monkeypatch):
    import lingcore.siwc as siwc

    now = 4_100_000_000
    monkeypatch.setattr(siwc.time, "time", lambda: now)
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"code": "invalid_grant"}})

    auth = SIWCAuth(
        store=store,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handle)),
    )
    with pytest.raises(SIWCError, match="refresh token is no longer valid"):
        auth.access_token()
    saved = store.account()
    assert saved["access_token"] == ""
    assert saved["refresh_token"] == ""
    assert saved["access_token_expires_at"] == 0


def test_sign_out_bounds_revocation_response_and_clears_local_tokens(tmp_path):
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.openai.com",
                    "jwks_uri": "https://auth.openai.com/.well-known/jwks.json",
                    "revocation_endpoint": "https://auth.openai.com/revoke",
                },
            )
        assert request.url.path == "/revoke"
        return httpx.Response(200, content=b"x" * 1_000_001)

    def factory() -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handle))

    confirmed = SIWCAuth(store=store, http_client_factory=factory).sign_out()
    assert confirmed is False
    saved = store.account()
    assert saved["access_token"] == ""
    assert saved["refresh_token"] == ""


def test_sign_out_reports_successful_revocation(tmp_path):
    store = SIWCCredentialStore(tmp_path / "siwc")
    store.save_account(_fake_account())

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": "https://auth.openai.com",
                    "jwks_uri": "https://auth.openai.com/.well-known/jwks.json",
                    "revocation_endpoint": "https://auth.openai.com/revoke",
                },
            )
        assert request.url.path == "/revoke"
        return httpx.Response(200, json={})

    auth = SIWCAuth(
        store=store,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handle)),
    )
    assert auth.sign_out() is True
    saved = store.account()
    assert saved["access_token"] == ""
    assert saved["refresh_token"] == ""


def test_siwc_accounts_and_logout_cli_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    store = SIWCCredentialStore()
    store.save_account(_fake_account())
    output: list[str] = []

    assert login_command(["accounts"], output=output.append) == 0
    assert any("plan enabled" in line for line in output)

    output.clear()
    assert (
        login_command(
            ["accounts", "--select", "oaiapp_test_client"], output=output.append
        )
        == 0
    )
    assert output == ["Selected SIWC account oaiapp_test_client."]

    monkeypatch.setattr(SIWCAuth, "sign_out", lambda self, client_id=None: True)
    output.clear()
    assert login_command(["logout"], output=output.append) == 0
    assert output == ["SIWC tokens cleared and remote session revoked."]


def test_siwc_profile_validates_public_endpoint_and_supported_request_options(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = LLMCfg(model="gpt-6.1-sol", backend="openai-siwc")
    assert cfg.base_url == "https://api.openai.com/v1"
    assert (
        LLMCfg(
            model="gpt-6.1-sol",
            backend="openai-siwc",
            siwc_account="  oaiapp_test_client  ",
        ).siwc_account
        == "oaiapp_test_client"
    )
    with pytest.raises(ValueError, match="must not be empty"):
        LLMCfg(model="gpt-6.1-sol", backend="openai-siwc", siwc_account="  ")
    with pytest.raises(ValueError, match="does not support"):
        LLMCfg.model_validate(
            {
                "model": "gpt-6.1-sol",
                "backend": "openai-siwc",
                "sampling": {"temperature": 0.2},
            }
        )
    with pytest.raises(ValueError, match="requires"):
        LLMCfg.model_validate(
            {
                "model": "gpt-6.1-sol",
                "backend": "openai-siwc",
                "base_url": "http://localhost:8000/v1",
            }
        )
    with pytest.raises(ValueError, match="prompt_cache_key"):
        LLMCfg.model_validate(
            {
                "model": "gpt-6.1-sol",
                "backend": "openai-siwc",
                "sampling": {"prompt_cache_key": "session"},
            }
        )
    with pytest.raises(ValueError, match="prompt_cache_key"):
        LLMCfg(model="gpt-6.1-sol", backend="openai-siwc", send_prompt_cache_key=True)
    with pytest.raises(ValueError, match="LingCore namespace"):
        LLMCfg.model_validate(
            {
                "model": "gpt-6.1-sol",
                "backend": "openai-siwc",
                "sampling": {
                    "tool_choice": {
                        "type": "function",
                        "name": "read_file",
                        "namespace": "foreign",
                    }
                },
            }
        )
    with pytest.raises(ConfigError, match="no SIWC account"):
        LLMCfg(model="gpt-6.1-sol", backend="openai-siwc").resolve_api_key()


@pytest.mark.asyncio
async def test_siwc_responses_keeps_tools_local_and_uses_public_request_shape(
    monkeypatch,
):
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Ambient-Header: must-not-be-sent")
    client = SIWCResponsesLLMClient(
        model="gpt-6.1-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
        max_retries=8,
    )
    sdk_client = client._client
    request_payloads: list[dict] = []

    class OutputItem:
        def model_dump(self, *, exclude_none: bool = True) -> dict:
            return {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "lingcore.read_file",
                "arguments": '{"path":"README.md"}',
                "status": "completed",
            }

    async def create(**kwargs):
        request_payloads.append(kwargs)

        async def events():
            yield SimpleNamespace(
                type="response.output_item.done",
                output_index=0,
                item=OutputItem(),
            )
            yield SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed",
                    model="gpt-6.1-sol",
                    output=[],
                    usage=None,
                ),
            )

        return events()

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        chunks = await _collect(client, tools)
        body = request_payloads[0]
        assert str(sdk_client.base_url) == "https://api.openai.com/v1/"
        assert sdk_client.api_key == "siwc-access-token"
        assert sdk_client.organization is None
        assert sdk_client.project is None
        assert sdk_client._custom_headers == {}
        assert body["store"] is False and body["stream"] is True
        assert body["input"][0]["role"] == "developer"
        assert body["tools"][0]["type"] == "namespace"
        assert body["tools"][0]["name"] == "lingcore"
        assert body["tools"][0]["tools"][0]["name"] == "read_file"
        assert body["include"] == ["reasoning.encrypted_content"]
        assert sdk_client.max_retries == 8
        assert chunks[-1].tool_calls[0].name == "read_file"
    finally:
        await sdk_client.close()


@pytest.mark.asyncio
async def test_siwc_namespaces_replayed_calls_and_named_tool_choice():
    client = SIWCResponsesLLMClient(
        model="gpt-6.2-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
        sampling={"tool_choice": {"type": "function", "name": "read_file"}},
        max_retries=3,
    )
    sdk_client = client._client
    bodies: list[dict] = []

    async def create(**kwargs):
        bodies.append(kwargs)

        async def events():
            yield SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed", model="gpt-6.2-sol", output=[], usage=None
                ),
            )

        return events()

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    client._prompt_cache_key = "session-key"
    try:
        call = ToolCall(id="call_1", name="read_file", arguments={"path": "x"})
        async for _chunk in client.stream(
            [Message(role="assistant", content="", tool_calls=[call])],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        ):
            pass
        body = bodies[0]
        assert body["input"][0]["namespace"] == "lingcore"
        assert body["input"][0]["name"] == "read_file"
        assert body["tool_choice"] == {
            "type": "function",
            "name": "read_file",
            "namespace": "lingcore",
        }
        assert "prompt_cache_key" not in body
    finally:
        await sdk_client.close()


def test_siwc_retry_policy_preserves_transient_retries():
    import httpx

    client = SIWCResponsesLLMClient(
        model="gpt-6.2-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
        max_retries=4,
    )
    try:
        assert client._client.max_retries == 4
        retry = client._client._should_retry
        usage_limit = httpx.Response(
            429, json={"error": {"code": "rate_limit_exceeded"}}
        )
        transient_limit = httpx.Response(
            429, json={"error": {"code": "temporary_rate_limit"}}
        )
        server_error = httpx.Response(503)
        assert retry(usage_limit) is False
        assert retry(transient_limit) is True
        assert retry(server_error) is True
    finally:
        import asyncio

        asyncio.run(client._client.close())


@pytest.mark.asyncio
async def test_siwc_streamed_429_reads_body_for_retry_classification():
    from openai import RateLimitError

    class ByteStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        async def __aiter__(self):
            yield self._payload

    attempts = 0

    def usage_limit_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429,
            headers={"content-type": "application/json"},
            stream=ByteStream(b'{"error":{"code":"rate_limit_exceeded"}}'),
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(usage_limit_handler))
    client = SIWCResponsesLLMClient(
        model="gpt-6.2-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
        http_client=http,
        max_retries=3,
    )
    try:
        with pytest.raises(LLMStreamError) as caught:
            async for _chunk in client.stream([Message.user("hello")]):
                pass
        assert attempts == 1
        assert isinstance(caught.value.__cause__, RateLimitError)
    finally:
        await client._client.close()

    transient_attempts = 0
    sse_ok = (
        b"event: response.completed\n"
        b'data: {"type":"response.completed","response":{"id":"resp_1","object":"response",'
        b'"created_at":1,"status":"completed","model":"gpt-6.2-sol","output":['
        b'{"type":"message","id":"msg_1","status":"completed","role":"assistant",'
        b'"content":[{"type":"output_text","text":"ok","annotations":[]}]}],'
        b'"parallel_tool_calls":true,"tool_choice":"auto","tools":[]}}\n\n'
    )

    def transient_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts == 1:
            return httpx.Response(
                429,
                headers={"content-type": "application/json", "retry-after-ms": "1"},
                stream=ByteStream(b'{"error":{"code":"temporary_rate_limit"}}'),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ByteStream(sse_ok),
        )

    http_retry = httpx.AsyncClient(transport=httpx.MockTransport(transient_handler))
    retry_client = SIWCResponsesLLMClient(
        model="gpt-6.2-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
        http_client=http_retry,
        max_retries=2,
    )
    try:
        chunks = [chunk async for chunk in retry_client.stream([Message.user("hello")])]
        assert transient_attempts == 2
        assert "".join(c.text_delta for c in chunks) == "ok"
    finally:
        await retry_client._client.close()


def test_siwc_rate_limit_event_is_not_retried_but_server_error_is():
    from lingcore.llm_responses import _failure

    assert _failure("rate_limit_exceeded", siwc=True).retryable is False
    assert _failure("server_error", siwc=True).retryable is True
    assert _failure("rate_limit_exceeded").retryable is True


def test_siwc_cli_reports_authentication_errors_on_stderr(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    stdout: list[str] = []
    stderr: list[str] = []
    assert (
        login_command(["models"], output=stdout.append, error_output=stderr.append) == 2
    )
    assert stdout == []
    assert any("no SIWC account" in message for message in stderr)


@pytest.mark.asyncio
async def test_siwc_token_errors_are_classified_as_authentication_failures():
    client = SIWCResponsesLLMClient(
        model="gpt-6.2-sol",
        api_key="siwc-access-token",
        base_url="https://api.openai.com/v1",
    )
    sdk_client = client._client

    async def create(**_kwargs):
        raise SIWCError("the SIWC session expired")

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    try:
        with pytest.raises(LLMStreamError) as caught:
            async for _chunk in client.stream(
                [Message.system("system"), Message.user("hello")]
            ):
                pass
        assert caught.value.category == "auth"
    finally:
        await sdk_client.close()


async def _collect(client, tools):
    chunks = []
    async for chunk in client.stream(
        [Message.system("Be helpful."), Message.user("Read README.")], tools
    ):
        chunks.append(chunk)
    return chunks


@pytest.mark.asyncio
async def test_profile_builds_native_siwc_responses_client(tmp_path):
    from lingcore.agent import Agent
    from lingcore.config import AgentProfile

    profile = AgentProfile.model_validate(
        {
            "name": "siwc-test",
            "llm": {"model": "gpt-6.1-sol", "backend": "openai-siwc"},
            "tools": [],
        }
    )
    agent = Agent.from_profile(profile, base_dir=tmp_path)
    try:
        assert isinstance(agent.llm, SIWCResponsesLLMClient)
        assert agent.llm._client.base_url.host == "api.openai.com"
        assert agent.llm._client.base_url.path == "/v1/"
        assert agent.llm._client._api_key_provider is not None
    finally:
        await agent.llm._client.close()
