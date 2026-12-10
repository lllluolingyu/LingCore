"""Sign in with ChatGPT credentials for local/open-source applications.

The module owns the SIWC OAuth transaction, protected credential file, refresh
rotation, ID-token validation, and account-scoped model catalog. It does not
read Codex CLI state or use a Codex client identifier.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import http.server
import json
import math
import os
import re
import secrets
import socket
import sys
import time
import urllib.parse
import uuid
import webbrowser
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import jwt

from lingcore.errors import ConfigError
from lingcore.paths import ConfinedDirectory, PathEscapeError, confined_directory

SIWC_ISSUER = "https://auth.openai.com"
SIWC_AUTHORIZATION_ENDPOINT = SIWC_ISSUER + "/api/accounts/authorize"
SIWC_TOKEN_ENDPOINT = SIWC_ISSUER + "/api/accounts/oauth/token"
SIWC_DISCOVERY_ENDPOINT = SIWC_ISSUER + "/.well-known/openid-configuration"
SIWC_RESOURCE = "https://api.openai.com/v1"
SIWC_RESPONSES_URL = SIWC_RESOURCE
SIWC_SCOPE = (
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
)
SIWC_PLAN_SCOPE = "chatgpt.tokens.use.direct"
_STATE_FILE = "credentials.json"
_LOCK_FILE = ".credentials.lock"
_MAX_STATE_BYTES = 1_000_000
_MAX_HTTP_BYTES = 1_000_000


class SIWCError(ConfigError):
    """A safe-to-display SIWC setup or authentication failure."""


def _state_directory() -> Path:
    configured = os.environ.get("XDG_CONFIG_HOME")
    root = Path(configured).expanduser() if configured else Path.home() / ".config"
    if not root.is_absolute():
        raise SIWCError("XDG_CONFIG_HOME must be an absolute path")
    return root / "lingcore" / "siwc"


class SIWCCredentialStore:
    """Atomic, owner-only credential records keyed by issued OAuth client ID."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = (directory or _state_directory()).expanduser().absolute()
        self.path = self.directory / _STATE_FILE

    def _anchor(self) -> tuple[Path, Path]:
        base = self.directory.parent.parent
        while not base.exists() and base != base.parent:
            base = base.parent
        return base, self.directory.relative_to(base)

    @contextlib.contextmanager
    def _confined_directory(self, *, create: bool) -> Iterator[ConfinedDirectory]:
        base, relative = self._anchor()
        try:
            with confined_directory(
                base, relative, create=create, permissions=0o700
            ) as directory:
                yield directory
        except PathEscapeError as exc:
            raise SIWCError(
                f"cannot safely access SIWC credential storage: {exc}"
            ) from None
        except OSError as exc:
            raise SIWCError(
                f"cannot access SIWC credential storage ({type(exc).__name__})"
            ) from None

    @contextlib.contextmanager
    def _locked_directory(self, *, create: bool) -> Iterator[ConfinedDirectory]:
        try:
            with self._confined_directory(create=create) as directory:
                os.fchmod(directory._fd, 0o700)
                with directory.open_lock_file(_LOCK_FILE) as lock:
                    deadline = time.monotonic() + 30
                    while not lock.try_acquire():
                        if time.monotonic() >= deadline:
                            raise SIWCError(
                                "timed out waiting for SIWC credential storage lock"
                            )
                        time.sleep(0.025)
                    yield directory
        except SIWCError:
            raise
        except PathEscapeError as exc:
            raise SIWCError(
                f"cannot safely access SIWC credential storage: {exc}"
            ) from None
        except OSError as exc:
            raise SIWCError(
                f"cannot access SIWC credential storage ({type(exc).__name__})"
            ) from None

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"version": 1, "host_id": None, "active_client_id": None, "accounts": {}}

    def _read(self, directory: ConfinedDirectory) -> dict[str, Any]:
        if not directory.entry_exists(_STATE_FILE):
            return self._empty()
        try:
            raw = directory.read_regular(_STATE_FILE, max_bytes=_MAX_STATE_BYTES)
            value = json.loads(raw)
        except (PathEscapeError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise SIWCError(
                f"cannot safely read SIWC credential storage ({type(exc).__name__})"
            ) from None
        if (
            not isinstance(value, dict)
            or value.get("version") != 1
            or not isinstance(value.get("accounts"), dict)
            or value.get("host_id") is not None
            and not isinstance(value.get("host_id"), str)
            or value.get("active_client_id") is not None
            and not isinstance(value.get("active_client_id"), str)
        ):
            raise SIWCError("SIWC credential storage has an unsupported format")
        for client_id, account in value["accounts"].items():
            if not isinstance(client_id, str) or not isinstance(account, dict):
                raise SIWCError("SIWC credential storage has an invalid account record")
            if account.get("client_id") != client_id:
                raise SIWCError(
                    "SIWC credential storage has an inconsistent account ID"
                )
        return value

    @staticmethod
    def _write(directory: ConfinedDirectory, value: Mapping[str, Any]) -> None:
        name = ".credentials-" + secrets.token_hex(12) + ".tmp"
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        try:
            with directory.open_exclusive(name, 0o600) as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            directory.replace(name, _STATE_FILE)
            directory.sync()
        except Exception:
            directory.unlink(name, missing_ok=True)
            raise

    def ensure_host_id(self) -> str:
        with self._locked_directory(create=True) as directory:
            state = self._read(directory)
            if not state.get("host_id"):
                state["host_id"] = "urn:uuid:" + str(uuid.uuid4())
                self._write(directory, state)
            return str(state["host_id"])

    def state(self) -> dict[str, Any]:
        base, relative = self._anchor()
        current = base
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                break
            if not current.exists():
                return self._empty()
        # Atomic replacement makes a lock-free read see either the old or new
        # complete JSON file. Doctor and account inspection must not create a
        # directory, chmod it, or leave a lock file behind.
        with self._confined_directory(create=False) as directory:
            return self._read(directory)

    def list_accounts(self) -> list[dict[str, Any]]:
        state = self.state()
        active = state.get("active_client_id")
        return [
            {
                "client_id": client_id,
                "email": account.get("email"),
                "subject": account.get("subject"),
                "active": client_id == active,
                "plan_enabled": SIWC_PLAN_SCOPE in _stored_scopes(account),
                "connected": bool(account.get("refresh_token")),
            }
            for client_id, account in state["accounts"].items()
        ]

    def account(self, client_id: str | None = None) -> dict[str, Any]:
        state = self.state()
        selected = client_id or state.get("active_client_id")
        account = state["accounts"].get(selected) if selected else None
        if account is None:
            raise SIWCError(
                "no SIWC account is connected; run `lingcore siwc login` first"
            )
        return dict(account)

    def save_account(
        self, account: Mapping[str, Any], *, activate: bool = True
    ) -> None:
        client_id = account.get("client_id")
        if (
            not isinstance(client_id, str)
            or not client_id
            or client_id == "dynamic_agent_client"
        ):
            raise SIWCError("the issued SIWC client ID is missing")
        with self._locked_directory(create=True) as directory:
            state = self._read(directory)
            existing = state["accounts"].get(client_id)
            if existing and existing.get("subject") != account.get("subject"):
                raise SIWCError("the SIWC registration belongs to a different account")
            state["accounts"][client_id] = dict(account)
            state["host_id"] = account.get("ext_agent_host_id") or state.get("host_id")
            if activate:
                state["active_client_id"] = client_id
            self._write(directory, state)

    def update_account(self, client_id: str, updates: Mapping[str, Any]) -> None:
        with self._locked_directory(create=True) as directory:
            state = self._read(directory)
            account = state["accounts"].get(client_id)
            if account is None:
                raise SIWCError("the selected SIWC account is not saved")
            account.update(updates)
            self._write(directory, state)

    def clear_tokens(self, client_id: str) -> None:
        self.update_account(
            client_id,
            {
                "id_token": "",
                "access_token": "",
                "refresh_token": "",
                "access_token_expires_at": 0,
                "earliest_refresh_at": 0,
                "scopes": [],
            },
        )

    def set_active(self, client_id: str) -> None:
        with self._locked_directory(create=False) as directory:
            state = self._read(directory)
            if client_id not in state["accounts"]:
                raise SIWCError("the selected SIWC account is not saved")
            state["active_client_id"] = client_id
            self._write(directory, state)


def _epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            from datetime import datetime

            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError):
            return None
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _scope_list(value: Any, fallback: Any = ()) -> list[str]:
    if value is None:
        value = fallback
    if isinstance(value, str):
        return sorted(set(value.split()))
    if isinstance(value, (list, tuple)) and all(
        isinstance(scope, str) for scope in value
    ):
        return sorted(set(value))
    raise SIWCError("the SIWC token response has an invalid scope")


def _stored_scopes(account: Mapping[str, Any]) -> list[str]:
    scopes = account.get("scopes", [])
    if not isinstance(scopes, list) or not all(
        isinstance(scope, str) for scope in scopes
    ):
        return []
    return scopes


def _usable_access_token(
    account: Mapping[str, Any], now: float, *, margin: float
) -> str | None:
    token = account.get("access_token")
    expires_at = _epoch(account.get("access_token_expires_at"))
    if (
        isinstance(token, str)
        and token
        and expires_at is not None
        and expires_at > now + margin
    ):
        return token
    return None


class SIWCAuth:
    """OAuth client and rotating token provider for one saved SIWC account."""

    def __init__(
        self,
        client_id: str | None = None,
        *,
        store: SIWCCredentialStore | None = None,
        http_client_factory: Callable[[], httpx.Client] | None = None,
    ) -> None:
        self.client_id = client_id
        self.store = store or SIWCCredentialStore()
        self._http_client_factory = http_client_factory or (
            lambda: httpx.Client(timeout=20.0, follow_redirects=False)
        )
        self._openid_cache: tuple[float, dict[str, Any]] | None = None
        self._jwks_cache: tuple[float, list[dict[str, Any]]] | None = None

    def _json_request(
        self, method: str, url: str, *, data: Any = None, headers: Any = None
    ) -> tuple[dict[str, Any], httpx.Response]:
        try:
            with self._http_client_factory() as client:
                with client.stream(method, url, data=data, headers=headers) as response:
                    content = bytearray()
                    for chunk in response.iter_bytes():
                        content.extend(chunk)
                        if len(content) > _MAX_HTTP_BYTES:
                            raise SIWCError(
                                "SIWC endpoint returned an oversized response"
                            )
        except httpx.HTTPError as exc:
            raise SIWCError(f"SIWC request failed ({type(exc).__name__})") from None
        try:
            payload = json.loads(content) if content else {}
        except (ValueError, UnicodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        if not response.is_success:
            error = payload.get("error")
            code = error.get("code") if isinstance(error, dict) else None
            if not isinstance(code, str):
                code = (
                    payload.get("error")
                    if isinstance(payload.get("error"), str)
                    else None
                )
            request_id = response.headers.get(
                "openai-request-id"
            ) or response.headers.get("x-request-id")
            detail = f"SIWC endpoint returned HTTP {response.status_code}"
            if code:
                detail += f" ({code})"
            if request_id:
                detail += f", request ID {request_id}"
            raise SIWCError(detail)
        return payload, response

    def _openid_configuration(self, *, refresh: bool = False) -> dict[str, Any]:
        if (
            not refresh
            and self._openid_cache is not None
            and self._openid_cache[0] > time.monotonic()
        ):
            return dict(self._openid_cache[1])
        payload, _ = self._json_request("GET", SIWC_DISCOVERY_ENDPOINT)
        if payload.get("issuer") != SIWC_ISSUER:
            raise SIWCError("OpenAI returned an unexpected SIWC issuer")
        jwks_uri = payload.get("jwks_uri")
        revocation = payload.get("revocation_endpoint")
        if not isinstance(jwks_uri, str) or not jwks_uri:
            raise SIWCError("OpenAI returned an invalid SIWC signing-key endpoint")
        for endpoint in (jwks_uri, revocation):
            if endpoint is None:
                continue
            if not isinstance(endpoint, str) or not endpoint:
                raise SIWCError("OpenAI returned an unsafe SIWC endpoint")
            try:
                parsed = urllib.parse.urlsplit(endpoint)
            except ValueError:
                raise SIWCError("OpenAI returned an unsafe SIWC endpoint") from None
            if (
                parsed.scheme != "https"
                or parsed.netloc != "auth.openai.com"
                or parsed.hostname != "auth.openai.com"
            ):
                raise SIWCError("OpenAI returned an unsafe SIWC endpoint")
        self._openid_cache = (time.monotonic() + 300, dict(payload))
        return payload

    def _jwks(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        if (
            not refresh
            and self._jwks_cache is not None
            and self._jwks_cache[0] > time.monotonic()
        ):
            return list(self._jwks_cache[1])
        configuration = self._openid_configuration(refresh=refresh)
        payload, _ = self._json_request("GET", configuration["jwks_uri"])
        keys = payload.get("keys")
        if not isinstance(keys, list) or not all(isinstance(key, dict) for key in keys):
            raise SIWCError("OpenAI returned an invalid SIWC signing-key document")
        self._jwks_cache = (time.monotonic() + 300, list(keys))
        return keys

    def verify_id_token(
        self, raw_token: str, expected_nonce: str | None, client_id: str
    ) -> dict[str, Any]:
        try:
            header = jwt.get_unverified_header(raw_token)
            if header.get("alg") != "RS256":
                raise SIWCError("the SIWC identity token uses an unsupported signature")
            kid = header.get("kid")
            if not isinstance(kid, str) or not kid:
                raise SIWCError("the SIWC identity token has no signing-key ID")
            keys = self._jwks()
            matches = [
                key
                for key in keys
                if key.get("kid") == kid
                and key.get("kty") == "RSA"
                and key.get("use") in (None, "sig")
                and key.get("alg") in (None, "RS256")
            ]
            if not matches:
                keys = self._jwks(refresh=True)
                matches = [
                    key
                    for key in keys
                    if key.get("kid") == kid
                    and key.get("kty") == "RSA"
                    and key.get("use") in (None, "sig")
                    and key.get("alg") in (None, "RS256")
                ]
            if len(matches) != 1:
                raise SIWCError("the SIWC identity token signing key is unknown")
            signing_key = jwt.PyJWK.from_dict(matches[0], algorithm="RS256").key
            claims = jwt.decode(
                raw_token,
                signing_key,
                algorithms=["RS256"],
                issuer=SIWC_ISSUER,
                audience=client_id,
                leeway=5,
                options={"require": ["iss", "aud", "sub", "exp", "iat"]},
            )
        except SIWCError:
            raise
        except jwt.InvalidSignatureError:
            raise SIWCError("the SIWC identity token signature is invalid") from None
        except (jwt.PyJWTError, KeyError, TypeError, ValueError):
            raise SIWCError("the SIWC identity token is malformed") from None

        now = time.time()
        issued_at = _number(claims.get("iat"))
        expiration = _number(claims.get("exp"))
        not_before = _number(claims.get("nbf")) if "nbf" in claims else None
        audience = claims.get("aud")
        if (
            not isinstance(claims.get("sub"), str)
            or not claims["sub"]
            or issued_at is None
            or expiration is None
            or expiration <= now - 5
            or issued_at > now + 5
            or expected_nonce is not None
            and (
                not isinstance(claims.get("nonce"), str)
                or not hmac.compare_digest(claims["nonce"], expected_nonce)
            )
            or isinstance(audience, list)
            and len(audience) > 1
            and claims.get("azp") != client_id
        ):
            raise SIWCError("the SIWC identity token claims are invalid")
        if "nbf" in claims and (not_before is None or not_before > now + 5):
            raise SIWCError("the SIWC identity token is not active yet")
        return dict(claims)

    @staticmethod
    def _transaction(redirect_uri: str) -> dict[str, str]:
        verifier = secrets.token_urlsafe(64)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        return {
            "state": secrets.token_urlsafe(32),
            "nonce": secrets.token_urlsafe(32),
            "code_verifier": verifier,
            "code_challenge": challenge,
            "redirect_uri": redirect_uri,
        }

    def _authorization_url(
        self,
        transaction: Mapping[str, str],
        host_id: str,
        *,
        account: Mapping[str, Any] | None,
        consent: bool,
    ) -> str:
        selected_client_id = account.get("client_id") if account else None
        params = {
            "client_id": selected_client_id or "dynamic_agent_client",
            "redirect_uri": transaction["redirect_uri"],
            "response_type": "code",
            "scope": SIWC_SCOPE,
            "resource": SIWC_RESOURCE,
            "state": transaction["state"],
            "nonce": transaction["nonce"],
            "code_challenge_method": "S256",
            "code_challenge": transaction["code_challenge"],
            "ext_agent_host_id": host_id,
        }
        if selected_client_id is None:
            params["agent_name_hint"] = "LingCore"
        else:
            id_token = account.get("id_token") if account else None
            if isinstance(id_token, str) and id_token:
                params["id_token_hint"] = id_token
        email = account.get("email") if account else None
        if isinstance(email, str) and email:
            params["login_hint"] = email
        if consent:
            params["prompt"] = "consent"
        return SIWC_AUTHORIZATION_ENDPOINT + "?" + urllib.parse.urlencode(params)

    @staticmethod
    def _receive_callback(
        authorize_url: str,
        redirect_uri: str,
        expected_state: str,
        server: http.server.HTTPServer,
        *,
        timeout: float = 300,
        browser_open: Callable[[str], bool] = webbrowser.open,
        output: Callable[[str], None] = print,
    ) -> dict[str, str]:
        callback_path = "/auth/callback"
        callback: dict[str, str] | None = None
        deadline = time.monotonic() + timeout

        class CallbackHandler(http.server.BaseHTTPRequestHandler):
            def handle(self) -> None:
                remaining = deadline - time.monotonic()
                self.request.settimeout(min(5.0, max(0.05, remaining)))
                try:
                    super().handle()
                except (socket.timeout, TimeoutError):
                    return

            def do_GET(self) -> None:
                nonlocal callback
                parsed = urllib.parse.urlsplit(self.path)
                params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                valid_shape = parsed.path == callback_path and all(
                    len(values) == 1 for values in params.values()
                )
                values = {key: items[0] for key, items in params.items() if items}
                valid_state = hmac.compare_digest(
                    values.get("state", ""), expected_state
                )
                if (
                    valid_shape
                    and valid_state
                    and (values.get("code") or values.get("error"))
                ):
                    callback = values
                    body = b"ChatGPT sign-in received. You may close this window."
                    self.send_response(200)
                else:
                    body = (
                        b"Sign-in callback was invalid. Return to LingCore and retry."
                    )
                    self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        server.RequestHandlerClass = CallbackHandler
        server.timeout = min(0.5, max(0.05, timeout))
        redirect = urllib.parse.urlsplit(redirect_uri)
        if (redirect.scheme, redirect.hostname, redirect.path) != (
            "http",
            "127.0.0.1",
            callback_path,
        ):
            server.server_close()
            raise SIWCError("the SIWC callback address is invalid")
        if redirect.port != server.server_port:
            server.server_close()
            raise SIWCError("the SIWC callback port changed during setup")
        output("Complete Sign in with ChatGPT in your browser.")
        try:
            try:
                opened = browser_open(authorize_url)
            except Exception:
                opened = False
            if not opened:
                redacted = urllib.parse.urlsplit(authorize_url)
                query = urllib.parse.parse_qsl(redacted.query, keep_blank_values=True)
                safe_query = urllib.parse.urlencode(
                    [(key, value) for key, value in query if key != "id_token_hint"]
                )
                output(
                    "Open this sign-in URL in your browser:\n"
                    + urllib.parse.urlunsplit(
                        (
                            redacted.scheme,
                            redacted.netloc,
                            redacted.path,
                            safe_query,
                            "",
                        )
                    )
                )
            deadline = time.monotonic() + timeout
            while callback is None and (remaining := deadline - time.monotonic()) > 0:
                server.timeout = min(0.5, max(0.05, remaining))
                server.handle_request()
        finally:
            server.server_close()
        if callback is None:
            raise SIWCError("SIWC sign-in timed out")
        return callback

    def sign_in(
        self,
        *,
        consent: bool = False,
        browser_open: Callable[[str], bool] = webbrowser.open,
        output: Callable[[str], None] = print,
        timeout: float = 300,
    ) -> dict[str, Any]:
        selected = (
            self.store.account(self.client_id) if self.client_id or consent else None
        )
        host_id = self.store.ensure_host_id()
        server = http.server.HTTPServer(
            ("127.0.0.1", 0), http.server.BaseHTTPRequestHandler
        )
        try:
            redirect_uri = f"http://127.0.0.1:{server.server_port}/auth/callback"
            transaction = self._transaction(redirect_uri)
            authorize_url = self._authorization_url(
                transaction, host_id, account=selected, consent=consent
            )
            callback = self._receive_callback(
                authorize_url,
                redirect_uri,
                transaction["state"],
                server,
                timeout=timeout,
                browser_open=browser_open,
                output=output,
            )
        except Exception:
            server.server_close()
            raise
        if callback.get("error"):
            if callback["error"] == "access_denied":
                raise SIWCError("ChatGPT plan permission was declined")
            error_name = callback["error"]
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", error_name):
                error_name = "unknown_error"
            raise SIWCError(f"SIWC authorization failed ({error_name})")
        authorization_code = callback.get("code")
        if not authorization_code:
            raise SIWCError("SIWC callback did not contain an authorization code")
        returned_client_id = callback.get("client_id")
        if selected:
            client_id = selected["client_id"]
            if returned_client_id and returned_client_id != client_id:
                raise SIWCError("SIWC returned a different client ID for this account")
        else:
            client_id = returned_client_id or ""
            if not client_id or client_id == "dynamic_agent_client":
                raise SIWCError("new SIWC registration did not issue a client ID")
        tokens, _ = self._json_request(
            "POST",
            SIWC_TOKEN_ENDPOINT,
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": authorization_code,
                "code_verifier": transaction["code_verifier"],
                "redirect_uri": redirect_uri,
                "resource": SIWC_RESOURCE,
            },
            headers={"Accept": "application/json"},
        )
        claims = self.verify_id_token(
            str(tokens.get("id_token", "")), transaction["nonce"], client_id
        )
        subject = claims["sub"]
        if selected and selected.get("subject") != subject:
            raise SIWCError(
                "the selected SIWC registration returned a different account"
            )
        scopes = _scope_list(tokens.get("scope"), SIWC_SCOPE.split())
        access_token = tokens.get("access_token")
        refresh_token = tokens.get("refresh_token", "")
        expires_in = tokens.get("expires_in")
        if (
            not isinstance(access_token, str)
            or not access_token
            or not isinstance(refresh_token, str)
            or not refresh_token
            or (expiry := _number(expires_in)) is None
            or expiry <= 0
        ):
            raise SIWCError("the SIWC token response is incomplete")
        now = time.time()
        account = {
            "client_id": client_id,
            "issuer": SIWC_ISSUER,
            "subject": subject,
            "email": claims.get("email")
            if isinstance(claims.get("email"), str)
            else None,
            "ext_agent_host_id": host_id,
            "id_token": tokens["id_token"],
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": tokens.get("token_type", "Bearer"),
            "access_token_expires_at": now + expiry,
            "earliest_refresh_at": _epoch(tokens.get("earliest_refresh_at")) or 0,
            "scopes": scopes,
            "saved_at": now,
        }
        self.store.save_account(account)
        return {
            "client_id": client_id,
            "email": account["email"],
            "plan_enabled": SIWC_PLAN_SCOPE in scopes,
        }

    def access_token(self) -> str:
        account = self.store.account(self.client_id)
        client_id = account["client_id"]
        if SIWC_PLAN_SCOPE not in _stored_scopes(account):
            raise SIWCError(
                "this SIWC account has not authorized ChatGPT plan usage; run "
                f"`lingcore siwc login --account {client_id} --consent`"
            )
        now = time.time()
        if token := _usable_access_token(account, now, margin=60):
            return token
        if not isinstance(account.get("refresh_token"), str) or not account.get(
            "refresh_token"
        ):
            raise SIWCError("the SIWC session expired; run `lingcore siwc login` again")
        with self.store._locked_directory(create=False) as directory:
            state = self.store._read(directory)
            account = state["accounts"].get(client_id)
            if not account:
                raise SIWCError("the selected SIWC account is not saved")
            scopes = _stored_scopes(account)
            if SIWC_PLAN_SCOPE not in scopes:
                raise SIWCError(
                    "this SIWC account has not authorized ChatGPT plan usage; run "
                    f"`lingcore siwc login --account {client_id} --consent`"
                )
            now = time.time()
            if token := _usable_access_token(account, now, margin=60):
                return token
            earliest = _epoch(account.get("earliest_refresh_at"))
            if earliest is not None and now < earliest:
                if token := _usable_access_token(account, now, margin=0):
                    return token
                raise SIWCError(
                    "the SIWC access token expired before refresh is available; retry after the account refresh time"
                )
            refresh_token = account.get("refresh_token")
            if not isinstance(refresh_token, str) or not refresh_token:
                raise SIWCError(
                    "the SIWC session expired; run `lingcore siwc login` again"
                )
            try:
                payload, _ = self._json_request(
                    "POST",
                    SIWC_TOKEN_ENDPOINT,
                    data={
                        "grant_type": "refresh_token",
                        "client_id": client_id,
                        "refresh_token": refresh_token,
                        "resource": SIWC_RESOURCE,
                    },
                    headers={"Accept": "application/json"},
                )
            except SIWCError as exc:
                if "invalid_grant" in str(exc) or "invalid_refresh_token" in str(exc):
                    account.update(
                        access_token="",
                        refresh_token="",
                        access_token_expires_at=0,
                    )
                    self.store._write(directory, state)
                    raise SIWCError(
                        "the SIWC refresh token is no longer valid; run `lingcore siwc login` again"
                    ) from None
                raise
            rotated = payload.get("refresh_token", refresh_token)
            if not isinstance(rotated, str) or not rotated:
                raise SIWCError("the SIWC refresh response is incomplete")
            account["refresh_token"] = rotated
            account["saved_at"] = now
            self.store._write(directory, state)

            scopes = _scope_list(payload.get("scope"), scopes)
            account["scopes"] = scopes
            account["earliest_refresh_at"] = (
                _epoch(payload.get("earliest_refresh_at")) or 0
            )
            self.store._write(directory, state)

            access_token = payload.get("access_token")
            expires_in = _number(payload.get("expires_in"))
            if (
                not isinstance(access_token, str)
                or not access_token
                or expires_in is None
                or expires_in <= 0
            ):
                raise SIWCError("the SIWC refresh response is incomplete")

            refreshed_id_token = payload.get("id_token")
            if refreshed_id_token is not None and not isinstance(
                refreshed_id_token, str
            ):
                raise SIWCError("the SIWC refresh response is incomplete")
            if isinstance(refreshed_id_token, str) and refreshed_id_token:
                claims = self.verify_id_token(refreshed_id_token, None, client_id)
                if claims.get("sub") != account.get("subject"):
                    account.update(
                        id_token="",
                        access_token="",
                        refresh_token="",
                        access_token_expires_at=0,
                        earliest_refresh_at=0,
                        scopes=[],
                    )
                    self.store._write(directory, state)
                    raise SIWCError(
                        "the refreshed SIWC session belongs to a different account"
                    )
                account["id_token"] = refreshed_id_token

            if SIWC_PLAN_SCOPE not in scopes:
                self.store._write(directory, state)
                raise SIWCError("the refreshed SIWC grant no longer permits plan usage")
            account.update(
                access_token=access_token,
                access_token_expires_at=now + expires_in,
                saved_at=now,
            )
            self.store._write(directory, state)
            return access_token

    async def async_access_token(self) -> str:
        import asyncio

        return await asyncio.to_thread(self.access_token)

    def models(self) -> list[dict[str, str]]:
        token = self.access_token()
        payload, _ = self._json_request(
            "GET",
            SIWC_RESPONSES_URL + "/models",
            headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
        )
        models = payload.get("models")
        if not isinstance(models, list):
            raise SIWCError("the SIWC model catalog response is malformed")
        result = []
        for model in models:
            if (
                isinstance(model, dict)
                and model.get("visibility") == "list"
                and isinstance(model.get("slug"), str)
                and isinstance(model.get("display_name"), str)
            ):
                result.append(
                    {"slug": model["slug"], "display_name": model["display_name"]}
                )
        return result

    def sign_out(self, client_id: str | None = None) -> bool:
        account = self.store.account(client_id or self.client_id)
        confirmed = False
        refresh_token = account.get("refresh_token")
        if refresh_token:
            try:
                configuration = self._openid_configuration()
                endpoint = configuration.get("revocation_endpoint")
                if isinstance(endpoint, str):
                    _, response = self._json_request(
                        "POST",
                        endpoint,
                        data={
                            "token": refresh_token,
                            "token_type_hint": "refresh_token",
                            "client_id": account["client_id"],
                        },
                    )
                    confirmed = response.status_code == 200
            except (httpx.HTTPError, SIWCError):
                confirmed = False
        selected = account["client_id"]
        self.store.clear_tokens(selected)
        return confirmed


def login_command(
    argv: list[str],
    *,
    output: Callable[[str], None] = print,
    error_output: Callable[[str], None] | None = None,
    browser_open: Callable[[str], bool] = webbrowser.open,
) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="lingcore siwc")
    commands = parser.add_subparsers(dest="action", required=True)
    login = commands.add_parser("login", help="Connect a ChatGPT account with SIWC")
    login.add_argument("--account", help="Reauthorize this saved issued client ID")
    login.add_argument(
        "--consent",
        action="store_true",
        help="Request ChatGPT plan-use consent again for the selected account",
    )
    accounts_parser = commands.add_parser("accounts", help="List saved SIWC accounts")
    accounts_parser.add_argument("--select", help="Select a saved issued client ID")
    models_parser = commands.add_parser("models", help="List models for a SIWC account")
    models_parser.add_argument("--account", help="Use this issued client ID")
    logout = commands.add_parser("logout", help="Revoke and clear a saved SIWC session")
    logout.add_argument("--account", help="Use this issued client ID")
    args = parser.parse_args(argv)
    store = SIWCCredentialStore()
    try:
        if args.action == "login":
            auth = SIWCAuth(args.account, store=store)
            result = auth.sign_in(
                consent=args.consent, browser_open=browser_open, output=output
            )
            output(f"Connected {result['email'] or result['client_id']}.")
            output(f"Client ID: {result['client_id']}")
            if result["plan_enabled"]:
                output(
                    "ChatGPT plan usage is enabled. Choose a model with `lingcore siwc models`."
                )
            else:
                output(
                    "ChatGPT plan usage was not authorized. Run `lingcore siwc login --account "
                    + result["client_id"]
                    + " --consent` to request it."
                )
            return 0
        if args.action == "accounts":
            if args.select:
                store.set_active(args.select)
                output(f"Selected SIWC account {args.select}.")
                return 0
            accounts = store.list_accounts()
            if not accounts:
                output("No SIWC accounts are connected. Run `lingcore siwc login`.")
                return 0
            for account in accounts:
                active = " [active]" if account["active"] else ""
                plan = "plan enabled" if account["plan_enabled"] else "plan disabled"
                state = "connected" if account["connected"] else "signed out"
                output(
                    f"{account['email'] or '(email unavailable)'}  "
                    f"{account['client_id']}  {state}, {plan}{active}"
                )
            return 0
        if args.action == "models":
            models = SIWCAuth(args.account, store=store).models()
            if not models:
                output("No models are available for this SIWC account.")
            for model in models:
                output(f"{model['display_name']}  {model['slug']}")
            return 0
        auth = SIWCAuth(args.account, store=store)
        confirmed = auth.sign_out(args.account)
        output(
            "SIWC tokens cleared and remote session revoked."
            if confirmed
            else "SIWC tokens cleared locally. Remote revocation was not confirmed."
        )
        return 0
    except SIWCError as exc:
        if error_output is None:
            print(f"SIWC error: {exc}", file=sys.stderr)
        else:
            error_output(f"SIWC error: {exc}")
        return 2
