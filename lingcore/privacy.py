"""Limit accidental disclosure through tools. File permissions still govern access."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from lingcore.tracing.content import redact_known_secrets

_PRIVATE_DIRECTORIES = frozenset(
    {
        ".aws",
        ".azure",
        ".gnupg",
        ".ssh",
        ".kube",
        ".docker",
        ".lingcore",
        ".lingchat",
        ".agentgui",
        ".secrets",
        ".gcloud",
    }
)
_CREDENTIAL_FILES = frozenset(
    {
        ".netrc",
        "_netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        ".pgpass",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials",
        "credentials.json",
        "application_default_credentials.json",
        "service-account.json",
        "auth.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "client_secret.json",
        "kubeconfig",
        ".envrc",
        ".authinfo",
        "token.json",
        "tokens.json",
    }
)
_ENV_KEY = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z_0-9.]*)\s*=")
_PRIVATE_EXTENSION = re.compile(
    r"\.(?:db|sqlite3?)(?:-wal|-shm|-journal)?$|\.(?:key|pem|p8|p12|pfx|jks|keystore|kdbx)$"
)
_SIGNED_QUERY = re.compile(
    r"(?i)([?&#](?:token|entry|access_token|refresh_token|id_token|auth|api[_-]?key|"
    r"signature|sig|x-amz-signature|x-goog-signature|password|client_secret)=)[^&#\s\"'<>]+"
)
_URL_CREDENTIALS = re.compile(r"(?i)(\b(?:https?|wss?|socks5h?|ftp)://)[^\s/?#@]+@")
_BEARER = re.compile(r"(?i)\b(Bearer[ \t]+)[A-Za-z0-9_./+=~-]{8,}")
_TOKEN = re.compile(
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{32,}|AKIA[A-Z0-9]{16})\b"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)"
)


def environment_file(path: Path) -> bool:
    name = path.name.casefold()
    if not (name == ".env" or name.startswith(".env.") or name.endswith(".env")):
        return False
    return not name.endswith((".example", ".sample", ".template", ".dist"))


def private_source(path: Path) -> bool:
    """Classify a resolved, workspace-relative source before opening it."""
    name = path.name.casefold()
    return (
        environment_file(path)
        or name in _CREDENTIAL_FILES
        or bool(_PRIVATE_EXTENSION.search(name))
        or any(part.casefold() in _PRIVATE_DIRECTORIES for part in path.parts)
        or (name == "config" and path.parent.name.casefold() == ".git")
    )


def environment_keys(text: str) -> str:
    """Expose names only. Hide comments and continuation lines, keeping offsets."""
    return "\n".join(
        f"{match[1]}=[REDACTED]"
        if (match := _ENV_KEY.match(line))
        else "[REDACTED]"
        if line
        else ""
        for line in text.splitlines()
    )


def diagnostic_url(url: str) -> str:
    """Drop private parameters, fragments and user information in network notes."""
    try:
        parts = urlsplit(url)
        if parts.scheme in {"http", "https", "ws", "wss"} and parts.hostname:
            return parts._replace(
                netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment=""
            ).geturl()
    except ValueError:
        pass
    return "[URL withheld]"


def redact_tool_text(text: str) -> str:
    if "@" in text and "://" in text:
        text = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", text)
    if "=" in text and ("?" in text or "&" in text or "#" in text):
        text = _SIGNED_QUERY.sub(r"\1[REDACTED]", text)
    if "PRIVATE KEY-----" in text:
        text = _PRIVATE_KEY.sub("[REDACTED PRIVATE KEY]", text)
    text = _BEARER.sub(r"\1[REDACTED]", text)
    return _TOKEN.sub("[REDACTED]", text)


class ToolRedactor:
    """A session-local inventory, including credentials selected after startup."""

    def __init__(self, secrets: tuple[str, ...]) -> None:
        self._values = secrets

    def include(self, credential: str) -> None:
        if credential and credential not in self._values:
            self._values = (*self._values, credential)

    def __call__(self, text: str) -> str:
        return redact_tool_text(redact_known_secrets(text, self._values))
