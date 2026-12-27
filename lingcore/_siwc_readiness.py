"""Read-only checks shared by doctor and interactive provider selection."""

from __future__ import annotations

import time

from lingcore.siwc import (
    SIWC_PLAN_SCOPE,
    SIWCCredentialStore,
    SIWCError,
    _epoch,
    _stored_scopes,
    _usable_access_token,
)


def account_problem(
    store: SIWCCredentialStore, account_id: str | None, *, include_account: bool = False
) -> str | None:
    """Check sign-in locally. Only the local CLI doctor should include account IDs."""
    try:
        account = store.account(account_id)
    except SIWCError as exc:
        if "no SIWC account is connected" in str(exc):
            suffix = f" ({account_id})" if account_id and include_account else ""
            return f"no SIWC account is available{suffix}. Run `lingcore siwc login`"
        return (
            "SIWC credential storage cannot be read safely. Check its local "
            "directory and permissions"
        )

    client_id = account["client_id"] if include_account else "<client-id>"
    now = time.time()
    has_access = _usable_access_token(account, now, margin=0) is not None
    refresh = account.get("refresh_token")
    if not has_access and not (isinstance(refresh, str) and refresh):
        return (
            f"SIWC account {client_id} is signed out. Run "
            f"`lingcore siwc login --account {client_id}`"
        )
    if SIWC_PLAN_SCOPE not in _stored_scopes(account):
        if not include_account:
            return (
                "SIWC session saved without ChatGPT plan permission. "
                "Run `lingcore siwc login --account <client-id> --consent`"
            )
        return (
            "SIWC account lacks ChatGPT plan-use consent. Run "
            f"`lingcore siwc login --account {client_id} --consent`"
        )
    earliest_refresh = _epoch(account.get("earliest_refresh_at"))
    if not has_access and earliest_refresh is not None and earliest_refresh > now:
        return "SIWC access has expired and refresh is not available yet"
    return None
