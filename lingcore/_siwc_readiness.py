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


def account_problem(store: SIWCCredentialStore, account_id: str | None) -> str | None:
    """Report a local sign-in problem without attempting a token refresh."""
    try:
        account = store.account(account_id)
    except SIWCError as exc:
        if "no SIWC account is connected" in str(exc):
            suffix = f" ({account_id})" if account_id else ""
            return f"no SIWC account is available{suffix}. Run `lingcore siwc login`"
        return (
            "SIWC credential storage cannot be read safely. Check its local "
            "directory and permissions"
        )

    now = time.time()
    has_access = _usable_access_token(account, now, margin=0) is not None
    refresh = account.get("refresh_token")
    if not has_access and not (isinstance(refresh, str) and refresh):
        return (
            f"SIWC account {account['client_id']} is signed out. Run "
            f"`lingcore siwc login --account {account['client_id']}`"
        )
    if SIWC_PLAN_SCOPE not in _stored_scopes(account):
        return (
            "SIWC account lacks ChatGPT plan-use consent. Run "
            f"`lingcore siwc login --account {account['client_id']} --consent`"
        )
    earliest_refresh = _epoch(account.get("earliest_refresh_at"))
    if not has_access and earliest_refresh is not None and earliest_refresh > now:
        return "SIWC access has expired and refresh is not available yet"
    return None
