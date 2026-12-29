"""Child environments for trusted external CLIs, separate from shell pass_env."""

from __future__ import annotations

import os

# No loader overrides, arbitrary SDK telemetry destinations, shell startup
# hooks, SSH agent, or unrelated service credentials. User config and native
# credential stores remain available to the selected CLI through its home.
_PLATFORM = frozenset(
    """
    PATH HOME USER LOGNAME SHELL TMPDIR TEMP TMP LANG LANGUAGE LC_ALL LC_CTYPE
    LC_MESSAGES LC_TIME TZ TERM COLORTERM NO_COLOR FORCE_COLOR
    XDG_CONFIG_HOME XDG_DATA_HOME XDG_CACHE_HOME XDG_STATE_HOME XDG_RUNTIME_DIR
    USERPROFILE HOMEDRIVE HOMEPATH APPDATA LOCALAPPDATA SYSTEMROOT SYSTEMDRIVE
    COMSPEC PATHEXT WINDIR PROGRAMFILES PROGRAMDATA
    HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY SSL_CERT_FILE SSL_CERT_DIR
    REQUESTS_CA_BUNDLE CURL_CA_BUNDLE NODE_EXTRA_CA_CERTS
    """.split()
)
_CODEX = frozenset(
    """
    CODEX_HOME CODEX_API_KEY OPENAI_API_KEY OPENAI_BASE_URL OPENAI_ORG_ID
    OPENAI_PROJECT_ID OPENAI_ORGANIZATION AZURE_OPENAI_API_KEY AZURE_OPENAI_ENDPOINT
    """.split()
)
_CLAUDE = frozenset(
    """
    CLAUDE_CONFIG_DIR CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
    ANTHROPIC_BASE_URL ANTHROPIC_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL
    ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_OPUS_MODEL
    CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC DISABLE_TELEMETRY DISABLE_ERROR_REPORTING
    """.split()
)
_GOOGLE = frozenset(
    """
    GOOGLE_APPLICATION_CREDENTIALS GOOGLE_CLOUD_PROJECT GOOGLE_CLOUD_LOCATION
    GOOGLE_CLOUD_QUOTA_PROJECT CLOUDSDK_CONFIG CLOUD_ML_REGION
    """.split()
)
_BEDROCK = frozenset(
    """
    AWS_PROFILE AWS_DEFAULT_PROFILE AWS_REGION AWS_DEFAULT_REGION
    AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_BEARER_TOKEN_BEDROCK
    AWS_CONFIG_FILE AWS_SHARED_CREDENTIALS_FILE AWS_WEB_IDENTITY_TOKEN_FILE
    AWS_ROLE_ARN AWS_CA_BUNDLE ANTHROPIC_BEDROCK_BASE_URL
    """.split()
)


def cli_environment(program: str) -> dict[str, str]:
    """Select from the process only, never from profile-local dotfiles."""
    allowed = _PLATFORM
    if program == "codex":
        allowed |= _CODEX
    elif program == "claude":
        allowed |= _CLAUDE
        if os.environ.get("CLAUDE_CODE_USE_VERTEX", "").lower() in ("1", "true"):
            allowed |= _GOOGLE | {
                "ANTHROPIC_VERTEX_PROJECT_ID",
                "ANTHROPIC_VERTEX_BASE_URL",
            }
        if os.environ.get("CLAUDE_CODE_USE_BEDROCK", "").lower() in ("1", "true"):
            allowed |= _BEDROCK
        if os.environ.get("CLAUDE_CODE_USE_FOUNDRY", "").lower() in ("1", "true"):
            allowed |= {
                "ANTHROPIC_FOUNDRY_API_KEY",
                "ANTHROPIC_FOUNDRY_RESOURCE",
                "ANTHROPIC_FOUNDRY_BASE_URL",
                "AZURE_TENANT_ID",
                "AZURE_CLIENT_ID",
                "AZURE_CLIENT_SECRET",
            }
    elif program == "agy":
        allowed |= _GOOGLE | {
            "GOOGLE_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "ANTIGRAVITY_API_KEY",
            "AGY_API_KEY",
            "AGY_HOME",
        }
    return {
        name: value for name, value in os.environ.items() if name.upper() in allowed
    }
