"""Bundled search configuration shared with offline diagnostics."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

API_KEY_ENVS = {"exa": "EXA_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}


class SearchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["searxng", "exa", "deepseek"] = "searxng"
    confirm_queries: bool = Field(default=False, strict=True)
    searxng_url: str = ""
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    max_bytes: int = Field(default=1_048_576, ge=1024, le=2_097_152, strict=True)
    timeout: float = Field(default=20, ge=1, le=60)
