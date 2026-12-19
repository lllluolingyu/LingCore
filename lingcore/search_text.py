"""Literal matching shared by private, local search tools."""

import unicodedata


def search_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold()
