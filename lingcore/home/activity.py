"""Track in-flight work for one Home on its host event loop."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class HomeActivity:
    """The host may briefly close admission after observing an idle service."""

    turns: int = 0
    deliveries: int = 0
    paused_until: float = 0.0

    @contextmanager
    def admit(self, *, delivery: bool = False) -> Iterator[bool]:
        if time.monotonic() < self.paused_until:
            yield False
            return
        if delivery:
            self.deliveries += 1
        else:
            self.turns += 1
        try:
            yield True
        finally:
            if delivery:
                self.deliveries -= 1
            else:
                self.turns -= 1
