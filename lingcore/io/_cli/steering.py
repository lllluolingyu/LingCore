"""Keep one cancellable input editor under the running transcript."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.patch_stdout import patch_stdout

from lingcore.io._cli.presentation import _duration

if TYPE_CHECKING:
    from lingcore.io.cli import CLIFrontend


class TurnEditor:
    """The main editor lends stdin to confirmations and keeps unsent drafts."""

    def __init__(self, cli: CLIFrontend, steer: Callable[[], bool]) -> None:
        self.cli = cli
        self.steer = steer
        self.task: asyncio.Task[None] | None = None
        self.progress: list[str] = []
        self.closed = False
        self.submitted = False

    def start(self) -> None:
        if not self.closed and not self.submitted and self.cli._pending_submit is None:
            self.task = asyncio.create_task(self.read())

    async def pause(self) -> None:
        task, self.task = self.task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # Enter can reach the prompt's accept handler just before an
            # approval takes stdin. _read_message saved that line for us.
            if (
                not self.closed
                and not self.submitted
                and self.cli._pending_submit
                and self.cli._pending_submit.strip()
            ):
                self.submit(self.cli._pending_submit)

    def submit(self, line: str) -> None:
        self.cli._pending_submit = line
        self.submitted = True
        if not self.steer():
            self.cli.console.print(
                "[dim]Queued · waiting for the current step to finish[/]"
            )

    def refresh(self) -> None:
        if self.cli._main_prompt is not None:
            self.cli._main_prompt.app.invalidate()

    def preview(self, width: int) -> StyleAndTextTuples:
        cli = self.cli
        rows: StyleAndTextTuples = []
        if cli._segment_open and cli._pending.chunks:
            # Bound re-rendering cost even for a large unfinished code fence.
            tail = "".join(cli._pending.chunks[-256:])[-max(1, width * 4) :]
            rows.append(("", "\n".join(tail.splitlines()[-4:]) + "\n"))
        elif self.progress:
            for line in self.progress:
                rows.append(("", " ".join(line.split())[: max(1, width - 1)] + "\n"))
        elapsed = time.monotonic() - cli._working.started
        label = "writing" if cli._segment_open else cli._working.label
        rows.append(
            (
                "class:status.agent",
                f"● {label} · {_duration(elapsed)} · Ctrl-C to stop\n",
            )
        )
        return rows

    async def read(self) -> None:
        cli = self.cli
        main, _ = cli._sessions()
        main.app.erase_when_done = True
        main.refresh_interval = 0.4
        try:
            while True:
                line = await cli._read_message()
                if line.strip():
                    self.submit(line)
                    return
        except KeyboardInterrupt:
            if cli._request_stop is not None:
                cli._request_stop()
        except EOFError:
            # Ctrl-D closes input after this turn. A typed /exit remains
            # ordinary queued text that Stop can put back in the editor.
            cli._exit_after_turn = True
            self.submitted = True
        finally:
            main.app.erase_when_done = False
            main.refresh_interval = 0


@asynccontextmanager
async def during_turn(
    cli: CLIFrontend, steer: Callable[[], bool]
) -> AsyncIterator[None]:
    if not cli._rich_prompt:
        yield
        return
    cli._stop_live()
    editor = cli._steering = TurnEditor(cli, steer)
    try:
        # Rich writes completed blocks above the prompt. Only prompt_toolkit
        # draws the transient region, so its cursor and draft stay intact.
        with patch_stdout(raw=True):
            editor.start()
            try:
                yield
            finally:
                editor.closed = True
                await editor.pause()
    finally:
        cli._steering = None
