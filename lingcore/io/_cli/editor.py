"""Terminal editor helpers."""

from __future__ import annotations

import asyncio
import glob
import os
from collections.abc import AsyncGenerator, Iterator

from prompt_toolkit.application import get_app
from prompt_toolkit.buffer import Buffer, CompletionState
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_completions
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.menus import CompletionsMenuControl
from prompt_toolkit.mouse_events import MouseButton, MouseEvent, MouseEventType

from lingcore.io._cli.definitions import (
    _ARGUMENT_COMMANDS,
    _COMMAND_META,
    _COMMANDS,
    _RESERVED_COMMANDS,
    _SHIFT_ENTER_SEQUENCES,
)
from lingcore.plugins.commands import CommandCatalog


def _completions(
    text: str, at_line_start: bool, commands: CommandCatalog | None = None
) -> list[str]:
    """Readline candidates: slash commands at line start, ``@`` file paths."""
    if text.startswith("/") and at_line_start:
        names = [*_COMMANDS, "/plan"] + (
            [
                c.qualified_name
                for c in commands.commands
                if c.qualified_name not in _RESERVED_COMMANDS
            ]
            if commands
            else []
        )
        return [command for command in dict.fromkeys(names) if command.startswith(text)]
    if text.startswith("@"):
        prefix = text[1:]
        expanded = os.path.expanduser(prefix)
        out = []
        for match in sorted(glob.glob(glob.escape(expanded) + "*"))[:200]:
            # Keep the user's own spelling (e.g. "~/") in front of the match.
            shown = prefix + match[len(expanded) :]
            out.append("@" + shown + ("/" if os.path.isdir(match) else ""))
        return out
    return []


class _InputCompleter(Completer):
    """Complete slash commands at line start and ``@`` attachment paths."""

    def __init__(
        self, commands: CommandCatalog | None = None, *, words: list[str] | None = None
    ) -> None:
        self.words = words
        self.commands = commands
        self._metadata = (
            {c.qualified_name: c.description for c in commands.commands}
            if commands
            else {}
        )

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterator[Completion]:
        word = document.get_word_before_cursor(WORD=True)
        if not word.startswith(("/", "@")):
            return
        at_line_start = document.text_before_cursor == word
        if self.words is not None and word.startswith("/"):
            matches = [
                name for name in self.words if at_line_start and name.startswith(word)
            ]
        else:
            matches = _completions(word, at_line_start, self.commands)
        for candidate in matches:
            yield Completion(
                candidate,
                start_position=-len(word),
                display_meta=(
                    self._metadata.get(candidate, "")
                    if candidate not in _COMMANDS
                    else ""
                )
                or _COMMAND_META.get(candidate, ""),
            )

    async def get_completions_async(
        self, document: Document, complete_event: CompleteEvent
    ) -> AsyncGenerator[Completion, None]:
        # A directory scan (especially on a mounted drive) must not block
        # keystrokes. Ordinary text and slash commands need no worker.
        candidates = self.get_completions(document, complete_event)
        if document.get_word_before_cursor(WORD=True).startswith("@"):
            candidates = iter(await asyncio.to_thread(list, candidates))
        for candidate in candidates:
            yield candidate


def _accept_completion(
    buffer: Buffer, chosen: Completion, commands: CommandCatalog | None
) -> None:
    buffer.complete_state = None
    name = chosen.text
    if not name.startswith("/") or buffer.text != name:
        return
    template = commands.match(name, reserved=_RESERVED_COMMANDS) if commands else None
    if name in _ARGUMENT_COMMANDS or (template and template.accepts_arguments):
        buffer.insert_text(" ")
    else:
        buffer.validate_and_handle()


# Leave normal terminal selection and scrolling alone outside the slash menu.
_slash_menu_open = has_completions & Condition(
    lambda: get_app().current_buffer.text.startswith("/")
)


class _CommandMenuControl(CompletionsMenuControl):
    def __init__(self, commands: CommandCatalog) -> None:
        self.commands = commands

    def mouse_handler(self, mouse_event: MouseEvent) -> None:
        if mouse_event.event_type != MouseEventType.MOUSE_UP:
            super().mouse_handler(mouse_event)
            return
        buffer = get_app().current_buffer
        state = buffer.complete_state
        index = mouse_event.position.y
        if (
            mouse_event.button == MouseButton.LEFT
            and state
            and 0 <= index < len(state.completions)
        ):
            buffer.go_to_completion(index)
            _accept_completion(buffer, state.completions[index], self.commands)


def _input_key_bindings(commands: CommandCatalog | None = None) -> KeyBindings:
    for sequence in _SHIFT_ENTER_SEQUENCES:
        ANSI_SEQUENCES[sequence] = (Keys.Escape, Keys.ControlM)
    bindings = KeyBindings()

    @bindings.add("enter")
    def _submit(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        state = buffer.complete_state
        chosen = state.current_completion if state else None
        if (
            chosen is None
            and buffer.completer
            and buffer.text.startswith("/")
            and len(buffer.text) > 1
            and buffer.text not in _RESERVED_COMMANDS
            and buffer.cursor_position == len(buffer.text)
            and not any(ch.isspace() for ch in buffer.text)
        ):
            # Enter can arrive before the asynchronous menu opens. Resolving a
            # bare slash prefix here is synchronous and never scans file paths.
            matches = list(
                buffer.completer.get_completions(buffer.document, CompleteEvent())
            )
            if matches and all(match.text != buffer.text for match in matches):
                # With no highlighted row, an ambiguous prefix is not a
                # message to forward to the Home model. Let the user choose.
                if len(matches) > 1:
                    buffer.complete_state = CompletionState(buffer.document, matches)
                    buffer.go_to_completion(0)
                    return
                chosen = matches[0]
                buffer.apply_completion(chosen)
        if chosen is not None:
            _accept_completion(buffer, chosen, commands)
            return
        if buffer.document.text_before_cursor.endswith("\\"):
            buffer.delete_before_cursor(1)
            buffer.insert_text("\n")
            return
        buffer.validate_and_handle()

    @bindings.add("escape", "enter")  # Alt+Enter, and Shift+Enter (see above)
    @bindings.add("c-j")
    def _newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("c-c")
    def _clear_or_quit(event: KeyPressEvent) -> None:
        buffer = event.current_buffer
        if buffer.text:
            buffer.reset()
        else:
            event.app.exit(exception=KeyboardInterrupt())

    return bindings


def _continuation(
    width: int, line_number: int, is_soft_wrap: int
) -> StyleAndTextTuples:
    return [("class:continuation", " " * width if is_soft_wrap else "· ")]
