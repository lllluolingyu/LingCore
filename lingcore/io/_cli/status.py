"""Temporary session view shared by both interactive terminals."""

from __future__ import annotations

from textwrap import fill

from prompt_toolkit.application import Application, get_app
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import (
    Dimension,
    FormattedTextControl,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.containers import HorizontalAlign, VerticalAlign
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import Frame

from lingcore.session_commands import SessionStatus


def _lines(status: SessionStatus, width: int) -> StyleAndTextTuples:
    width = max(6, min(66, width - 6))
    filled = min(width, max(0, round(status.fraction * width)))
    at_limit = status.tokens >= (
        status.compact_tokens or status.max_tokens
    ) or status.messages >= (status.compact_messages or status.max_messages)
    accent = "class:warning" if at_limit else "class:meter"
    model, profile, session, runtime = (
        "".join(ch if ch.isprintable() else " " for ch in label)
        for label in (
            status.model,
            status.profile,
            status.session or "",
            status.runtime,
        )
    )
    meta = "  ·  ".join(filter(None, (profile, session)))
    if meta:
        separator = "  ·  " if get_cwidth(model + "  ·  " + meta) <= width else "\n"
        meta = separator + meta
    marker = status.compact_fraction

    def beside(text: str, value: str) -> str:
        return (
            "  ·  " if get_cwidth(text + "  ·  " + value) <= width else "\n"
        ) + value

    bar = "━" * filled + "─" * (width - filled)
    # Keep one column for the threshold, even when usage has passed it.
    gauge: StyleAndTextTuples = []
    tick = None if marker is None else min(width - 1, max(0, round(width * marker)))
    for i, ch in enumerate(bar):
        if i == tick:
            gauge.append(("class:marker", "┃"))
        else:
            gauge.append((accent if i < filled else "class:track", ch))
    # Keep model and profile names literal, including markup-like characters.
    lines: StyleAndTextTuples = [
        ("bold", model),
        ("class:muted", meta),
        ("class:muted", f"\n{runtime}" if runtime else ""),
        ("bold", "\n\nContext usage  "),
        (accent, f"{status.fraction:.1%}"),
        (
            "",
            beside(
                f"Context usage  {status.fraction:.1%}",
                f"{status.tokens:,} / {status.max_tokens:,} tokens",
            )
            + "\n",
        ),
        *gauge,
    ]
    if marker is not None and status.compact_tokens is not None:
        label = f"┃ Auto-compact at {marker:.1%}"
        lines.extend(
            [
                ("class:marker", "\n" + label),
                ("", beside(label, f"{status.compact_tokens:,} tokens")),
                (accent, "\n" + fill(status.headroom, width, break_on_hyphens=False)),
            ]
        )
    else:
        lines.append(
            (
                "",
                f"\n{status.remaining:,} tokens left"
                + beside(f"{status.remaining:,} tokens left", "Auto-compact off"),
            )
        )
    lines.extend(
        [
            ("class:muted", f"\n{status.source}"),
            (
                "",
                f"\n{status.messages:,} / {status.max_messages:,} messages · {status.tools:,} tools",
            ),
            ("bold", "\n\nCache hits"),
        ]
    )
    if rates := status.cache_rates:
        for name, pct, counts in rates:
            lines.extend(
                [
                    ("", f"\n{name:<17}"),
                    ("bold", f"{pct:>6}"),
                    ("class:muted", beside(f"{name:<17}{pct:>6}", counts)),
                ]
            )
    else:
        lines.append(("class:muted", "  ·  No measured request yet"))
    if status.compaction_count is not None:
        lines.extend(
            [
                ("bold", "\n\nCompactions    "),
                ("", f"{status.compaction_count:,}"),
            ]
        )
        if status.last_compaction:
            lines.append(
                ("", "\nLast compact" + beside("Last compact", status.last_compaction))
            )
    return lines


async def show_status(status: SessionStatus) -> None:
    """Use the alternate screen so closing restores the original scrollback."""
    keys = KeyBindings()
    line = 0

    @keys.add("escape", eager=True)
    @keys.add("enter")
    @keys.add("q")
    @keys.add("c-c")
    @keys.add("c-d")
    def back(event: KeyPressEvent) -> None:
        event.app.exit()

    def content() -> StyleAndTextTuples:
        return _lines(status, get_app().output.get_size().columns)

    @keys.add("up")
    @keys.add("down")
    def scroll(event: KeyPressEvent) -> None:
        nonlocal line
        last = sum(part[1].count("\n") for part in content())
        line = min(
            last, max(0, line + (1 if event.key_sequence[0].key == "down" else -1))
        )

    body = Window(
        FormattedTextControl(
            content,
            focusable=True,
            show_cursor=False,
            get_cursor_position=lambda: Point(x=0, y=line),
        ),
        wrap_lines=True,
        height=Dimension(min=1, preferred=16),
    )
    hint = Window(
        FormattedTextControl(
            [
                ("class:meter", "Esc"),
                ("", "  Back to chat     "),
                ("class:muted", "↑ ↓  Scroll"),
            ]
        ),
        height=1,
    )
    panel = Frame(
        VSplit([Window(width=2), HSplit([body, hint], padding=1), Window(width=2)]),
        title=" Session status ",
        width=Dimension(max=72, preferred=72),
        height=Dimension(max=20, preferred=20),
    )
    layout = HSplit(
        [VSplit([panel], align=HorizontalAlign.CENTER)], align=VerticalAlign.CENTER
    )
    app: Application[None] = Application(
        layout=Layout(layout, focused_element=body),
        full_screen=True,
        key_bindings=keys,
        erase_when_done=True,
        style=Style.from_dict(
            {
                "frame.border": "ansibrightblack",
                "frame.label": "bold ansicyan",
                "meter": "bold ansicyan",
                "marker": "bold ansiyellow",
                "warning": "bold ansiyellow",
                "track": "ansibrightblack",
                "muted": "italic",
            }
        ),
    )
    app.ttimeoutlen = 0.08
    await app.run_async(handle_sigint=False)
