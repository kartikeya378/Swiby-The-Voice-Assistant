"""Tests for PushToTalkListener busy guard and lifecycle."""

from __future__ import annotations

from unittest.mock import patch

from core.hotkey import PushToTalkListener


class _FakeGlobalHotKeys:
    def __init__(self, mapping: dict[str, object]) -> None:
        self.mapping = mapping
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


def test_push_to_talk_triggers_only_when_not_busy() -> None:
    triggers: list[str] = []
    busy = False

    with patch("core.hotkey.keyboard.GlobalHotKeys", _FakeGlobalHotKeys):
        with PushToTalkListener(
            "<ctrl>+<alt>+s",
            on_trigger=lambda: triggers.append("fired"),
            is_busy=lambda: busy,
        ) as listener:
            listener._handle_press()
            busy = True
            listener._handle_press()
            busy = False
            listener._handle_press()

    assert triggers == ["fired", "fired"]
