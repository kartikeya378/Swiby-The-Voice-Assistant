"""Global push-to-talk hotkey listener using pynput."""

from __future__ import annotations

from typing import Any, Callable

from pynput import keyboard


class PushToTalkListener:
    """Triggers callbacks when push-to-talk or hard-mute hotkeys are pressed."""

    def __init__(
        self,
        hotkey: str,
        on_trigger: Callable[[], None],
        is_busy: Callable[[], bool] | None = None,
        hard_mute_hotkey: str | None = None,
        on_hard_mute: Callable[[], None] | None = None,
    ) -> None:
        self._hotkey = hotkey
        self._on_trigger = on_trigger
        self._is_busy = is_busy
        self._hard_mute_hotkey = hard_mute_hotkey
        self._on_hard_mute = on_hard_mute
        self._listener: keyboard.GlobalHotKeys | None = None

    def _handle_press(self) -> None:
        if self._is_busy is not None and self._is_busy():
            return
        self._on_trigger()

    def _handle_hard_mute(self) -> None:
        if self._on_hard_mute is not None:
            self._on_hard_mute()

    def start(self) -> None:
        """Start listening globally for the push-to-talk (and optional hard-mute) hotkey."""
        if self._listener is not None:
            return
        bindings: dict[str, Callable[[], None]] = {self._hotkey: self._handle_press}
        if (
            self._hard_mute_hotkey
            and self._hard_mute_hotkey != self._hotkey
            and self._on_hard_mute is not None
        ):
            bindings[self._hard_mute_hotkey] = self._handle_hard_mute
        self._listener = keyboard.GlobalHotKeys(bindings)
        self._listener.start()

    def stop(self) -> None:
        """Stop the global hotkey listener."""
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def __enter__(self) -> PushToTalkListener:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()
