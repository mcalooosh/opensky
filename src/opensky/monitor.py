"""Global input watching: the summon hotkey, Esc-Esc to stop, and "the user took over".

The user always comes first. When they move the mouse or type while a task
runs, OpenSky pauses and carries on once they have been quiet for a moment.
Pressing Esc twice stops the task.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Callable, Iterator

ESC_WINDOW = 1.0  # seconds between the two Esc presses
MOUSE_SLACK = 40  # pixels the cursor may drift before it counts as the user's
RESUME_AFTER = 1.5  # seconds of quiet before the agent carries on


class InputMonitor:
    def __init__(
        self,
        hotkey: str,
        executor,
        on_hotkey: Callable[[], None],
        on_stop: Callable[[str], None],
        on_takeover: Callable[[float], None] = lambda seconds: None,
        mouse_interrupt: bool = True,
    ):
        self.hotkey = hotkey
        self.executor = executor
        self.on_hotkey = on_hotkey
        self.on_stop = on_stop
        self.on_takeover = on_takeover
        self.mouse_interrupt = mouse_interrupt
        self.armed = False
        self._baseline: tuple[int, int] | None = None
        self._last_esc = 0.0
        self._hotkey = None
        self._kb = None
        self._mouse = None

    def start(self) -> None:
        from pynput import keyboard, mouse

        self._hotkey = keyboard.HotKey(keyboard.HotKey.parse(self.hotkey), self.on_hotkey)

        def on_release(key, injected=False):
            if not injected:
                self._hotkey.release(self._kb.canonical(key))

        self._kb = keyboard.Listener(on_press=self._on_press, on_release=on_release)
        self._kb.daemon = True
        self._kb.start()

        if self.mouse_interrupt:
            self._mouse = mouse.Listener(on_move=self._on_move, on_click=self._on_click)
            self._mouse.daemon = True
            self._mouse.start()

    def stop(self) -> None:
        for listener in (self._kb, self._mouse):
            if listener is not None:
                listener.stop()

    def arm(self) -> None:
        """Start watching for the user (a task is running)."""
        try:
            self._baseline = self.executor.cursor()
        except Exception:
            self._baseline = None
        self.executor.last_pos = None
        self.armed = True

    def disarm(self) -> None:
        self.armed = False

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Look away while the user answers a review, then watch again: the task goes on after a Deny too."""
        self.disarm()
        try:
            yield
        finally:
            self.arm()

    def _is_user(self, injected: bool) -> bool:
        """Input from a person while a task runs; OpenSky's own clicks and keys are injected."""
        return self.armed and not injected and not self.executor.agent_is_busy()

    def _on_press(self, key, injected=False) -> None:
        if injected:
            return
        if getattr(key, "name", None) == "esc":
            now = time.monotonic()
            if self.armed and now - self._last_esc < ESC_WINDOW:
                self.on_stop("Esc pressed twice")
            self._last_esc = now
        elif self.mouse_interrupt and self._is_user(injected):
            self.on_takeover(RESUME_AFTER)
        if self._hotkey is not None and self._kb is not None:
            self._hotkey.press(self._kb.canonical(key))

    def _on_move(self, x: int, y: int, injected=False) -> None:
        if not self._is_user(injected):
            return
        ref = self.executor.last_pos or self._baseline
        if ref is None:
            self._baseline = (x, y)
            return
        if math.dist(ref, (x, y)) > MOUSE_SLACK:
            self._baseline = (x, y)
            self.executor.last_pos = None
            self.on_takeover(RESUME_AFTER)

    def _on_click(self, x: int, y: int, _button, pressed: bool, injected=False) -> None:
        if pressed and self._is_user(injected):
            self.on_takeover(RESUME_AFTER)
