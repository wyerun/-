"""Збір подій маніпулятора миші за допомогою бібліотеки pynput."""
from __future__ import annotations

import csv
import threading
import time
from dataclasses import dataclass, astuple
from pathlib import Path
from typing import Callable, List, Optional

# Типи подій
MOVE, PRESS, RELEASE, SCROLL = "move", "press", "release", "scroll"


@dataclass
class MouseEvent:
    """Одна подія миші: тип, час, координати, кнопка, прокрутка."""
    kind: str
    t: float
    x: int
    y: int
    button: str = ""
    dx: int = 0
    dy: int = 0


class MouseCollector:
    """Реєструє події миші у фоновому потоці (pynput.mouse.Listener)."""

    def __init__(self, on_event: Optional[Callable[[MouseEvent], None]] = None):
        self.events: List[MouseEvent] = []
        self._on_event = on_event
        self._listener = None
        self._lock = threading.Lock()
        self._t0 = 0.0

    # --- обробники pynput ---
    def _push(self, ev: MouseEvent) -> None:
        with self._lock:
            self.events.append(ev)
        if self._on_event:
            self._on_event(ev)

    def _now(self) -> float:
        return time.perf_counter() - self._t0

    def _on_move(self, x, y):
        self._push(MouseEvent(MOVE, self._now(), int(x), int(y)))

    def _on_click(self, x, y, button, pressed):
        kind = PRESS if pressed else RELEASE
        self._push(MouseEvent(kind, self._now(), int(x), int(y), button.name))

    def _on_scroll(self, x, y, dx, dy):
        self._push(MouseEvent(SCROLL, self._now(), int(x), int(y), "", int(dx), int(dy)))

    # --- керування записом ---
    def start(self) -> None:
        from pynput import mouse  # імпорт тут, щоб модуль працював і без дисплея
        self.events = []
        self._t0 = time.perf_counter()
        self._listener = mouse.Listener(on_move=self._on_move,
                                        on_click=self._on_click,
                                        on_scroll=self._on_scroll)
        self._listener.start()

    def stop(self) -> List[MouseEvent]:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        with self._lock:
            return list(self.events)

    @property
    def running(self) -> bool:
        return self._listener is not None


def save_events(events: List[MouseEvent], path: Path) -> None:
    """Зберігає сесію у CSV-файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "t", "x", "y", "button", "dx", "dy"])
        for ev in events:
            w.writerow(astuple(ev))


def load_events(path: Path) -> List[MouseEvent]:
    """Завантажує сесію з CSV-файлу."""
    events = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            events.append(MouseEvent(row["kind"], float(row["t"]), int(float(row["x"])),
                                     int(float(row["y"])), row["button"],
                                     int(row["dx"] or 0), int(row["dy"] or 0)))
    return events
