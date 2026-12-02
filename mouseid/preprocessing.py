"""Попередня обробка: очищення потоку подій та сегментація на штрихи."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from . import config as cfg
from .collector import MouseEvent, MOVE, PRESS, RELEASE, SCROLL


@dataclass
class Click:
    press_t: float
    release_t: float
    pause_before: float   # час від останнього руху до натискання, с

    @property
    def duration(self) -> float:
        return self.release_t - self.press_t


@dataclass
class Session:
    """Результат попередньої обробки однієї сесії."""
    strokes: List[np.ndarray] = field(default_factory=list)  # масиви (n, 3): t, x, y
    clicks: List[Click] = field(default_factory=list)
    scrolls: int = 0
    duration: float = 0.0
    raw_events: int = 0


def clean_events(events: List[MouseEvent]) -> List[MouseEvent]:
    """Сортує події за часом, видаляє дублікати та нульові переміщення."""
    events = sorted(events, key=lambda e: e.t)
    cleaned: List[MouseEvent] = []
    last_move = None
    for ev in events:
        if ev.kind == MOVE:
            if last_move is not None:
                same_pos = (ev.x, ev.y) == (last_move.x, last_move.y)
                too_close = ev.t - last_move.t < cfg.MIN_DT_S
                if same_pos or too_close:
                    continue
            last_move = ev
        cleaned.append(ev)
    return cleaned


def _finish_stroke(points: list, strokes: list) -> None:
    if len(points) < cfg.MIN_STROKE_POINTS:
        return
    arr = np.asarray(points, dtype=float)
    length = np.sum(np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2])))
    if length >= cfg.MIN_STROKE_LENGTH_PX:
        strokes.append(arr)


def segment(events: List[MouseEvent]) -> Session:
    """Ділить потік подій на штрихи (неперервні рухи) і виділяє кліки."""
    events = clean_events(events)
    s = Session(raw_events=len(events))
    if not events:
        return s
    s.duration = events[-1].t - events[0].t

    points: list = []
    last_move_t = None
    pending_press = None
    for ev in events:
        if ev.kind == MOVE:
            if last_move_t is not None and ev.t - last_move_t > cfg.STROKE_PAUSE_S:
                _finish_stroke(points, s.strokes)
                points = []
            points.append((ev.t, ev.x, ev.y))
            last_move_t = ev.t
        elif ev.kind == PRESS:
            _finish_stroke(points, s.strokes)   # натискання завершує штрих
            points = []
            pause = ev.t - last_move_t if last_move_t is not None else 0.0
            pending_press = (ev.t, pause)
        elif ev.kind == RELEASE and pending_press is not None:
            press_t, pause = pending_press
            if 0 < ev.t - press_t < 2.0:          # відкидаємо утримання (drag)
                s.clicks.append(Click(press_t, ev.t, min(pause, 2.0)))
            pending_press = None
        elif ev.kind == SCROLL:
            s.scrolls += 1
    _finish_stroke(points, s.strokes)
    return s
