"""Генератор модельних сесій роботи з мишею (для тестування модуля).

Траєкторія руху будується за моделлю мінімального ривка (minimum-jerk)
вздовж кривої Безьє; тривалість руху визначається законом Фіттса.
Кожен «віртуальний користувач» має власні параметри моторної поведінки."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .collector import MouseEvent, MOVE, PRESS, RELEASE, SCROLL


@dataclass
class UserModel:
    name: str
    fitts_a: float        # постійна складова часу руху, с
    fitts_b: float        # нахил закону Фіттса, с/біт
    curvature: float      # відхилення траєкторії від прямої (частка відстані)
    tremor: float         # амплітуда тремору, пікс
    overshoot: float      # імовірність корекційного субруху
    click_mu: float       # середня тривалість кліку, с
    click_sd: float
    pause_mu: float       # середня пауза перед кліком, с
    scroll_p: float       # імовірність прокручування між рухами
    rate_hz: float        # частота подій руху, Гц
    side: float           # переважний бік вигину траєкторії (-1..1)


def random_user(name: str, rng: np.random.Generator) -> UserModel:
    return UserModel(
        name=name,
        fitts_a=rng.uniform(0.10, 0.30), fitts_b=rng.uniform(0.08, 0.20),
        curvature=rng.uniform(0.02, 0.18), tremor=rng.uniform(0.3, 2.0),
        overshoot=rng.uniform(0.05, 0.45), click_mu=rng.uniform(0.07, 0.16),
        click_sd=rng.uniform(0.01, 0.04), pause_mu=rng.uniform(0.08, 0.40),
        scroll_p=rng.uniform(0.0, 0.25), rate_hz=rng.uniform(90, 130),
        side=rng.uniform(-1, 1))


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _movement(p0, p1, duration, u: UserModel, rng, t0):
    n = max(int(duration * u.rate_hz * rng.uniform(0.9, 1.1)), 6)
    s = _min_jerk(n)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    sign = 1 if rng.random() < (u.side + 1) / 2 else -1
    ctrl = (p0 + p1) / 2 + normal * sign * u.curvature * np.linalg.norm(d) * rng.normal(1, 0.3)
    pts = ((1 - s)[:, None] ** 2 * p0 + 2 * ((1 - s) * s)[:, None] * ctrl
           + (s ** 2)[:, None] * p1)
    pts += rng.normal(0, u.tremor, pts.shape)
    t = t0 + np.cumsum(np.full(n, duration / n) * rng.uniform(0.7, 1.3, n))
    return t, pts


def generate_session(u: UserModel, rng: np.random.Generator, n_moves: int = 40,
                     screen=(1920, 1080), day_factor: float = None) -> List[MouseEvent]:
    """Моделює одну сесію: n_moves прицільних рухів із кліками."""
    if day_factor is None:            # добова варіативність темпу роботи
        day_factor = rng.lognormal(0, 0.07)
    events: List[MouseEvent] = []
    t = 0.0
    pos = np.array([screen[0] / 2, screen[1] / 2])
    for _ in range(n_moves):
        target = np.array([rng.uniform(40, screen[0] - 40), rng.uniform(40, screen[1] - 40)])
        width = rng.uniform(20, 80)
        dist = np.linalg.norm(target - pos)
        dur = (u.fitts_a + u.fitts_b * np.log2(dist / width + 1)) * day_factor
        aim = target
        if rng.random() < u.overshoot:                   # перельот і корекція
            aim = target + (target - pos) / (dist + 1e-9) * rng.uniform(10, 40)
        ts, pts = _movement(pos, aim, dur, u, rng, t)
        for ti, (x, y) in zip(ts, pts):
            events.append(MouseEvent(MOVE, float(ti), int(round(x)), int(round(y))))
        t = ts[-1]
        if aim is not target:
            t += rng.uniform(0.05, 0.12)
            ts, pts = _movement(aim, target, 0.18 * day_factor, u, rng, t)
            for ti, (x, y) in zip(ts, pts):
                events.append(MouseEvent(MOVE, float(ti), int(round(x)), int(round(y))))
            t = ts[-1]
        pos = target
        t += max(rng.normal(u.pause_mu, u.pause_mu * 0.3), 0.01) * day_factor
        events.append(MouseEvent(PRESS, t, int(pos[0]), int(pos[1]), "left"))
        t += max(rng.normal(u.click_mu, u.click_sd), 0.03)
        events.append(MouseEvent(RELEASE, t, int(pos[0]), int(pos[1]), "left"))
        t += rng.uniform(0.35, 1.2)                      # «читання» між діями
        if rng.random() < u.scroll_p:
            for _ in range(rng.integers(1, 5)):
                t += rng.uniform(0.03, 0.12)
                events.append(MouseEvent(SCROLL, t, int(pos[0]), int(pos[1]), "", 0, -1))
            t += rng.uniform(0.3, 0.8)
    return events
