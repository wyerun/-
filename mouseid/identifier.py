"""Прийняття рішення: ідентифікація та верифікація користувача."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import config as cfg
from .collector import MouseEvent
from .features import extract_features, stroke_samples
from .preprocessing import segment
from .profiles import ProfileDatabase, build_profile
from .stats_methods import t_test_agreement


@dataclass
class Decision:
    user: Optional[str]                 # ідентифікований користувач або None
    best_match: Optional[str]           # найближчий профіль
    distance: float
    threshold: float
    agreement: float                    # частка узгоджених ознак за t-критерієм
    accepted: bool
    distances: Dict[str, float] = field(default_factory=dict)
    t_tests: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        """Умовна впевненість 0..1: 1 при d=0, 0 при d ≥ 2·поріг."""
        if self.threshold <= 0:
            return 0.0
        return float(np.clip(1 - self.distance / (2 * self.threshold), 0, 1))


def analyse(events: List[MouseEvent]):
    """Попередня обробка + ознаки + вибірки рівня штриха для однієї сесії."""
    session = segment(events)
    vec = extract_features(session)
    return vec, stroke_samples(session), session


class Identifier:
    def __init__(self, db: ProfileDatabase):
        self.db = db

    def enroll(self, name: str, sessions: List[List[MouseEvent]]):
        vectors, samples = [], []
        for events in sessions:
            vec, smp, _ = analyse(events)
            vectors.append(vec)
            samples.append(smp)
        profile = build_profile(name, vectors, samples)
        self.db.add(profile)
        return profile

    def _decide(self, name: str, vec, samples) -> Tuple[float, float, float, dict]:
        p = self.db.get(name)
        d = p.distance(vec)
        agreement, tt = t_test_agreement(samples, p.reference)
        return d, p.threshold, agreement, tt

    def identify(self, events: List[MouseEvent] = None, vec=None, samples=None) -> Decision:
        """Режим 1:N — пошук найближчого профілю з перевіркою порогу."""
        if not self.db.profiles:
            raise RuntimeError("База профілів порожня")
        if vec is None:
            vec, samples, _ = analyse(events)
        dists = {n: p.distance(vec) for n, p in self.db.profiles.items()}
        # нормована відстань: d / поріг (профілі мають різні пороги)
        best = min(dists, key=lambda n: dists[n] / self.db.get(n).threshold)
        d, thr, agr, tt = self._decide(best, vec, samples)
        ok = d <= thr and agr >= cfg.TTEST_MIN_AGREEMENT
        return Decision(best if ok else None, best, d, thr, agr, ok, dists, tt)

    def verify(self, claimed: str, events: List[MouseEvent] = None,
               vec=None, samples=None) -> Decision:
        """Режим 1:1 — підтвердження заявленої особи."""
        if self.db.get(claimed) is None:
            raise KeyError(f"Профіль «{claimed}» не знайдено")
        if vec is None:
            vec, samples, _ = analyse(events)
        d, thr, agr, tt = self._decide(claimed, vec, samples)
        ok = d <= thr and agr >= cfg.TTEST_MIN_AGREEMENT
        return Decision(claimed if ok else None, claimed, d, thr, agr, ok,
                        {claimed: d}, tt)
