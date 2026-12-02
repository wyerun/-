"""Еталонні поведінкові профілі користувачів та їх база (JSON)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import config as cfg
from .features import FEATURE_NAMES, TTEST_SAMPLES, transform
from .stats_methods import (describe, mahalanobis, redundant_features,
                            shrunk_covariance)


@dataclass
class UserProfile:
    name: str
    created: str
    n_sessions: int
    active: List[int]            # індекси ознак, що використовуються
    mean: List[float]            # μ у перетвореному просторі ознак
    inv_cov: List[List[float]]   # Σ⁻¹ (для активних ознак)
    threshold: float             # поріг прийняття рішення
    loo_distances: List[float]   # відстані «виключи-одну» для навчальних сесій
    raw_mean: List[float]        # статистики ознак у вихідних одиницях
    raw_var: List[float]
    raw_cv: List[float]
    reference: Dict[str, List[float]] = field(default_factory=dict)

    def distance(self, vec: np.ndarray) -> float:
        z = transform(vec)[self.active]
        return mahalanobis(z, np.array(self.mean), np.array(self.inv_cov))


def _fit(z: np.ndarray):
    mu = z.mean(axis=0)
    inv = np.linalg.pinv(shrunk_covariance(z))
    return mu, inv


def build_profile(name: str, vectors: List[np.ndarray],
                  samples: List[Dict[str, np.ndarray]]) -> UserProfile:
    """Формує еталонний профіль за векторами ознак кількох сесій."""
    if len(vectors) < 3:
        raise ValueError("Для формування профілю потрібно щонайменше 3 сесії")
    x = np.vstack(vectors)
    z = transform(x)
    drop = redundant_features(z) if len(z) > 3 else []
    # ознаки з нульовою дисперсією також виключаються
    drop += [i for i in range(z.shape[1]) if z[:, i].std() < 1e-12 and i not in drop]
    active = [i for i in range(z.shape[1]) if i not in drop]
    za = z[:, active]

    # порогова відстань за схемою «виключи-одну» (leave-one-out)
    loo = []
    for i in range(len(za)):
        rest = np.delete(za, i, axis=0)
        mu_i, inv_i = _fit(rest)
        loo.append(mahalanobis(za[i], mu_i, inv_i))
    loo = np.array(loo)
    # робастна оцінка порогу: медіана та медіанне абсолютне відхилення (MAD)
    med = np.median(loo)
    mad = 1.4826 * np.median(np.abs(loo - med))
    threshold = float(med + cfg.THRESHOLD_K * max(mad, 0.1 * med))

    mu, inv = _fit(za)
    d = describe(x)

    rng = np.random.default_rng(0)
    reference = {}
    for key in TTEST_SAMPLES:
        pooled = np.concatenate([s[key] for s in samples if key in s and len(s[key])])\
            if samples else np.zeros(0)
        if pooled.size > cfg.REFERENCE_SAMPLE_SIZE:
            pooled = rng.choice(pooled, cfg.REFERENCE_SAMPLE_SIZE, replace=False)
        reference[key] = pooled.round(5).tolist()

    return UserProfile(
        name=name, created=datetime.now().strftime("%Y-%m-%d %H:%M"),
        n_sessions=len(vectors), active=active, mean=mu.tolist(),
        inv_cov=inv.tolist(), threshold=threshold, loo_distances=loo.tolist(),
        raw_mean=d["mean"].tolist(), raw_var=d["var"].tolist(),
        raw_cv=d["cv"].tolist(), reference=reference)


class ProfileDatabase:
    """База еталонних профілів, що зберігається у JSON-файлі."""

    def __init__(self, path: Path = cfg.PROFILES_FILE):
        self.path = Path(path)
        self.profiles: Dict[str, UserProfile] = {}
        self.load()

    def load(self) -> None:
        self.profiles = {}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("profiles", []):
                self.profiles[item["name"]] = UserProfile(**item)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "features": FEATURE_NAMES,
                "profiles": [asdict(p) for p in self.profiles.values()]}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                             encoding="utf-8")

    def add(self, profile: UserProfile) -> None:
        self.profiles[profile.name] = profile
        self.save()

    def remove(self, name: str) -> None:
        self.profiles.pop(name, None)
        self.save()

    def get(self, name: str) -> Optional[UserProfile]:
        return self.profiles.get(name)

    def names(self) -> List[str]:
        return sorted(self.profiles)
