"""Статистичні методи обробки інформації, що використовуються модулем."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

from . import config as cfg


def describe(samples: np.ndarray) -> Dict[str, np.ndarray]:
    """Середнє, дисперсія та коефіцієнт варіації по кожній ознаці."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 0:
        samples = samples.reshape(1, 1)
    elif samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("Вибірка має бути одновимірною або двовимірною")
    mean = samples.mean(axis=0)
    var = samples.var(axis=0, ddof=1) if len(samples) > 1 else np.zeros_like(mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(np.abs(mean) > 1e-12, np.sqrt(var) / np.abs(mean), 0.0)
    return {"mean": mean, "var": var, "cv": cv}


def shrunk_covariance(samples: np.ndarray, shrinkage: float = cfg.SHRINKAGE) -> np.ndarray:
    """Регуляризована коваріаційна матриця: (1-λ)·S + λ·diag(S).

    Регуляризація потрібна, бо кількість еталонних сесій (≈10) сумірна
    з розмірністю вектора ознак (16) і вибіркова матриця S вироджена."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 0:
        samples = samples.reshape(1, 1)
    elif samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("Вибірка має бути одновимірною або двовимірною")
    n_features = samples.shape[1]
    if len(samples) < 2:
        s = np.zeros((n_features, n_features), dtype=float)
    else:
        s = np.asarray(np.atleast_2d(np.cov(samples, rowvar=False, ddof=1)),
                       dtype=float)
        s = np.where(np.isfinite(s), s, 0.0)
    # нижня межа дисперсії: захист від ознак, що майже не змінювались
    # у навчальних сесіях (інакше відстань до нової сесії стає необмеженою)
    mean = samples.mean(axis=0) if len(samples) else np.zeros(n_features)
    floor = np.maximum((cfg.VAR_FLOOR_REL * np.abs(mean)) ** 2,
                       cfg.VAR_FLOOR_ABS)
    np.fill_diagonal(s, np.maximum(np.diag(s), floor))
    diag = np.diag(np.diag(s))
    cov = (1 - shrinkage) * s + shrinkage * diag
    cov += np.eye(len(cov)) * 1e-9 * max(np.trace(cov), 1.0)
    return cov


def mahalanobis(x: np.ndarray, mean: np.ndarray, inv_cov: np.ndarray) -> float:
    """Відстань Махаланобіса d = sqrt((x-μ)ᵀ Σ⁻¹ (x-μ))."""
    diff = np.asarray(x) - np.asarray(mean)
    return float(np.sqrt(max(diff @ inv_cov @ diff, 0.0)))


def correlation_matrix(samples: np.ndarray) -> np.ndarray:
    """Матриця коефіцієнтів кореляції Пірсона між ознаками."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 0:
        samples = samples.reshape(1, 1)
    elif samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    elif samples.ndim != 2:
        raise ValueError("Вибірка має бути одновимірною або двовимірною")
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.corrcoef(samples, rowvar=False)
    r = np.atleast_2d(r)
    return np.nan_to_num(r)


def redundant_features(samples: np.ndarray, level: float = cfg.CORR_DROP_LEVEL) -> List[int]:
    """Індекси ознак, що сильно корелюють (|r| > level) з попередніми ознаками."""
    r = correlation_matrix(samples)
    drop = []
    for j in range(r.shape[1]):
        if any(abs(r[i, j]) > level for i in range(j) if i not in drop):
            drop.append(j)
    return drop


def welch_t_test(sample: np.ndarray, reference: np.ndarray) -> Tuple[float, float]:
    """t-критерій Стьюдента (варіант Велча) для двох незалежних вибірок."""
    sample = np.asarray(sample, dtype=float).ravel()
    reference = np.asarray(reference, dtype=float).ravel()
    sample = sample[np.isfinite(sample)]
    reference = reference[np.isfinite(reference)]
    if sample.size < 3 or reference.size < 3:
        return 0.0, 1.0
    if sample.std() == 0 and reference.std() == 0:
        return 0.0, 1.0
    t, p = stats.ttest_ind(sample, reference, equal_var=False)
    return float(np.nan_to_num(t)), float(np.nan_to_num(p, nan=1.0))


def t_test_agreement(samples: Dict[str, np.ndarray], reference: Dict[str, list],
                     alpha: float = cfg.TTEST_ALPHA) -> Tuple[float, Dict[str, Tuple[float, float]]]:
    """Частка характеристик, для яких H0 (рівність середніх) не відхиляється."""
    results = {}
    for key, ref in reference.items():
        if key in samples:
            results[key] = welch_t_test(samples[key], np.asarray(ref))
    if not results:
        return 0.0, results
    agree = sum(1 for _, p in results.values() if p >= alpha)
    return agree / len(results), results
