"""Обчислення кінематичних характеристик та формування вектора ознак."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import config as cfg
from .preprocessing import Session

# Структура вектора ознак (16 компонент)
FEATURE_NAMES = [
    "v_mean",          # 0  середня швидкість, пікс/с
    "v_std",           # 1  СКВ швидкості
    "v_cv",            # 2  коефіцієнт варіації швидкості
    "a_mean",          # 3  середнє |прискорення|, пікс/с²
    "a_std",           # 4  СКВ прискорення
    "jerk_mean",       # 5  середній |ривок|, пікс/с³
    "curv_mean",       # 6  середня зміна напрямку, рад/крок
    "straight_mean",   # 7  коефіцієнт прямолінійності штриха
    "stroke_dur_mean", # 8  середня тривалість штриха, с
    "stroke_len_mean", # 9  середня довжина штриха, пікс
    "click_dur_mean",  # 10 середня тривалість кліку, с
    "click_dur_cv",    # 11 коефіцієнт варіації тривалості кліку
    "pause_click_mean",# 12 пауза між зупинкою та натисканням, с
    "scroll_rate",     # 13 кількість прокручувань за хвилину
    "dir_entropy",     # 14 нормована ентропія напрямків руху
    "r_v_curv",        # 15 коефіцієнт кореляції швидкість–кривизна
]

FEATURE_TITLES_UA = [
    "Середня швидкість", "СКВ швидкості", "КВ швидкості", "Середнє прискорення",
    "СКВ прискорення", "Середній ривок", "Середня кривизна", "Прямолінійність",
    "Тривалість штриха", "Довжина штриха", "Тривалість кліку", "КВ тривалості кліку",
    "Пауза перед кліком", "Частота прокручування", "Ентропія напрямків",
    "Кореляція v–кривизна",
]

# Ознаки рівня штриха, для яких застосовується t-критерій Стьюдента
TTEST_SAMPLES = ["v", "straight", "stroke_dur", "curv", "click_dur", "pause_click"]


def stroke_kinematics(stroke: np.ndarray) -> Dict[str, np.ndarray]:
    """Швидкість, прискорення, ривок і зміна напрямку для одного штриха."""
    t, x, y = stroke[:, 0], stroke[:, 1], stroke[:, 2]
    dt = np.maximum(np.diff(t), cfg.MIN_DT_S)
    dx, dy = np.diff(x), np.diff(y)
    dist = np.hypot(dx, dy)
    v = np.clip(dist / dt, 0, cfg.MAX_SPEED_PX_S)
    a = np.diff(v) / dt[1:] if len(v) > 1 else np.zeros(0)
    j = np.diff(a) / dt[2:] if len(a) > 1 else np.zeros(0)
    theta = np.arctan2(dy, dx)
    dtheta = np.abs((np.diff(theta) + np.pi) % (2 * np.pi) - np.pi)
    path = dist.sum()
    chord = np.hypot(x[-1] - x[0], y[-1] - y[0])
    return {
        "v": v, "a": a, "j": j, "dtheta": dtheta,
        "duration": t[-1] - t[0], "length": path,
        "straight": chord / path if path > 0 else 1.0,
        "direction": np.arctan2(y[-1] - y[0], x[-1] - x[0]),
    }


def _cv(arr: np.ndarray) -> float:
    m = np.mean(arr)
    return float(np.std(arr) / m) if m > 0 else 0.0


def _safe_mean(arr) -> float:
    arr = np.asarray(arr, dtype=float)
    return float(arr.mean()) if arr.size else 0.0


def stroke_samples(session: Session) -> Dict[str, np.ndarray]:
    """Вибірки значень на рівні окремих штрихів/кліків (для t-критерію)."""
    kin = [stroke_kinematics(s) for s in session.strokes]
    return {
        "v": np.array([k["v"].mean() for k in kin]),
        "straight": np.array([k["straight"] for k in kin]),
        "stroke_dur": np.array([k["duration"] for k in kin]),
        "curv": np.array([k["dtheta"].mean() if k["dtheta"].size else 0 for k in kin]),
        "click_dur": np.array([c.duration for c in session.clicks]),
        "pause_click": np.array([c.pause_before for c in session.clicks]),
    }


def extract_features(session: Session) -> np.ndarray:
    """Формує 16-вимірний вектор ознак сесії."""
    if len(session.strokes) < cfg.MIN_STROKES_PER_SESSION:
        raise ValueError(
            f"Недостатньо даних: {len(session.strokes)} штрихів "
            f"(потрібно щонайменше {cfg.MIN_STROKES_PER_SESSION})")
    kin = [stroke_kinematics(s) for s in session.strokes]
    v = np.concatenate([k["v"] for k in kin])
    a = np.abs(np.concatenate([k["a"] for k in kin]))
    j = np.abs(np.concatenate([k["j"] for k in kin]))
    dth = np.concatenate([k["dtheta"] for k in kin])
    # кореляція між швидкістю та кривизною траєкторії (у межах кожного штриха)
    v_pairs = np.concatenate([k["v"][1:] for k in kin])
    r = np.corrcoef(v_pairs, dth)[0, 1] if v_pairs.size > 2 and dth.std() > 0 else 0.0

    dirs = np.array([k["direction"] for k in kin])
    hist, _ = np.histogram(dirs, bins=8, range=(-np.pi, np.pi))
    p = hist[hist > 0] / hist.sum()
    entropy = float(-(p * np.log(p)).sum() / np.log(8))

    click_d = np.array([c.duration for c in session.clicks])
    pauses = np.array([c.pause_before for c in session.clicks])
    minutes = max(session.duration / 60.0, 1e-6)

    vec = [
        v.mean(), v.std(), _cv(v),
        _safe_mean(a), float(a.std()) if a.size else 0.0, _safe_mean(j),
        _safe_mean(dth), _safe_mean([k["straight"] for k in kin]),
        _safe_mean([k["duration"] for k in kin]), _safe_mean([k["length"] for k in kin]),
        _safe_mean(click_d), _cv(click_d) if click_d.size else 0.0,
        _safe_mean(pauses), session.scrolls / minutes,
        entropy, float(np.nan_to_num(r)),
    ]
    return np.asarray(vec, dtype=float)


def transform(vec: np.ndarray) -> np.ndarray:
    """Логарифмування ознак з асиметричним розподілом (швидкість, прискорення...)."""
    out = np.array(vec, dtype=float, copy=True)
    for i in (0, 1, 3, 4, 5, 8, 9, 13):
        out[..., i] = np.log1p(np.maximum(out[..., i], 0))
    return out
