"""
MouseID — Візуалізація статистики користувачів.

Будує графіки:
  1. Траєкторія штриха (x, y) — як перший графік на фото
  2. Профіль швидкості v(t)   — як другий графік на фото

Використання:
    python visualize_stats.py                     # генерує тестові дані та будує графіки
    python visualize_stats.py -f user1.csv user2.csv ...  # з файлів CSV
    python visualize_stats.py --users 3 --sessions 5 --save output.png

CSV-формат (колонки): kind, t, x, y, button, dx, dy
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

# --- Підключення шрифту з підтримкою кирилиці ---
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

# Кольорова палітра для користувачів
USER_COLORS = [
    "#1565C0",  # синій
    "#C62828",  # червоний
    "#2E7D32",  # зелений
    "#6A1B9A",  # фіолетовий
    "#E65100",  # помаранчевий
    "#00838F",  # бірюзовий
    "#558B2F",  # оливковий
    "#AD1457",  # малиновий
]

GRID_STYLE = dict(color="#d0d8e4", linewidth=0.6, linestyle="-")


# ── Локальні копії потрібних модулів (не залежать від pynput) ─────────────────

class MouseEvent:
    __slots__ = ("kind", "t", "x", "y", "button", "dx", "dy")

    def __init__(self, kind, t, x, y, button="", dx=0, dy=0):
        self.kind = kind
        self.t = float(t)
        self.x = int(float(x))
        self.y = int(float(y))
        self.button = button
        self.dx = int(dx)
        self.dy = int(dy)


MOVE = "move"
PRESS = "press"
RELEASE = "release"
SCROLL = "scroll"

MIN_DT_S = 0.001
MIN_STROKE_POINTS = 5
MIN_STROKE_LENGTH_PX = 20.0
STROKE_PAUSE_S = 0.30
MAX_SPEED_PX_S = 20_000.0


def load_csv(path: Path) -> List[MouseEvent]:
    import csv
    events = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            events.append(MouseEvent(
                row["kind"], row["t"], row["x"], row["y"],
                row.get("button", ""),
                row.get("dx", 0), row.get("dy", 0),
            ))
    return events


def _segment(events: List[MouseEvent]):
    """Повертає список штрихів — масивів (n,3): t, x, y."""
    events = sorted(events, key=lambda e: e.t)
    strokes, points = [], []
    last_move_t = None
    for ev in events:
        if ev.kind == MOVE:
            if last_move_t is not None and ev.t - last_move_t > STROKE_PAUSE_S:
                _push(points, strokes)
                points = []
            points.append((ev.t, ev.x, ev.y))
            last_move_t = ev.t
    _push(points, strokes)
    return strokes


def _push(points, strokes):
    if len(points) < MIN_STROKE_POINTS:
        return
    arr = np.asarray(points, dtype=float)
    length = float(np.sum(np.hypot(np.diff(arr[:, 1]), np.diff(arr[:, 2]))))
    if length >= MIN_STROKE_LENGTH_PX:
        strokes.append(arr)


def _velocity(stroke: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Повертає (t_mid, v) для одного штриха."""
    t, x, y = stroke[:, 0], stroke[:, 1], stroke[:, 2]
    dt = np.maximum(np.diff(t), MIN_DT_S)
    dist = np.hypot(np.diff(x), np.diff(y))
    v = np.clip(dist / dt, 0, MAX_SPEED_PX_S)
    t_mid = (t[:-1] + t[1:]) / 2
    return t_mid, v


# ── Симулятор (не залежить від pynput) ───────────────────────────────────────

def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def simulate_session(rng: np.random.Generator, fitts_a=0.18, fitts_b=0.12,
                     curvature=0.08, tremor=1.0, overshoot=0.15,
                     click_mu=0.11, click_sd=0.025, pause_mu=0.20,
                     scroll_p=0.1, rate_hz=110, side=0.0,
                     n_moves=50, screen=(1920, 1080)) -> List[MouseEvent]:
    events: List[MouseEvent] = []
    t = 0.0
    pos = np.array([screen[0] / 2, screen[1] / 2], dtype=float)
    day = rng.lognormal(0, 0.07)

    for _ in range(n_moves):
        target = np.array([rng.uniform(50, screen[0] - 50),
                            rng.uniform(50, screen[1] - 50)], dtype=float)
        width = rng.uniform(20, 80)
        dist = np.linalg.norm(target - pos)
        dur = (fitts_a + fitts_b * np.log2(dist / width + 1)) * day

        aim = target.copy()
        if rng.random() < overshoot:
            aim = target + (target - pos) / (dist + 1e-9) * rng.uniform(10, 30)

        def _move(p0, p1, duration):
            nonlocal t
            n = max(int(duration * rate_hz * rng.uniform(0.9, 1.1)), 6)
            s = _min_jerk(n)
            d = p1 - p0
            norm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
            sign = 1 if rng.random() < (side + 1) / 2 else -1
            ctrl = (p0 + p1) / 2 + norm * sign * curvature * np.linalg.norm(d) * rng.normal(1, 0.3)
            pts = ((1 - s)[:, None] ** 2 * p0
                   + 2 * ((1 - s) * s)[:, None] * ctrl
                   + (s ** 2)[:, None] * p1
                   + rng.normal(0, tremor, (n, 2)))
            dts = np.maximum(rng.uniform(0.7, 1.3, n) * duration / n, MIN_DT_S)
            ts = t + np.cumsum(dts)
            for ti, (x, y) in zip(ts, pts):
                events.append(MouseEvent(MOVE, ti, int(round(x)), int(round(y))))
            t = float(ts[-1])

        _move(pos, aim, dur)
        if not np.allclose(aim, target):
            t += rng.uniform(0.05, 0.10)
            _move(aim, target, 0.18 * day)

        pos = target.copy()
        t += max(rng.normal(pause_mu, pause_mu * 0.3), 0.01) * day
        events.append(MouseEvent(PRESS, t, int(pos[0]), int(pos[1]), "left"))
        t += max(rng.normal(click_mu, click_sd), 0.03)
        events.append(MouseEvent(RELEASE, t, int(pos[0]), int(pos[1]), "left"))
        t += rng.uniform(0.3, 1.1)
        if rng.random() < scroll_p:
            for _ in range(rng.integers(1, 4)):
                t += rng.uniform(0.03, 0.10)
                events.append(MouseEvent(SCROLL, t, int(pos[0]), int(pos[1]), "", 0, -1))
            t += rng.uniform(0.2, 0.6)
    return events


def generate_user_data(user_params: dict, n_sessions: int,
                       rng: np.random.Generator) -> List[List[MouseEvent]]:
    return [simulate_session(rng, **user_params, n_moves=45) for _ in range(n_sessions)]


# ── Графіки ───────────────────────────────────────────────────────────────────

def _pick_representative_stroke(strokes: List[np.ndarray], percentile: float = 60.0) -> np.ndarray:
    """Вибирає штрих, близький до медіанної довжини — не найкоротший і не артефакт."""
    lengths = [float(np.sum(np.hypot(np.diff(s[:, 1]), np.diff(s[:, 2])))) for s in strokes]
    threshold = float(np.percentile(lengths, percentile))
    idx = int(np.argmin(np.abs(np.array(lengths) - threshold)))
    return strokes[idx]


def plot_trajectory_and_speed(
        users_data: List[Tuple[str, List[List[MouseEvent]]]],
        save_path: str | None = None,
        dpi: int = 150,
) -> None:
    """
    Будує два графіки поруч:
      • Ліворуч  — Траєкторія штриха (x, y)
      • Праворуч — Профіль швидкості v(t)

    users_data: список (ім'я, [список_сесій])
    """
    n_users = len(users_data)
    colors = USER_COLORS[:n_users]

    fig, (ax_traj, ax_vel) = plt.subplots(
        1, 2,
        figsize=(14, 5.5),
        gridspec_kw={"wspace": 0.32},
    )
    fig.patch.set_facecolor("#f9fbfd")

    # ── Додаткові пунктирні лінії сітки ──────────────────────────────────────
    for ax in (ax_traj, ax_vel):
        ax.set_facecolor("#f9fbfd")
        ax.grid(True, **GRID_STYLE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9aa7b8")
        ax.tick_params(colors="#33475b", labelsize=9)

    legend_handles = []

    for idx, (name, sessions) in enumerate(users_data):
        color = colors[idx]

        # ── 1. Траєкторія ─────────────────────────────────────────────────
        all_strokes: List[np.ndarray] = []
        for sess_events in sessions:
            all_strokes.extend(_segment(sess_events))

        if all_strokes:
            stroke = _pick_representative_stroke(all_strokes)
            xs, ys = stroke[:, 1], stroke[:, 2]
            # Нанесення точок маркерами (як на фото) + лінія
            ax_traj.plot(xs, ys, color=color, linewidth=1.4, alpha=0.85, zorder=3)
            ax_traj.scatter(xs[::max(1, len(xs) // 30)], ys[::max(1, len(xs) // 30)],
                            color=color, s=18, zorder=4, linewidths=0)
            # Маркер початку
            ax_traj.scatter([xs[0]], [ys[0]], color=color, s=55,
                            marker="o", zorder=5, linewidths=0)

        # ── 2. Профіль швидкості — показуємо перші N штрихів ─────────────
        # Беремо найбагатшу сесію і показуємо перші ~12 штрихів
        best_sess = max(sessions, key=lambda s: len(_segment(s)))
        best_strokes = _segment(best_sess)
        if best_strokes:
            t_ref = best_strokes[0][0, 0]
            # Показуємо перші 12 штрихів підряд
            for s in best_strokes[:12]:
                tm, v = _velocity(s)
                if len(tm) == 0:
                    continue
                ax_vel.plot(tm - t_ref, v, color=color,
                            linewidth=1.3, alpha=0.75, zorder=3)
            # Перший штрих — жирніший для виразності
            tm0, v0 = _velocity(best_strokes[0])
            ax_vel.plot(tm0 - t_ref, v0, color=color, linewidth=2.2, alpha=0.95, zorder=4)

        legend_handles.append(Line2D([0], [0], color=color, linewidth=2.5,
                                     label=name))

    # ── Оформлення осей ───────────────────────────────────────────────────────
    ax_traj.set_title("Траєкторія штриха", fontsize=13, fontweight="bold",
                       color="#1a2639", pad=10)
    ax_traj.set_xlabel("x, пікс", fontsize=10, color="#33475b")
    ax_traj.set_ylabel("y, пікс", fontsize=10, color="#33475b")
    ax_traj.invert_yaxis()   # вісь Y знизу вгору, як на фото

    ax_vel.set_title("Профіль швидкості", fontsize=13, fontweight="bold",
                     color="#1a2639", pad=10)
    ax_vel.set_xlabel("t, с", fontsize=10, color="#33475b")
    ax_vel.set_ylabel("v, пікс/с", fontsize=10, color="#33475b")

    # Легенда
    for ax in (ax_traj, ax_vel):
        ax.legend(handles=legend_handles, fontsize=9,
                  framealpha=0.85, edgecolor="#c5cdd8",
                  loc="upper right")

    plt.tight_layout(pad=1.8)

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Графік збережено: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ── Розширена візуалізація (додаткові підграфіки) ─────────────────────────────

def plot_full_stats(
        users_data: List[Tuple[str, List[List[MouseEvent]]]],
        save_path: str | None = None,
        dpi: int = 150,
) -> None:
    """
    Розширений дашборд:
      Рядок 1: Траєкторія штриха | Профіль швидкості
      Рядок 2: Розподіл швидкостей | Розподіл тривалості штриха
    """
    n_users = len(users_data)
    colors = USER_COLORS[:n_users]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
        gridspec_kw={"hspace": 0.42, "wspace": 0.32},
    )
    fig.patch.set_facecolor("#f9fbfd")
    ax_traj, ax_vel, ax_vdist, ax_sdur = axes.flat

    for ax in axes.flat:
        ax.set_facecolor("#f9fbfd")
        ax.grid(True, **GRID_STYLE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9aa7b8")
        ax.tick_params(colors="#33475b", labelsize=9)

    legend_handles = []

    for idx, (name, sessions) in enumerate(users_data):
        color = colors[idx]
        all_strokes_flat: List[np.ndarray] = []
        all_v_flat: List[float] = []
        all_dur_flat: List[float] = []

        for sess_events in sessions:
            strokes = _segment(sess_events)
            all_strokes_flat.extend(strokes)
            for s in strokes:
                tm, v = _velocity(s)
                all_v_flat.extend(v.tolist())
                dur = float(s[-1, 0] - s[0, 0])
                if dur > 0:
                    all_dur_flat.append(dur)

        # ── Траєкторія ─────────────────────────────────────────────────────
        if all_strokes_flat:
            stroke = _pick_representative_stroke(all_strokes_flat)
            xs, ys = stroke[:, 1], stroke[:, 2]
            ax_traj.plot(xs, ys, color=color, linewidth=1.5, alpha=0.85, zorder=3)
            step = max(1, len(xs) // 30)
            ax_traj.scatter(xs[::step], ys[::step], color=color, s=18,
                            zorder=4, linewidths=0)
            ax_traj.scatter([xs[0]], [ys[0]], color=color, s=65,
                            marker="o", zorder=5, linewidths=0)

        # ── Профіль швидкості ──────────────────────────────────────────────
        best_sess = max(sessions, key=lambda s: len(_segment(s)))
        best_strokes = _segment(best_sess)
        if best_strokes:
            t0_ref = best_strokes[0][0, 0]
            for s in best_strokes[:12]:
                tm, v = _velocity(s)
                if len(tm) == 0:
                    continue
                ax_vel.plot(tm - t0_ref, v, color=color,
                            linewidth=1.2, alpha=0.75, zorder=3)
            tm0, v0 = _velocity(best_strokes[0])
            ax_vel.plot(tm0 - t0_ref, v0, color=color,
                        linewidth=2.1, alpha=0.95, zorder=4)

        # ── Розподіл швидкості (kde-подібний гістограм) ────────────────────
        if all_v_flat:
            v_arr = np.array(all_v_flat)
            v_arr = v_arr[v_arr < np.percentile(v_arr, 97)]  # без викидів
            ax_vdist.hist(v_arr, bins=45, color=color, alpha=0.45,
                          density=True, label=name)

        # ── Розподіл тривалості штриха ─────────────────────────────────────
        if all_dur_flat:
            d_arr = np.array(all_dur_flat)
            d_arr = d_arr[d_arr < np.percentile(d_arr, 97)]
            ax_sdur.hist(d_arr, bins=35, color=color, alpha=0.45,
                         density=True, label=name)

        legend_handles.append(Line2D([0], [0], color=color, linewidth=2.5, label=name))

    # ── Оформлення ────────────────────────────────────────────────────────────
    ax_traj.set_title("Траєкторія штриха", fontsize=12, fontweight="bold",
                      color="#1a2639", pad=8)
    ax_traj.set_xlabel("x, пікс", fontsize=10, color="#33475b")
    ax_traj.set_ylabel("y, пікс", fontsize=10, color="#33475b")
    ax_traj.invert_yaxis()

    ax_vel.set_title("Профіль швидкості", fontsize=12, fontweight="bold",
                     color="#1a2639", pad=8)
    ax_vel.set_xlabel("t, с", fontsize=10, color="#33475b")
    ax_vel.set_ylabel("v, пікс/с", fontsize=10, color="#33475b")

    ax_vdist.set_title("Розподіл швидкості", fontsize=12, fontweight="bold",
                       color="#1a2639", pad=8)
    ax_vdist.set_xlabel("v, пікс/с", fontsize=10, color="#33475b")
    ax_vdist.set_ylabel("Щільність", fontsize=10, color="#33475b")

    ax_sdur.set_title("Розподіл тривалості штриха", fontsize=12, fontweight="bold",
                      color="#1a2639", pad=8)
    ax_sdur.set_xlabel("Тривалість, с", fontsize=10, color="#33475b")
    ax_sdur.set_ylabel("Щільність", fontsize=10, color="#33475b")

    for ax in axes.flat:
        ax.legend(handles=legend_handles, fontsize=9,
                  framealpha=0.85, edgecolor="#c5cdd8",
                  loc="upper right")

    fig.suptitle("Статистика динаміки роботи з мишею", fontsize=15,
                 fontweight="bold", color="#1a2639", y=1.01)
    plt.tight_layout(pad=1.8)

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"Розширений графік збережено: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _default_user_params(seed_offset: int) -> dict:
    """Унікальні параметри для кожного тестового користувача."""
    rng = np.random.default_rng(42 + seed_offset * 17)
    return dict(
        fitts_a=rng.uniform(0.10, 0.30),
        fitts_b=rng.uniform(0.08, 0.20),
        curvature=rng.uniform(0.03, 0.18),
        tremor=rng.uniform(0.4, 2.0),
        overshoot=rng.uniform(0.05, 0.40),
        click_mu=rng.uniform(0.07, 0.16),
        click_sd=rng.uniform(0.01, 0.04),
        pause_mu=rng.uniform(0.08, 0.35),
        scroll_p=rng.uniform(0.0, 0.20),
        rate_hz=rng.uniform(90, 130),
        side=rng.uniform(-1, 1),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="visualize_stats",
        description="Візуалізація статистики мишачих рухів по користувачах",
    )
    ap.add_argument("-f", "--files", nargs="+", metavar="USER:FILE.csv",
                    help="Файли CSV у форматі «Ім'я:шлях/до/файлу.csv»")
    ap.add_argument("--users", type=int, default=2,
                    help="Кількість тестових користувачів (якщо без --files)")
    ap.add_argument("--sessions", type=int, default=3,
                    help="Кількість сесій на користувача")
    ap.add_argument("--seed", type=int, default=7,
                    help="Зерно генератора випадкових чисел")
    ap.add_argument("--save", metavar="FILE.png",
                    help="Зберегти графік у файл замість показу вікна")
    ap.add_argument("--full", action="store_true",
                    help="Розширений дашборд (4 підграфіки)")
    a = ap.parse_args(argv)

    users_data: List[Tuple[str, List[List[MouseEvent]]]] = []

    if a.files:
        # Завантаження з CSV
        for entry in a.files:
            if ":" not in entry:
                print(f"[!] Формат: Ім'я:файл.csv  (отримано: {entry!r})", file=sys.stderr)
                continue
            uname, fpath = entry.split(":", 1)
            events = load_csv(Path(fpath))
            users_data.append((uname, [events]))
    else:
        # Генерація тестових даних
        rng = np.random.default_rng(a.seed)
        for i in range(a.users):
            uname = f"Користувач {i + 1}"
            params = _default_user_params(i)
            sessions = [simulate_session(rng, **params, n_moves=45)
                        for _ in range(a.sessions)]
            users_data.append((uname, sessions))

    if not users_data:
        print("Немає даних для відображення.", file=sys.stderr)
        sys.exit(1)

    if a.full:
        plot_full_stats(users_data, save_path=a.save)
    else:
        plot_trajectory_and_speed(users_data, save_path=a.save)


if __name__ == "__main__":
    main()
