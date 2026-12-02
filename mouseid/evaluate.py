"""Оцінювання точності модуля на модельних даних та побудова графіків."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from . import config as cfg
from .features import FEATURE_TITLES_UA, transform
from .identifier import Identifier, analyse
from .profiles import ProfileDatabase
from .simulator import generate_session, random_user
from .stats_methods import correlation_matrix


def run_experiment(n_users=8, n_unknown=4, n_enroll=10, n_test=15, n_moves=40,
                   seed=2026, k_values=None, use_ttest=True):
    """Повний експеримент: реєстрація, верифікація 1:1, ідентифікація 1:N."""
    rng = np.random.default_rng(seed)
    users = [random_user(f"Користувач {i + 1}", rng) for i in range(n_users)]
    strangers = [random_user(f"Сторонній {i + 1}", rng) for i in range(n_unknown)]
    db = ProfileDatabase(Path(tempfile.mkdtemp()) / "profiles.json")
    idf = Identifier(db)
    enroll_vecs = {}
    for u in users:
        sess = [generate_session(u, rng, n_moves) for _ in range(n_enroll)]
        idf.enroll(u.name, sess)
        enroll_vecs[u.name] = [analyse(s)[0] for s in sess]

    genuine, impostor, ident, unknown = [], [], [], []
    for u in users:
        for _ in range(n_test):
            vec, smp, _ = analyse(generate_session(u, rng, n_moves))
            for name, p in db.profiles.items():
                d = p.distance(vec)
                agr = idf.verify(name, vec=vec, samples=smp).agreement
                rec = (d / p.threshold, agr)
                (genuine if name == u.name else impostor).append(rec)
            dec = idf.identify(vec=vec, samples=smp)
            ident.append((u.name, dec.best_match, dec.accepted))
    for u in strangers:
        for _ in range(n_test):
            vec, smp, _ = analyse(generate_session(u, rng, n_moves))
            dec = idf.identify(vec=vec, samples=smp)
            unknown.append(dec.accepted)

    g, im = np.array(genuine), np.array(impostor)
    min_agr = cfg.TTEST_MIN_AGREEMENT if use_ttest else -1

    def rates(k):            # k — множник порогу
        frr = np.mean(~((g[:, 0] <= k) & (g[:, 1] >= min_agr)))
        far = np.mean((im[:, 0] <= k) & (im[:, 1] >= min_agr))
        return float(far), float(frr)

    far, frr = rates(1.0)
    ks = np.linspace(0.2, 3.0, 141) if k_values is None else k_values
    curve = np.array([rates(k) for k in ks])
    i_eer = int(np.argmin(np.abs(curve[:, 0] - curve[:, 1])))
    correct = sum(1 for true, best, acc in ident if acc and best == true)
    return {
        "db": db, "users": users, "enroll_vecs": enroll_vecs,
        "genuine": g, "impostor": im, "ks": ks, "curve": curve,
        "FAR": far, "FRR": frr, "EER": float(curve[i_eer].mean()),
        "EER_k": float(ks[i_eer]),
        "ident_accuracy": correct / len(ident),
        "ident_misclass": sum(1 for t, b, a in ident if a and b != t) / len(ident),
        "unknown_accept": float(np.mean(unknown)) if unknown else 0.0,
        "n_genuine": len(g), "n_impostor": len(im), "n_unknown": len(unknown),
    }


def make_plots(res: dict, out_dir: Path) -> None:
    """Графіки розподілу характеристик і результатів тестування точності."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Розподіл нормованих відстаней Махаланобіса
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.linspace(0, 6, 61)
    ax.hist(np.minimum(res["genuine"][:, 0], 6), bins, alpha=.75, color="#2e7d32",
            label="Власні сесії (легітимний користувач)", density=True)
    ax.hist(np.minimum(res["impostor"][:, 0], 6), bins, alpha=.6, color="#c62828",
            label="Чужі сесії (зловмисник)", density=True)
    ax.axvline(1.0, color="k", ls="--", lw=1.2, label="Поріг прийняття рішення")
    ax.set_xlabel("Нормована відстань Махаланобіса d / d_пор")
    ax.set_ylabel("Щільність")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "dist_hist.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 2. FAR / FRR залежно від порогу
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(res["ks"], res["curve"][:, 0] * 100, color="#c62828", label="FAR (хибний допуск)")
    ax.plot(res["ks"], res["curve"][:, 1] * 100, color="#1565c0", label="FRR (хибна відмова)")
    ax.axvline(1.0, color="k", ls="--", lw=1, label="Робочий поріг")
    ax.scatter([res["EER_k"]], [res["EER"] * 100], color="k", zorder=5)
    ax.annotate(f"EER ≈ {res['EER'] * 100:.1f} %", (res["EER_k"], res["EER"] * 100),
                xytext=(10, 15), textcoords="offset points")
    ax.set_xlabel("Множник порогу k (d_пор·k)")
    ax.set_ylabel("Імовірність помилки, %")
    ax.set_ylim(0, 100); ax.legend(frameon=False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "far_frr.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 3. Розподіли окремих характеристик для трьох користувачів
    names = list(res["enroll_vecs"])[:3]
    idx = [0, 7, 10, 12]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, i in zip(axes, idx):
        data = [np.array(res["enroll_vecs"][n])[:, i] for n in names]
        ax.boxplot(data, tick_labels=[f"К{j + 1}" for j in range(len(names))])
        ax.set_title(FEATURE_TITLES_UA[i], fontsize=10)
        ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "feature_box.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # 4. Кореляційна матриця ознак (усі еталонні сесії)
    allv = transform(np.vstack([np.vstack(v) for v in res["enroll_vecs"].values()]))
    r = correlation_matrix(allv)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(r, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(16)); ax.set_yticks(range(16))
    ax.set_xticklabels([f"x{i}" for i in range(16)], fontsize=8)
    ax.set_yticklabels([f"x{i}" for i in range(16)], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=.046, label="r Пірсона")
    fig.tight_layout(); fig.savefig(out_dir / "corr.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def main(out="results"):
    res = run_experiment()
    make_plots(res, Path(out))
    summary = {k: v for k, v in res.items() if isinstance(v, (int, float))}
    (Path(out) / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    labels = {"FAR": "Хибний допуск FAR", "FRR": "Хибна відмова FRR",
              "EER": "Рівень рівних помилок EER",
              "ident_accuracy": "Точність ідентифікації 1:N",
              "ident_misclass": "Хибна ідентифікація (інший профіль)",
              "unknown_accept": "Допуск незареєстрованих осіб"}
    for k, title in labels.items():
        print(f"{title:38s} {summary[k] * 100:6.2f} %")
    print(f"Сесій: власних {res['n_genuine']}, чужих {res['n_impostor']}, "
          f"незареєстрованих {res['n_unknown']}")


if __name__ == "__main__":
    main()
