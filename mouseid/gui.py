"""Графічний інтерфейс користувача (Tkinter)."""
from __future__ import annotations

import queue
import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

if __package__:
    from . import config as cfg
    from .collector import MouseCollector, MOVE, PRESS, SCROLL, load_events, save_events
    from .features import FEATURE_TITLES_UA, TTEST_SAMPLES
    from .identifier import Identifier, analyse
    from .preprocessing import segment
    from .profiles import ProfileDatabase
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from mouseid import config as cfg
    from mouseid.collector import MouseCollector, MOVE, PRESS, SCROLL, load_events, save_events
    from mouseid.features import FEATURE_TITLES_UA, TTEST_SAMPLES
    from mouseid.identifier import Identifier, analyse
    from mouseid.preprocessing import segment
    from mouseid.profiles import ProfileDatabase

TTEST_TITLES = {"v": "Швидкість штриха", "straight": "Прямолінійність",
                "stroke_dur": "Тривалість штриха", "curv": "Кривизна",
                "click_dur": "Тривалість кліку", "pause_click": "Пауза перед кліком"}


class TargetCanvas(tk.Canvas):
    """Тренувальне поле: випадкові цілі, по яких користувач клацає мишею."""

    def __init__(self, master, **kw):
        super().__init__(master, bg="#f7f9fc", highlightthickness=1,
                         highlightbackground="#9aa7b8", **kw)
        self.hits = 0
        self.active = False
        self.bind("<Button-1>", self._click)
        self.bind("<Configure>", lambda e: self._draw_idle())

    def _draw_idle(self):
        if not self.active:
            self.delete("all")
            self.create_text(self.winfo_width() / 2, self.winfo_height() / 2,
                             text="Тренувальне поле\nНатисніть «Записати сесію»,\n"
                                  "а потім клацайте по кругах",
                             justify="center", fill="#5b6b80", font=("Segoe UI", 11))

    def start(self):
        self.active, self.hits = True, 0
        self.new_target()

    def stop(self):
        self.active = False
        self._draw_idle()

    def new_target(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 200), max(self.winfo_height(), 200)
        r = random.randint(12, 30)
        x, y = random.randint(r + 5, w - r - 5), random.randint(r + 5, h - r - 5)
        self.create_oval(x - r, y - r, x + r, y + r, fill="#1e88e5", outline="#0d47a1",
                         width=2, tags="target")
        self.create_text(8, 8, anchor="nw", text=f"Влучань: {self.hits}", fill="#33475b")

    def _click(self, event):
        if self.active and "target" in self.gettags(tk.CURRENT):
            self.hits += 1
            self.new_target()


class MouseIDApp(tk.Tk):
    def __init__(self, db: ProfileDatabase | None = None):
        super().__init__()
        self.title(f"{cfg.APP_NAME} {cfg.APP_VERSION} — ідентифікація користувача "
                   f"за динамікою роботи з мишею")
        self.geometry("1120x720")
        self.minsize(960, 620)
        self.db = db or ProfileDatabase()
        self.identifier = Identifier(self.db)
        self.collector = MouseCollector(on_event=self._on_event)
        self.event_queue: queue.Queue = queue.Queue()
        self.enroll_sessions: list = []
        self.rec_target = None            # "enroll" або "identify"
        self.rec_left = 0
        self.counts = {MOVE: 0, PRESS: 0, SCROLL: 0}

        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"), foreground="#0d47a1")
        style.configure("Result.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Treeview", rowheight=22)

        
        self.status = tk.StringVar(value="Готово. Профілів у базі: %d" % len(self.db.profiles))
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w",
                  padding=(6, 2)).pack(fill="x", side="bottom")
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=10, pady=4)
        self._build_enroll_tab()
        self._build_identify_tab()
        self._build_profiles_tab()
        self._build_stats_tab()
        self.refresh_profiles()
        self.after(100, self._poll)

    # ------------------------------------------------------------ вкладки
    def _build_enroll_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="Реєстрація профілю")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Ім'я користувача:").pack(anchor="w")
        self.user_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.user_var, width=30).pack(anchor="w", pady=(0, 8))
        row = ttk.Frame(left); row.pack(anchor="w", pady=2)
        ttk.Label(row, text="Тривалість сесії, с:").pack(side="left")
        self.dur_var = tk.IntVar(value=cfg.SESSION_DURATION_S)
        ttk.Spinbox(row, from_=20, to=300, increment=10, width=6,
                    textvariable=self.dur_var).pack(side="left", padx=6)
        ttk.Button(left, text="▶  Записати сесію",
                   command=lambda: self.start_recording("enroll")).pack(fill="x", pady=(10, 2))
        ttk.Button(left, text="⏹  Зупинити запис", command=self.stop_recording)\
            .pack(fill="x", pady=2)
        ttk.Button(left, text="Імпорт сесій з CSV…", command=self.import_enroll)\
            .pack(fill="x", pady=2)
        ttk.Label(left, text="Записані сесії:").pack(anchor="w", pady=(10, 0))
        self.sess_list = tk.Listbox(left, height=10, width=44)
        self.sess_list.pack(fill="x")
        ttk.Button(left, text="Очистити список", command=self.clear_sessions).pack(fill="x", pady=2)
        ttk.Button(left, text="✔  Сформувати еталонний профіль",
                   command=self.build_profile).pack(fill="x", pady=(10, 2))
        self.enroll_progress = ttk.Progressbar(left, length=280)
        self.enroll_progress.pack(fill="x", pady=(10, 2))
        self.enroll_info = tk.StringVar(value="Рекомендовано: %d сесій" % cfg.ENROLL_SESSIONS)
        ttk.Label(left, textvariable=self.enroll_info, wraplength=300).pack(anchor="w")
        self.enroll_canvas = TargetCanvas(tab)
        self.enroll_canvas.pack(side="left", fill="both", expand=True, padx=(12, 0))

    def _build_identify_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="Ідентифікація")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y")
        self.mode_var = tk.StringVar(value="identify")
        ttk.Radiobutton(left, text="Ідентифікація (1:N)", value="identify",
                        variable=self.mode_var).pack(anchor="w")
        ttk.Radiobutton(left, text="Верифікація (1:1), заявлена особа:", value="verify",
                        variable=self.mode_var).pack(anchor="w")
        self.claim_var = tk.StringVar()
        self.claim_box = ttk.Combobox(left, textvariable=self.claim_var, state="readonly", width=28)
        self.claim_box.pack(anchor="w", padx=(20, 0), pady=(0, 8))
        ttk.Button(left, text="▶  Записати сесію",
                   command=lambda: self.start_recording("identify")).pack(fill="x", pady=2)
        ttk.Button(left, text="⏹  Зупинити та перевірити", command=self.stop_recording)\
            .pack(fill="x", pady=2)
        ttk.Button(left, text="Перевірити сесію з CSV…", command=self.import_identify)\
            .pack(fill="x", pady=2)

        res = ttk.LabelFrame(left, text="Результат", padding=8)
        res.pack(fill="x", pady=(12, 0))
        self.result_var = tk.StringVar(value="—")
        self.result_lbl = ttk.Label(res, textvariable=self.result_var, style="Result.TLabel")
        self.result_lbl.pack(anchor="w")
        self.detail_var = tk.StringVar(value="")
        ttk.Label(res, textvariable=self.detail_var, justify="left").pack(anchor="w", pady=4)
        self.conf_bar = ttk.Progressbar(res, length=260, maximum=100)
        self.conf_bar.pack(fill="x")

        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        ttk.Label(right, text="Відстані до еталонних профілів").pack(anchor="w")
        self.dist_tree = self._tree(right, ("Профіль", "d", "Поріг", "d / поріг"), 6)
        ttk.Label(right, text="t-критерій Стьюдента (порівняння з еталонною вибіркою)")\
            .pack(anchor="w", pady=(8, 0))
        self.t_tree = self._tree(right, ("Характеристика", "t", "p", "Висновок"), 6)
        self.ident_canvas = TargetCanvas(right, height=170)
        self.ident_canvas.pack(fill="both", expand=True, pady=(8, 0))

    def _build_profiles_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="База профілів")
        self.prof_tree = self._tree(tab, ("Користувач", "Сесій", "Ознак", "Поріг d",
                                          "Створено"), 14)
        btns = ttk.Frame(tab); btns.pack(anchor="w", pady=6)
        ttk.Button(btns, text="Оновити", command=self.refresh_profiles).pack(side="left")
        ttk.Button(btns, text="Видалити профіль", command=self.delete_profile)\
            .pack(side="left", padx=6)
        ttk.Label(tab, text=f"Файл бази: {self.db.path}").pack(anchor="w")

    def _build_stats_tab(self):
        tab = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab, text="Статистика ознак")
        top = ttk.Frame(tab); top.pack(anchor="w")
        ttk.Label(top, text="Профіль:").pack(side="left")
        self.stat_var = tk.StringVar()
        self.stat_box = ttk.Combobox(top, textvariable=self.stat_var, state="readonly", width=28)
        self.stat_box.pack(side="left", padx=6)
        self.stat_box.bind("<<ComboboxSelected>>", lambda e: self.show_stats())
        self.stat_tree = self._tree(tab, ("№", "Ознака", "Середнє", "Дисперсія",
                                          "Коеф. варіації", "Використовується"), 17)

    def _tree(self, master, cols, height):
        tree = ttk.Treeview(master, columns=cols, show="headings", height=height)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=max(70, 11 * len(c)), anchor="center")
        tree.column(cols[0 if cols[0] != "№" else 1], anchor="w", width=190)
        tree.pack(fill="both", expand=True)
        return tree

    # ------------------------------------------------------------ запис
    def _on_event(self, ev):
        self.event_queue.put(ev.kind)        # виклик з потоку pynput

    def _poll(self):
        while not self.event_queue.empty():
            kind = self.event_queue.get_nowait()
            if kind in self.counts:
                self.counts[kind] += 1
        if self.collector.running:
            self.status.set(f"Запис… залишилось {self.rec_left} с | рухів: {self.counts[MOVE]}"
                            f" | кліків: {self.counts[PRESS]} | прокручувань: {self.counts[SCROLL]}")
        self.after(100, self._poll)

    def _tick(self):
        if not self.collector.running:
            return
        self.rec_left -= 1
        if self.rec_left <= 0:
            self.stop_recording()
        else:
            self.after(1000, self._tick)

    def start_recording(self, target):
        if self.collector.running:
            return
        if target == "enroll" and not self.user_var.get().strip():
            messagebox.showwarning(cfg.APP_NAME, "Введіть ім'я користувача")
            return
        if target == "identify" and not self.db.profiles:
            messagebox.showwarning(cfg.APP_NAME, "База профілів порожня")
            return
        self.rec_target = target
        self.counts = {MOVE: 0, PRESS: 0, SCROLL: 0}
        self.rec_left = int(self.dur_var.get())
        canvas = self.enroll_canvas if target == "enroll" else self.ident_canvas
        canvas.start()
        try:
            self.collector.start()
        except Exception as exc:               # немає доступу до пристрою
            canvas.stop()
            messagebox.showerror(cfg.APP_NAME, f"Не вдалося запустити збір подій:\n{exc}")
            return
        self.after(1000, self._tick)

    def stop_recording(self):
        if not self.collector.running:
            return
        events = self.collector.stop()
        self.enroll_canvas.stop(); self.ident_canvas.stop()
        if self.rec_target == "enroll":
            self._add_enroll_session(events, save=True)
        else:
            self._check_session(events)

    # ------------------------------------------------------------ реєстрація
    def _add_enroll_session(self, events, save=False, label=None):
        s = segment(events)
        if len(s.strokes) < cfg.MIN_STROKES_PER_SESSION:
            self.status.set(f"Сесію відхилено: лише {len(s.strokes)} штрихів "
                            f"(потрібно ≥ {cfg.MIN_STROKES_PER_SESSION})")
            return
        self.enroll_sessions.append(events)
        if save:
            user = self.user_var.get().strip()
            path = cfg.SESSIONS_DIR / user / f"session_{len(self.enroll_sessions):02d}.csv"
            save_events(events, path)
        n = len(self.enroll_sessions)
        self.sess_list.insert("end", f"{n:2d}. {label or 'запис'}: подій {s.raw_events}, "
                                     f"штрихів {len(s.strokes)}, кліків {len(s.clicks)}")
        self.enroll_progress["value"] = min(100, 100 * n / cfg.ENROLL_SESSIONS)
        self.enroll_info.set(f"Сесій: {n} з {cfg.ENROLL_SESSIONS} рекомендованих")
        self.status.set("Сесію додано")

    def import_enroll(self, paths=None):
        paths = paths or filedialog.askopenfilenames(filetypes=[("CSV", "*.csv")])
        for p in paths:
            self._add_enroll_session(load_events(Path(p)), label=Path(p).name)

    def clear_sessions(self):
        self.enroll_sessions.clear()
        self.sess_list.delete(0, "end")
        self.enroll_progress["value"] = 0
        self.enroll_info.set("Рекомендовано: %d сесій" % cfg.ENROLL_SESSIONS)

    def build_profile(self):
        name = self.user_var.get().strip()
        if not name:
            messagebox.showwarning(cfg.APP_NAME, "Введіть ім'я користувача"); return
        if len(self.enroll_sessions) < 3:
            messagebox.showwarning(cfg.APP_NAME, "Потрібно щонайменше 3 сесії"); return
        try:
            p = self.identifier.enroll(name, self.enroll_sessions)
        except ValueError as exc:
            messagebox.showerror(cfg.APP_NAME, str(exc)); return
        self.clear_sessions()
        self.refresh_profiles()
        self.status.set(f"Профіль «{name}» збережено: {p.n_sessions} сесій, "
                        f"{len(p.active)} ознак, поріг d = {p.threshold:.2f}")

    # ------------------------------------------------------------ ідентифікація
    def import_identify(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            self._check_session(load_events(Path(path)))

    def _check_session(self, events):
        try:
            vec, smp, _ = analyse(events)
            if self.mode_var.get() == "verify":
                if not self.claim_var.get():
                    messagebox.showwarning(cfg.APP_NAME, "Оберіть заявлену особу"); return
                dec = self.identifier.verify(self.claim_var.get(), vec=vec, samples=smp)
                dec.distances = {n: p.distance(vec) for n, p in self.db.profiles.items()}
            else:
                dec = self.identifier.identify(vec=vec, samples=smp)
        except (ValueError, RuntimeError, KeyError) as exc:
            messagebox.showerror(cfg.APP_NAME, str(exc)); return
        self.show_decision(dec)

    def show_decision(self, dec):
        if dec.accepted:
            self.result_var.set(f"✔ {dec.user}")
            self.result_lbl.configure(foreground="#2e7d32")
        else:
            self.result_var.set("✖ Користувача не розпізнано")
            self.result_lbl.configure(foreground="#c62828")
        self.detail_var.set(
            f"Найближчий профіль: {dec.best_match}\n"
            f"Відстань Махаланобіса: {dec.distance:.2f}\n"
            f"Порогове значення: {dec.threshold:.2f}\n"
            f"Узгодженість за t-критерієм: {dec.agreement * 100:.0f} %\n"
            f"Впевненість: {dec.confidence * 100:.0f} %")
        self.conf_bar["value"] = dec.confidence * 100
        self.dist_tree.delete(*self.dist_tree.get_children())
        rows = sorted(dec.distances.items(),
                      key=lambda kv: kv[1] / self.db.get(kv[0]).threshold)
        for name, d in rows:
            thr = self.db.get(name).threshold
            self.dist_tree.insert("", "end", values=(name, f"{d:.2f}", f"{thr:.2f}",
                                                     f"{d / thr:.2f}"))
        self.t_tree.delete(*self.t_tree.get_children())
        for key in TTEST_SAMPLES:
            if key in dec.t_tests:
                t, p = dec.t_tests[key]
                verdict = "різниці немає" if p >= cfg.TTEST_ALPHA else "значуща різниця"
                self.t_tree.insert("", "end", values=(TTEST_TITLES[key], f"{t:.2f}",
                                                      f"{p:.3f}", verdict))
        self.status.set("Перевірку завершено")

    # ------------------------------------------------------------ профілі
    def refresh_profiles(self):
        self.prof_tree.delete(*self.prof_tree.get_children())
        for p in self.db.profiles.values():
            self.prof_tree.insert("", "end", values=(p.name, p.n_sessions, len(p.active),
                                                     f"{p.threshold:.2f}", p.created))
        names = self.db.names()
        self.claim_box["values"] = names
        self.stat_box["values"] = names
        if names and not self.stat_var.get():
            self.stat_var.set(names[0]); self.show_stats()

    def delete_profile(self):
        sel = self.prof_tree.selection()
        if not sel:
            return
        name = self.prof_tree.item(sel[0])["values"][0]
        if messagebox.askyesno(cfg.APP_NAME, f"Видалити профіль «{name}»?"):
            self.db.remove(str(name))
            self.stat_var.set("")
            self.refresh_profiles()

    def show_stats(self):
        p = self.db.get(self.stat_var.get())
        self.stat_tree.delete(*self.stat_tree.get_children())
        if not p:
            return
        for i, title in enumerate(FEATURE_TITLES_UA):
            self.stat_tree.insert("", "end", values=(
                i, title, f"{p.raw_mean[i]:.4g}", f"{p.raw_var[i]:.4g}",
                f"{p.raw_cv[i]:.3f}", "так" if i in p.active else "ні (|r| > 0.95)"))


def run():
    app = MouseIDApp()
    app.mainloop()


if __name__ == "__main__":
    run()
