"""MouseID — точка входу.

Використання:
    python main.py                       графічний інтерфейс
    python main.py record  -o s.csv -d 60   записати сесію у CSV
    python main.py enroll  -u Ім'я s1.csv s2.csv ...  сформувати профіль
    python main.py identify s.csv        ідентифікувати (1:N)
    python main.py verify  -u Ім'я s.csv  верифікувати (1:1)
    python main.py simulate -o data      згенерувати модельні сесії
    python main.py evaluate              оцінити точність на модельних даних
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from mouseid import config as cfg
from mouseid.collector import MouseCollector, load_events, save_events
from mouseid.identifier import Identifier
from mouseid.profiles import ProfileDatabase


def cmd_record(a):
    col = MouseCollector()
    col.start()
    print(f"Запис {a.duration} с… працюйте мишею як зазвичай")
    time.sleep(a.duration)
    events = col.stop()
    save_events(events, Path(a.output))
    print(f"Збережено {len(events)} подій у {a.output}")


def cmd_enroll(a):
    idf = Identifier(ProfileDatabase())
    p = idf.enroll(a.user, [load_events(Path(f)) for f in a.files])
    print(f"Профіль «{p.name}»: сесій {p.n_sessions}, ознак {len(p.active)}, "
          f"поріг {p.threshold:.3f}")


def _print_decision(d):
    print("РЕЗУЛЬТАТ:", f"користувач «{d.user}»" if d.accepted else "не розпізнано")
    print(f"  найближчий профіль: {d.best_match}; d = {d.distance:.3f}; "
          f"поріг = {d.threshold:.3f}; t-узгодженість = {d.agreement:.2f}")


def cmd_identify(a):
    _print_decision(Identifier(ProfileDatabase()).identify(load_events(Path(a.file))))


def cmd_verify(a):
    _print_decision(Identifier(ProfileDatabase()).verify(a.user, load_events(Path(a.file))))


def cmd_simulate(a):
    from mouseid.simulator import generate_session, random_user
    rng = np.random.default_rng(a.seed)
    for i in range(a.users):
        u = random_user(f"user{i + 1}", rng)
        for j in range(a.sessions):
            save_events(generate_session(u, rng), Path(a.output) / u.name / f"s{j + 1:02d}.csv")
    print(f"Згенеровано {a.users}×{a.sessions} сесій у {a.output}")


def cmd_evaluate(a):
    from mouseid import evaluate
    evaluate.main(a.output)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mouseid", description=cfg.APP_NAME)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("record"); p.add_argument("-o", "--output", required=True)
    p.add_argument("-d", "--duration", type=int, default=cfg.SESSION_DURATION_S)
    p.set_defaults(func=cmd_record)
    p = sub.add_parser("enroll"); p.add_argument("-u", "--user", required=True)
    p.add_argument("files", nargs="+"); p.set_defaults(func=cmd_enroll)
    p = sub.add_parser("identify"); p.add_argument("file"); p.set_defaults(func=cmd_identify)
    p = sub.add_parser("verify"); p.add_argument("-u", "--user", required=True)
    p.add_argument("file"); p.set_defaults(func=cmd_verify)
    p = sub.add_parser("simulate"); p.add_argument("-o", "--output", default="data")
    p.add_argument("--users", type=int, default=4); p.add_argument("--sessions", type=int, default=12)
    p.add_argument("--seed", type=int, default=1); p.set_defaults(func=cmd_simulate)
    p = sub.add_parser("evaluate"); p.add_argument("-o", "--output", default="results")
    p.set_defaults(func=cmd_evaluate)
    a = ap.parse_args(argv)
    if a.cmd is None:
        from mouseid.gui import run
        run()
    else:
        a.func(a)


if __name__ == "__main__":
    sys.exit(main())
