# MouseID — ідентифікація користувача за динамікою роботи з мишею

Курсова робота з дисципліни «Інжиніринг захищеного програмного забезпечення».
Автор: Юлія Щур, група 2БС-23б, ВНТУ, 2026.

## Встановлення (Windows 11, Python 3.12+)
    python -m pip install -r requirements.txt

## Запуск
    python main.py                     # графічний інтерфейс
    python main.py record -o s1.csv    # записати сесію (60 с) у CSV
    python main.py enroll -u "Ім'я" s1.csv s2.csv ...   # сформувати профіль
    python main.py identify s.csv      # ідентифікація 1:N
    python main.py verify -u "Ім'я" s.csv   # верифікація 1:1
    python main.py simulate -o data    # модельні сесії для перевірки
    python main.py evaluate            # оцінка точності (FAR/FRR/EER) і графіки
    python -m unittest -v              # модульні тести

База профілів зберігається у %USERPROFILE%\.mouseid\profiles.json,
записані сесії — у %USERPROFILE%\.mouseid\sessions\.
