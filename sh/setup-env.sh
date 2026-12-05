#!/bin/bash
# Создаёт виртуальное окружение с нуля и ставит зафиксированные зависимости.
set -e
cd "$(dirname "$0")/.."
rm -rf .venv
python3.14 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
echo "Готово. Запуск тестов: .venv/bin/python -m pytest"
