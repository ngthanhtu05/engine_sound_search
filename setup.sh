#!/bin/bash
# ===== Cài đặt lần đầu trên Linux/macOS: tạo .venv và cài thư viện =====
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python) || { echo "[LỖI] Chưa cài Python 3"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
[ -d data/audio ] || echo "[CẢNH BÁO] Chưa thấy data/audio – hãy giải nén engine_db_audio.zip vào thư mục này."
echo "Xong. Bước tiếp: ./setup_db.sh (cần Docker) rồi ./run_demo.sh"
