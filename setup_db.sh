#!/bin/bash
# ===== Khởi động PostgreSQL + pgvector bằng Docker và nạp dữ liệu =====
set -e
cd "$(dirname "$0")"
docker compose up -d
source .venv/bin/activate
python src/db.py
