#!/bin/bash
# ===== Chạy giao diện demo – mở http://localhost:8501 =====
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
streamlit run app/streamlit_app.py
