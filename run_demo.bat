@echo off
REM ===== Chay giao dien demo - mo http://localhost:8501 =====
cd /d %~dp0
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
streamlit run app\streamlit_app.py
pause
