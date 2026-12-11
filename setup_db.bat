@echo off
REM ===== Khoi dong PostgreSQL + pgvector bang Docker va nap du lieu vao CSDL =====
cd /d %~dp0
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
where docker >nul 2>nul || (echo [LOI] Chua cai Docker Desktop - app can PostgreSQL + pgvector de truy van. & pause & exit /b 1)
docker compose up -d || (echo [LOI] docker compose that bai - Docker Desktop da mo chua? & pause & exit /b 1)
call .venv\Scripts\activate.bat
python src\db.py
pause
