@echo off
REM ===== Cai dat lan dau tren Windows: tao moi truong ao .venv va cai thu vien =====
cd /d %~dp0
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
where python >nul 2>nul || (echo [LOI] Chua cai Python hoac chua tich "Add python.exe to PATH". & pause & exit /b 1)
if not exist .venv (
  echo Tao moi truong ao .venv ...
  python -m venv .venv || (echo [LOI] Khong tao duoc .venv & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo [LOI] Cai thu vien that bai & pause & exit /b 1)
if not exist .env copy .env.example .env >nul
if not exist data\audio (echo [CANH BAO] Chua thay data\audio - hay giai nen engine_db_audio.zip vao thu muc nay.)
echo.
echo ===== Xong. Buoc tiep: setup_db.bat (can Docker Desktop) roi run_demo.bat =====
pause
