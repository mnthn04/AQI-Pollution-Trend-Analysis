@echo off
setlocal
cd /d "%~dp0"

if not exist ".\venv\Scripts\python.exe" (
    echo [Setup] Virtual environment not found. Running setup_and_run.ps1...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_and_run.ps1"
    exit /b %ERRORLEVEL%
)

echo ==============================================================
echo Launching Air Quality Index (AQI) ^& Pollution Trend Analysis
echo Environmental Data Science ^| Light-Themed Dashboard
echo ==============================================================
call ".\venv\Scripts\activate.bat"
python -m streamlit run "app\dashboard.py"
if "%~1" neq "--no-pause" pause
