@echo off
echo ==============================================================
echo Launching Air Quality Index (AQI) ^& Pollution Trend Analysis
echo Environmental Data Science ^| Light-Themed Analytics Dashboard
echo ==============================================================
call .\venv\Scripts\activate.bat
python -m streamlit run app\dashboard.py
pause
