@echo off
title QASBA - Quality-Aware Spectral Band Assessment
cd /d "%~dp0"
echo =====================================================================
echo   Launching QASBA: Quality-Aware Spectral Band Assessment Dashboard
echo =====================================================================
echo.

if exist "C:\Users\saish\AppData\Local\Python\pythoncore-3.14-64\python.exe" (
    "C:\Users\saish\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run app.py
) else (
    python -m streamlit run app.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Failed to start Streamlit server.
    pause
)
