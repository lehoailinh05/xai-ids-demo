@echo off
cd /d "%~dp0"
if exist "%~dp0venv\Scripts\activate.bat" call "%~dp0venv\Scripts\activate.bat"
if "%XAIIDS_DIR%"=="" set XAIIDS_DIR=D:\doan\processed
streamlit run app_dashboard.py
pause
