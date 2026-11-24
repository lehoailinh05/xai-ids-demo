@echo off
cd /d "%~dp0"
if exist "%~dp0venv\Scripts\activate.bat" call "%~dp0venv\Scripts\activate.bat"
if "%XAIIDS_DIR%"=="" set XAIIDS_DIR=D:\doan\processed
set RATE=%1
if "%RATE%"=="" set RATE=10
set N=%2
if "%N%"=="" set N=1000
python gateway_cli.py %RATE% %N%
pause
