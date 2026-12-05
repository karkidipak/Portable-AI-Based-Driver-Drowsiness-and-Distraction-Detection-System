@echo off
cd /d "%~dp0"

echo Starting AUTONOMOUS Backend...

set "PYTHON=%CD%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%CD%\..\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo ERROR: Virtual environment not found.
    pause
    exit /b 1
)

"%PYTHON%" -m uvicorn api_server:app --host 0.0.0.0 --port 8000

pause
