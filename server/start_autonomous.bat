@echo off
cd /d "%~dp0.."

echo Starting AUTONOMOUS Backend...

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found at project root.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m uvicorn api_server:app --host 0.0.0.0 --port 8000

pause