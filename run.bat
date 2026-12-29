@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found.
    echo Run install.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python GUI.py
if errorlevel 1 (
    echo.
    echo Program terminated with an error. See the traceback above.
    pause
)
endlocal
