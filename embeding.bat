@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run install.bat first.
    pause
    exit /b 1
)

echo Installing optional embedding dependencies (PyTorch and Transformers)...
".venv\Scripts\python.exe" -m pip install -r requirements-embeddings.txt
if errorlevel 1 (
    echo.
    echo Embedding dependencies could not be installed.
    pause
    exit /b 1
)

echo.
echo Embedding dependencies installed successfully.
pause
