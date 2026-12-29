@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==============================================
echo   Video Engine - install (venv + deps + dll)
echo ==============================================
echo.

REM --------------------------------------------------
REM [1] Python check
REM --------------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python not found in PATH.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)
for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Python found: !PYVER!
echo.

REM --------------------------------------------------
REM [2] (Re)create virtual environment .venv
REM --------------------------------------------------
if exist ".venv\Scripts\python.exe" (
    echo .venv already exists.
    set /p RECREATE="Recreate .venv? [y/N]: "
    if /i "!RECREATE!"=="y" (
        echo Removing old .venv...
        rmdir /s /q ".venv"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: cannot create .venv
        pause
        exit /b 1
    )
)
echo.

REM --------------------------------------------------
REM [3] Install dependencies into .venv
REM --------------------------------------------------
echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: pip upgrade failed
    pause
    exit /b 1
)

echo Installing PySide6, numpy, python-mpv, av...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: dependency install failed
    pause
    exit /b 1
)
echo.

REM --------------------------------------------------
REM [4] Install embedding dependencies (PyTorch + Transformers)
REM --------------------------------------------------
echo Installing embedding dependencies (PyTorch and Transformers)...
".venv\Scripts\python.exe" -m pip install -r requirements-embeddings.txt
if errorlevel 1 (
    echo.
    echo ERROR: embedding dependencies could not be installed.
    echo Check your internet connection and available disk space, then run install.bat again.
    pause
    exit /b 1
)
echo.

REM --------------------------------------------------
REM [5] Check libmpv DLL in project root
REM --------------------------------------------------
set DLL_OK=0
if exist "libmpv-2.dll" set DLL_OK=1
if exist "mpv-2.dll"    set DLL_OK=1
if exist "mpv-1.dll"    set DLL_OK=1

if "!DLL_OK!"=="0" (
    echo ==================================================
    echo   ERROR: libmpv DLL NOT FOUND in project root
    echo ==================================================
    echo.
    echo   Expected one of:
    echo     %CD%\libmpv-2.dll
    echo     %CD%\mpv-2.dll
    echo     %CD%\mpv-1.dll
    echo.
    echo   Download the archive mpv-dev-x86_64-*.7z from:
    echo     https://github.com/shinchiro/mpv-winbuild-cmake/releases
    echo   (prefer a build WITHOUT the -v3 suffix to avoid Vulkan 1.1 issues)
    echo.
    echo   Extract libmpv-2.dll with 7-Zip and place it here:
    echo     %CD%\libmpv-2.dll
    echo.
    echo   Alternative (winget):
    echo     winget install -e --id shinchiro.mpv
    echo   then copy "C:\Program Files\mpv\mpv-2.dll" into %CD%\
    echo.
    pause
    exit /b 1
)

for %%f in (libmpv-2.dll mpv-2.dll mpv-1.dll) do (
    if exist "%%f" (
        for %%A in ("%%f") do set SIZE=%%~zA
        echo Found: %%f  ^(!SIZE! bytes^)
        if !SIZE! LSS 100000 (
            echo ERROR: %%f is too small ^(!SIZE! bytes^). File is corrupted.
            echo Delete it, re-download and place a valid DLL in project root.
            pause
            exit /b 1
        )
    )
)
echo.

REM --------------------------------------------------
REM [6] Verify python-mpv loads DLL from project root
REM --------------------------------------------------
echo Verifying python-mpv...
".venv\Scripts\python.exe" -c "import os,sys; root=os.getcwd(); os.environ['PATH']=root+os.pathsep+os.environ.get('PATH',''); hasattr(os,'add_dll_directory') and os.add_dll_directory(root); import mpv; print('  import mpv: OK')"
if errorlevel 1 (
    echo.
    echo WARNING: import mpv failed even with DLL in project root.
    echo Possible causes:
    echo   - bitness mismatch ^(need 64-bit DLL for 64-bit Python^)
    echo   - missing Vulkan runtime ^(install: winget install KhronosGroup.VulkanRT^)
    echo   - missing VC++ redistributable ^(winget install Microsoft.VCRedist.2015+.x64^)
    echo   - DLL built with newer API than python-mpv expects
    echo Run diagnose.bat for details.
    pause
    exit /b 1
)
echo.

echo ==============================================
echo   Install complete
echo ==============================================
echo   run.bat        - start application
echo   run_manual.bat - manual GUI
echo.
pause
exit /b 0