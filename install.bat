@echo off
chcp 65001 >nul
echo === Установка Video Engine ===
python -m pip install --upgrade pip
python -m pip install PySide6 numpy python-mpv av
if errorlevel 1 (
    echo Ошибка установки. Проверьте Python и pip.
    pause
    exit /b 1
)
echo.
echo Установка завершена.
echo Для запуска демо: run.bat
pause