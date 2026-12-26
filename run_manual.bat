@echo off
chcp 65001 >nul
cd /d "%~dp0"
python video_engine.py
pause