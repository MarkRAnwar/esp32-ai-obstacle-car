@echo off
title ESP32 AI Obstacle Car - PC Dashboard
cd /d "%~dp0pc_ai_dashboard"

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.13 app.py
) else (
    python app.py
)

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Dashboard exited with code %errorlevel%.
    pause
)
