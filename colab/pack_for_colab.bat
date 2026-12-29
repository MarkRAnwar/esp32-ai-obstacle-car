@echo off
title Pack Dataset for Google Colab
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.13 prepare_colab_package.py
) else (
    python prepare_colab_package.py
)

echo.
pause
