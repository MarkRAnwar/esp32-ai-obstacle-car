@echo off
title Install Trained Colab Model
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    py -3.13 install_trained_model.py %*
) else (
    python install_trained_model.py %*
)

echo.
pause
