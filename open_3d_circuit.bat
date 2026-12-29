@echo off
title ESP32 4WD AI Obstacle Car - 3D Circuit Studio
cd /d "%~dp03d_circuit_viewer"
echo Starting 3D Circuit Studio on http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
node server.mjs
pause
