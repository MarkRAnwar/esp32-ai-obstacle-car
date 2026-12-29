@echo off
title ESP32 4WD AI Obstacle Car - Minimalist Physics & SPICE Cinema
cd /d "%~dp03d_circuit_viewer"
echo Launching Interactive 1:1 MuJoCo + LTspice Cinema on http://127.0.0.1:8765/sim_cinema.html ...
start "" "http://127.0.0.1:8765/sim_cinema.html"
node server.mjs
pause
