@echo off
title Genre Lens - Local Music Genre Classifier
cd /d "%~dp0.."
echo Starting Genre Lens...
echo Once ready, your browser will open http://127.0.0.1:5000 automatically.
echo Keep this window open while using Genre Lens (close it to stop the server).
echo.
".venv\Scripts\python.exe" web_app\app.py --open
if errorlevel 1 (
    echo.
    echo Genre Lens stopped with an error.
    pause
)

