@echo off
python train.py
if errorlevel 1 (
    echo.
    echo [ERROR] Training failed, check the messages above.
    pause
    exit /b 1
)
pause
