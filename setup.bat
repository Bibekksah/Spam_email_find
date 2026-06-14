@echo off
REM Spam Email Classifier - Quick Setup Script (Windows)
REM This script sets up the project environment and runs the training pipeline

echo.
echo ================================================
echo Spam Email Classifier - Quick Setup
echo ================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH.
    echo Please install Python 3.7 or higher from https://www.python.org
    pause
    exit /b 1
)

echo.
for /f "tokens=*" %%i in ('python --version') do set PYTHON_VERSION=%%i
echo ^ Python found: %PYTHON_VERSION%
echo.

REM Create virtual environment
echo Creating virtual environment...
if not exist "venv" (
    python -m venv venv
    echo ^ Virtual environment created
) else (
    echo ^ Virtual environment already exists
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip -q

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt -q
echo ^ Dependencies installed
echo.

REM Create models directory
echo Creating models directory...
if not exist "models" (
    mkdir models
)
echo ^ Models directory ready
echo.

REM Run training
echo Starting model training...
echo This may take a minute...
echo.
python train.py

echo.
echo ================================================
echo Setup complete!
echo ================================================
echo.
echo Next steps:
echo 1. Run predictions interactively: python predict.py
echo 2. Test with a message: python predict.py "Your message here"
echo.
echo For more information, see README.md
echo.
pause
