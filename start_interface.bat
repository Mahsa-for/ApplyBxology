# Quick start script for Windows
# Double-click this file to launch the web interface

@echo off
echo ========================================
echo  KG-LLM Pipeline Web Interface
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python from https://www.python.org/
    pause
    exit /b 1
)

echo Checking dependencies...
echo.

REM Check if streamlit is installed
python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo Streamlit not found. Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Failed to install dependencies
        pause
        exit /b 1
    )
)

echo.
echo Starting web interface...
echo.
echo The interface will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo.

REM Set environment variable to prevent torch module inspection issues
set STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

streamlit run src\interface\app.py

pause
