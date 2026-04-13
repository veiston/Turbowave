@echo off

REM Installer for spectogram
winget install Python.Python.3.14
pip install -r requirements.txt
set "PYTHON_CMD=python"
set "SCRIPT_DIR=%~dp0"

%PYTHON_CMD% "%SCRIPT_DIR%spectogram.py"
