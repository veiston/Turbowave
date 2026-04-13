@echo off

REM Installer for spectogram
winget install Python.Python.3.14
pip install -r requirements.txt
python spectogram.py
