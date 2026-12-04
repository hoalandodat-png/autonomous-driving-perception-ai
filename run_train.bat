@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Dang chay Pipeline M35: Hard Example Fine-Tuning ...
".venv\Scripts\python.exe" run_pipeline_m35.py
pause
