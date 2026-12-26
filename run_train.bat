@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Dang chay Pipeline Nen tang 5 Giai doan (Zero-Leakage & Controlled Ablation)...
".venv\Scripts\python.exe" run_pipeline_m35.py
pause
