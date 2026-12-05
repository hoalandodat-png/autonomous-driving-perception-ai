@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Dang khoi chay Vong lap Tien hoa Hang ngay (Champion vs Challenger)...
".venv\Scripts\python.exe" "src\daily_evolve.py" --mode auto
pause
