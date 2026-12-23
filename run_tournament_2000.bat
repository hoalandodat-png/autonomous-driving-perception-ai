@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo Khoi chay Chuoi Huan luyen Xao tron San Ca Kho toi moc 2.000 anh...
".venv\Scripts\python.exe" src\shuffled_tournament_evolve.py %*
pause
