@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo ============================================================
echo   M35 HARD EXAMPLE FINE-TUNING - WEB DEMO (STREAMLIT)
echo   Mo trinh duyet tai: http://localhost:8501
echo ============================================================
echo. | ".venv\Scripts\streamlit.exe" run app_demo.py --browser.gatherUsageStats=false
pause
