@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
echo [STREAMLIT WEB DEMO] He thong Nhan thuc Thi giac Giao thong cho Xe Tu Hanh
echo Mo trinh duyet tai: http://localhost:8501
echo. | ".venv\Scripts\streamlit.exe" run app_demo.py --browser.gatherUsageStats=false
pause
