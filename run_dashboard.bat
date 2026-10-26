@echo off
echo ===================================================
echo Starting Supertrend Quantitative Analysis Dashboard
echo ===================================================
cd /d "%~dp0"
streamlit run app.py
pause

