@echo off
echo ===================================================
echo Running Supertrend CLI Analysis Pipeline
echo ===================================================
cd /d "%~dp0"
python run_analysis.py
pause

