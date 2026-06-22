@echo off
cd /d "%~dp0\.."
py -3.12 -m streamlit run scripts\app_prediccion_diabetes.py
pause
