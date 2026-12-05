@echo off
cd /d "%~dp0"
set GEMINI_API_KEY=
set LLM_PROVIDER=gemini
set GEMINI_MODEL=gemini-3.5-flash
python -m streamlit run app.py
pause