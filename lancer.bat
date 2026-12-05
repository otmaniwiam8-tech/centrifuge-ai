@echo off
cd /d "%~dp0"
set GEMINI_API_KEY=AQ.Ab8RN6LrO42UhlEoXu3rv9gAVffTScM80KFkqiDPCLGa9xCMDA
set LLM_PROVIDER=gemini
set GEMINI_MODEL=gemini-3.5-flash
python -m streamlit run app.py
pause