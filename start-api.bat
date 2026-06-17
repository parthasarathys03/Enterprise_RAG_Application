@echo off
cd /d "C:\Users\New User\Music\rag-new-manthan\backend"
".venv\Scripts\uvicorn.exe" app.main:app --reload --port 8000
pause
