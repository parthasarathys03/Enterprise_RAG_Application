@echo off
cd /d "C:\Users\New User\Music\rag-new-manthan\backend"
".venv\Scripts\celery.exe" -A app.core.background_tasks worker --loglevel=info -Q ingestion,celery --pool=solo
pause
