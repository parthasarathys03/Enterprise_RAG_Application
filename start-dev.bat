@echo off
REM Redis via Docker; API + worker + frontend local dev mode.

echo [1/4] pull+run redis (docker, port 6379 published)...
docker rm -f manthan-redis >nul 2>&1
docker pull redis:7-alpine
docker run -d --name manthan-redis -p 6379:6379 redis:7-alpine
if errorlevel 1 (
    echo Redis container failed to start.
    pause
    exit /b 1
)

echo [2/4] waiting for redis...
timeout /t 3 /nobreak >nul

echo [3/4] starting backend api + celery worker (local venv)...
start "manthan-api" cmd /k "cd /d %~dp0backend && call .venv\Scripts\activate && uvicorn app.main:app --reload"
start "manthan-worker" cmd /k "cd /d %~dp0backend && call .venv\Scripts\activate && celery -A app.core.background_tasks worker --loglevel=info -Q ingestion,celery,parse,embed,graph"

echo [4/4] starting frontend (local dev)...
start "manthan-frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo All started. Redis in Docker; api/worker/frontend local windows.
