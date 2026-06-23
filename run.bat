@echo off
REM ============================================================
REM  MANTHAN RAG - one-click dev startup
REM  Infra (Redis + Neo4j) in Docker; API + Worker + Frontend native.
REM  Double-click this file, or run:  run.bat
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================
echo   MANTHAN RAG - starting full stack
echo ============================================
echo.

REM --- 1. Infra: Redis + Neo4j (Docker) ---
echo [1/4] Starting Redis + Neo4j (Docker)...
docker compose up -d redis neo4j
if errorlevel 1 (
  echo.
  echo ERROR: Docker failed. Is Docker Desktop running?
  pause
  exit /b 1
)

REM --- 2. API (FastAPI / uvicorn) on :8000 ---
echo [2/4] Starting API on http://localhost:8000 ...
start "MANTHAN API" /D "%~dp0backend" cmd /k "call .venv\Scripts\activate.bat && uvicorn app.main:app --reload --port 8000"

REM --- 3. Celery worker (ingestion queue, BGE model) ---
echo [3/4] Starting Celery worker (ingestion queue)...
start "MANTHAN Worker" /D "%~dp0backend" cmd /k "call .venv\Scripts\activate.bat && celery -A app.core.background_tasks worker --loglevel=info -Q ingestion,celery"

REM --- 4. Frontend (Next.js) on :3000 ---
echo [4/4] Starting Frontend on http://localhost:3000 ...
start "MANTHAN Frontend" /D "%~dp0frontend" cmd /k "npm run dev"

echo.
echo ============================================
echo   All started in separate windows:
echo     API       http://localhost:8000/docs
echo     Frontend  http://localhost:3000
echo     Neo4j     http://localhost:7474   (neo4j / manthan-graph)
echo ============================================
echo.
echo NOTE: Worker needs ~30-60s to load the BGE model before it
echo       accepts jobs. Wait for "celery@... ready." in its window.
echo.
echo Stop everything any time with:  stop.bat
echo.
pause
