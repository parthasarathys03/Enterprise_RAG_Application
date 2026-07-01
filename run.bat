@echo off
REM ============================================================
REM  MANTHAN RAG - all services in the current terminal
REM  Redis in Docker (detached); API + Worker in background
REM  (no new windows); Frontend in foreground.
REM  Ctrl+C stops the frontend.  stop.bat kills everything.
REM ============================================================
setlocal
cd /d "%~dp0"

echo ============================================
echo   MANTHAN RAG - starting full stack
echo ============================================
echo.

REM --- 1. Infra: Redis + Neo4j (Docker, detached) ---
echo [1/4] Starting Redis + Neo4j (Docker)...
docker compose up -d redis neo4j
if errorlevel 1 (
  echo.
  echo ERROR: Docker failed. Is Docker Desktop running?
  pause
  exit /b 1
)

REM --- 2. API (FastAPI / uvicorn) - background, same terminal ---
echo [2/4] Starting API on http://localhost:8000 ...
start "" /B /D "%~dp0backend" cmd /c "call .venv\Scripts\activate.bat && uvicorn app.main:app --reload --port 8000"

REM --- 3. Celery worker - background, same terminal ---
echo [3/4] Starting Celery worker (ingestion queue)...
start "" /B /D "%~dp0backend" cmd /c "call .venv\Scripts\activate.bat && celery -A app.core.background_tasks worker --loglevel=info -Q ingestion,celery"

REM --- 4. Frontend (Next.js) - foreground, keeps terminal alive ---
echo [4/4] Starting Frontend on http://localhost:3000 ...
echo.
echo ============================================
echo   API       http://localhost:8000/docs
echo   Frontend  http://localhost:3000
echo   Neo4j     http://localhost:7474  (neo4j / manthan-graph)
echo   Worker    loading BGE model (~60s before ready)
echo ============================================
echo.
echo Ctrl+C stops the frontend.  Run stop.bat to kill everything.
echo.
cd /d "%~dp0frontend"
REM  `npm install` first so a freshly-pulled dependency (e.g. a new
REM  tailwind plugin) can't 500 the whole UI. No-op when deps are in
REM  sync, so the cost is only paid right after a pull.
call npm install
npm run dev
