@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   Starting Supra Studio (Backend + Frontend)
echo ============================================

REM Ensure dataset is prepared
if not exist "data\train.bin" (
    echo [1/3] Preparing dataset...
    if not exist "data\input.txt" (
        python data\ingest_pdf.py --pdf tinyshakespeare_input.pdf --output data\input.txt
    )
    python data\prepare.py --input data\input.txt
)

REM Start FastAPI backend in its own window
echo [2/3] Launching FastAPI backend on http://127.0.0.1:8000 ...
start "Supra Backend" cmd /k "cd /d "%~dp0" && python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000"

REM Start React + Vite frontend in its own window
echo [3/3] Launching React + Vite Studio on http://localhost:5173 ...
start "Supra Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

REM Wait briefly for servers to boot, then open browser
timeout /t 4 /nobreak >nul
start "" "http://localhost:5173"

echo.
echo Supra Studio is launching in your browser (http://localhost:5173).
echo Close the "Supra Backend" and "Supra Frontend" windows to stop the servers.
endlocal
