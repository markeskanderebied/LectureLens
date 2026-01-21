@echo off
TITLE Smart Lecture Monitor System

echo ========================================================
echo   STARTING GRADUATION PROJECT (Backend + Frontend + AI)
echo ========================================================

:: 1. Start Database/Backend (New Window)
start "Backend Server (Port 8081)" cmd /k "cd backend && uvicorn main:app --reload --port 8081"
echo [1/3] Backend Started... waiting 5 seconds for DB to wake up...
timeout /t 5

:: 2. Start Dashboard (New Window)
start "Streamlit Dashboard" cmd /k "cd frontend && streamlit run dashboard.py"
echo [2/3] Dashboard Started...

:: 3. Start AI Engine (New Window)
:: Only starts after everything else is ready
echo [3/3] Starting AI Engine...
timeout /t 3
start "AI Camera Engine" cmd /k "python live_demo.py"

echo ========================================================
echo   SYSTEM IS LIVE. DO NOT CLOSE THIS WINDOW.
echo ========================================================
pause