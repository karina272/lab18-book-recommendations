@echo off
cd /d "%~dp0"
if not exist ".env18\Scripts\python.exe" (
  py -3.13 -m venv .env18 || py -3.12 -m venv .env18 || py -3.11 -m venv .env18 || python -m venv .env18 || goto fail
)
if not exist .env18\ready18 (
  .env18\Scripts\python.exe -m pip install -r requirements.txt || goto fail
  echo installed>.env18\ready18
)
.env18\Scripts\python.exe app.py || goto fail
exit /b
:fail
echo Setup failed. Check internet connection and Python 3.11-3.13 installation.
pause
