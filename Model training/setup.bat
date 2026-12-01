@echo off
setlocal
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul && set "PY=py -3"

%PY% -c "import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,14)))"
if errorlevel 1 (
  echo Python 3.10 - 3.14 is required. Install it from https://www.python.org/downloads/
  goto :fail
)

if not exist requirements.txt (
  echo requirements.txt was not found next to this script.
  goto :fail
)

set "VENV=..\.venv"
if not exist "%VENV%\Scripts\python.exe" %PY% -m venv "%VENV%"
if errorlevel 1 goto :fail

"%VENV%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail

echo.
echo Installation finished.
echo   Web app:  ..\.venv\Scripts\python app.py
echo   One file: ..\.venv\Scripts\python predict.py voice.wav
pause
exit /b 0

:fail
echo.
echo Installation failed. See the message above.
pause
exit /b 1
