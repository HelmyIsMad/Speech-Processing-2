@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Windows counterpart of run_inference.sh.
rem Runs Model Training\inference.py, preferring .venv\Scripts\python.exe
rem and falling back to python on PATH. With no arguments, classifies every
rem WAV file in test-samples\ with --top-k 3; otherwise passes arguments through.

set "REPO_DIR=%~dp0"

set "PYTHON=%REPO_DIR%.venv\Scripts\python.exe"
if exist "%PYTHON%" goto :have_python
set "PYTHON=python"
:have_python

if not "%~1"=="" goto :run_args

set "ARGS=--top-k 3"
set "FOUND="
for %%F in ("%REPO_DIR%test-samples\*.wav") do if exist "%%~F" (
    set "FOUND=1"
    set "ARGS=!ARGS! "%%~F""
)
if not defined FOUND (
    echo No WAV files found in %REPO_DIR%test-samples. 1>&2
    exit /b 1
)
set "INFERENCE_ARGS=!ARGS!"
goto :run

:run_args
set "INFERENCE_ARGS=%*"

:run
"%PYTHON%" "%REPO_DIR%Model Training\inference.py" %INFERENCE_ARGS%
exit /b %ERRORLEVEL%
