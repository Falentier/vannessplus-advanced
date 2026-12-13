@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Run .\deploy.cmd from this folder first. 1>&2
    exit /b 1
)

"%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0assistant.py" %*
exit /b %errorlevel%
