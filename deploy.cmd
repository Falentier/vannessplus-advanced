@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist ".venv" goto check_python
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if errorlevel 1 (
    echo This .venv is unusable or uses Python older than 3.12. Rename the .venv folder and re-run .\deploy.cmd to create a new one. 1>&2
    exit /b 1
)
goto check_ollama

:check_python
call python --version >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.12 or newer with "Add python.exe to PATH" enabled, then reopen the terminal. 1>&2
    exit /b 1
)
call python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if errorlevel 1 (
    echo Python on PATH must be version 3.12 or newer. Check python --version, update PATH, and reopen the terminal. 1>&2
    exit /b 1
)

:check_ollama
where ollama >nul 2>&1
if errorlevel 1 (
    echo Install Ollama and reopen the terminal before running .\deploy.cmd. 1>&2
    exit /b 1
)

call ollama list >nul 2>&1
if errorlevel 1 (
    echo Cannot reach Ollama. Start the Ollama app or check OLLAMA_HOST, then re-run .\deploy.cmd. 1>&2
    exit /b 1
)
call ollama show qwen3:8b >nul 2>&1
if errorlevel 1 (
    call ollama pull qwen3:8b || exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    call python -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" -m pip check || exit /b 1
".venv\Scripts\python.exe" -X utf8 -m unittest discover || exit /b 1

echo Setup complete. Run .\run.cmd to try the demo.
