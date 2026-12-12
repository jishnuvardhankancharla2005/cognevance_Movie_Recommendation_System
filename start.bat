@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "PORT=8000"
set "REBUILD=0"
set "OPEN_BROWSER=1"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--rebuild" (
    set "REBUILD=1"
) else if /I "%~1"=="--no-browser" (
    set "OPEN_BROWSER=0"
) else (
    set "PORT=%~1"
)
shift
goto :parse_args
:args_done

set "PID_FILE=%~dp0.cinematch.pid"
set "PORT_FILE=%~dp0.cinematch.port"
set "LOG_FILE=%~dp0outputs\server.log"

:: Locate a working Python 3 interpreter (avoiding Windows Store stub)
set "PY_CMD="
python -c "import sys" >nul 2>&1
if %ERRORLEVEL%==0 (
    set "PY_CMD=python"
) else (
    py -3 -c "import sys" >nul 2>&1
    if %ERRORLEVEL%==0 (
        set "PY_CMD=py -3"
    ) else (
        py -c "import sys" >nul 2>&1
        if %ERRORLEVEL%==0 set "PY_CMD=py"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3 was not found in PATH. Please install Python 3 and try again.
    exit /b 1
)

:: Check if already running
if exist "%PID_FILE%" (
    set "EXISTING_PID="
    set /p EXISTING_PID=<"%PID_FILE%"
    if not "!EXISTING_PID!"=="" (
        %PY_CMD% -c "import ctypes,ctypes.wintypes,sys; k=ctypes.windll.kernel32; h=k.OpenProcess(0x1000,False,int(sys.argv[1])); c=ctypes.wintypes.DWORD(); ok=bool(h and k.GetExitCodeProcess(h,ctypes.byref(c)) and c.value==259); k.CloseHandle(h) if h else None; sys.exit(0 if ok else 1)" "!EXISTING_PID!" >nul 2>&1
        if !ERRORLEVEL!==0 (
            if exist "%PORT_FILE%" set /p PORT=<"%PORT_FILE%"
            echo CineMatch dashboard is already running ^(PID !EXISTING_PID!^) at http://localhost:!PORT!
            if "%OPEN_BROWSER%"=="1" start "" "http://localhost:!PORT!"
            exit /b 0
        )
    )
    del /q "%PID_FILE%" >nul 2>&1
    del /q "%PORT_FILE%" >nul 2>&1
)

:: Build outputs and dashboard data if requested or missing
if "%REBUILD%"=="1" goto :rebuild
if not exist "dashboard\data.js" goto :rebuild
goto :launch

:rebuild
echo [CineMatch] Running training and export pipeline...
%PY_CMD% "src\train_eval.py"
if errorlevel 1 (
    echo [ERROR] src\train_eval.py failed. Install dependencies with: pip install -r requirements.txt
    exit /b 1
)
%PY_CMD% "src\rank_tune.py"
if errorlevel 1 (
    echo [ERROR] src\rank_tune.py failed.
    exit /b 1
)
%PY_CMD% "src\export.py"
if errorlevel 1 (
    echo [ERROR] src\export.py failed.
    exit /b 1
)

:launch
if not exist "dashboard\index.html" (
    echo [ERROR] dashboard\index.html not found.
    exit /b 1
)

if not exist "outputs" mkdir "outputs"

%PY_CMD% -c "import subprocess, sys; log = open(r'%LOG_FILE%', 'a', encoding='utf-8'); flags = subprocess.DETACHED_PROCESS + subprocess.CREATE_NEW_PROCESS_GROUP; p = subprocess.Popen([sys.executable, '-m', 'http.server', '%PORT%', '--bind', '127.0.0.1'], cwd=r'%~dp0dashboard', stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True, creationflags=flags); open(r'%PID_FILE%', 'w').write(str(p.pid)); open(r'%PORT_FILE%', 'w').write('%PORT%')"
if errorlevel 1 (
    echo [ERROR] Failed to launch the CineMatch dashboard server.
    exit /b 1
)

set "SERVER_PID="
if exist "%PID_FILE%" set /p SERVER_PID=<"%PID_FILE%"

if "%SERVER_PID%"=="" (
    echo [ERROR] Failed to record server PID.
    exit /b 1
)

:: Wait up to 3 seconds for the server to start listening
%PY_CMD% -c "import sys,time,urllib.request; exec('end=time.time()+3.0\nwhile time.time()<end:\n try:\n  urllib.request.urlopen(sys.argv[1],timeout=1)\n  break\n except Exception:\n  time.sleep(0.1)')" "http://127.0.0.1:%PORT%/" >nul 2>&1

%PY_CMD% -c "import ctypes,ctypes.wintypes,sys; k=ctypes.windll.kernel32; h=k.OpenProcess(0x1000,False,int(sys.argv[1])); c=ctypes.wintypes.DWORD(); ok=bool(h and k.GetExitCodeProcess(h,ctypes.byref(c)) and c.value==259); k.CloseHandle(h) if h else None; sys.exit(0 if ok else 1)" "%SERVER_PID%" >nul 2>&1
if not %ERRORLEVEL%==0 (
    echo [ERROR] Dashboard server exited immediately. Port %PORT% may already be in use.
    echo See outputs\server.log for details.
    del /q "%PID_FILE%" >nul 2>&1
    del /q "%PORT_FILE%" >nul 2>&1
    exit /b 1
)

echo CineMatch dashboard started ^(PID %SERVER_PID%^) at http://localhost:%PORT%
echo Run stop.bat to stop the server.

if "%OPEN_BROWSER%"=="1" start "" "http://localhost:%PORT%"

endlocal
exit /b 0
