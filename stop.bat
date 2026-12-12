@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "PORT=8000"
if not "%~1"=="" set "PORT=%~1"

set "PID_FILE=%~dp0.cinematch.pid"
set "PORT_FILE=%~dp0.cinematch.port"
set "STOPPED=0"

if exist "%PORT_FILE%" (
    if "%~1"=="" set /p PORT=<"%PORT_FILE%"
)

if exist "%PID_FILE%" (
    set "SERVER_PID="
    set /p SERVER_PID=<"%PID_FILE%"
    if not "!SERVER_PID!"=="" (
        powershell -NoProfile -Command "$p = Get-Process -Id !SERVER_PID! -ErrorAction SilentlyContinue; if ($p) { Stop-Process -Id !SERVER_PID! -Force -ErrorAction SilentlyContinue; exit 0 } else { exit 1 }" >nul 2>&1
        if !ERRORLEVEL!==0 (
            echo Stopped CineMatch dashboard server ^(PID !SERVER_PID!^).
            set "STOPPED=1"
        )
    )
    del /q "%PID_FILE%" >nul 2>&1
)

if exist "%PORT_FILE%" del /q "%PORT_FILE%" >nul 2>&1

if "!STOPPED!"=="0" (
    for /f "tokens=5" %%A in ('netstat -ano -p TCP 2^>nul ^| findstr ":!PORT! " ^| findstr "LISTENING"') do (
        set "PORT_PID=%%A"
        if not "!PORT_PID!"=="0" (
            powershell -NoProfile -Command "$p = Get-Process -Id !PORT_PID! -ErrorAction SilentlyContinue; if ($p -and $p.ProcessName -like 'python*') { Stop-Process -Id !PORT_PID! -Force -ErrorAction SilentlyContinue; exit 0 } else { exit 1 }" >nul 2>&1
            if !ERRORLEVEL!==0 (
                echo Stopped CineMatch dashboard server on port !PORT! ^(PID !PORT_PID!^).
                set "STOPPED=1"
            )
        )
    )
)

if "!STOPPED!"=="0" (
    echo CineMatch dashboard server is not running.
)

endlocal
exit /b 0
