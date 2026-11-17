@echo off
setlocal

rem ==========================================================================
rem  pull_img.bat - pull phone screenshots in parallel
rem
rem  phone : /data/local/tmp/scd/shots
rem  local : <repo>\data\raw_img
rem
rem  Usage:
rem      tools\pull_img.bat [hdc-path-or-command] [device-id] [-Workers N]
rem
rem  Examples:
rem      tools\pull_img.bat
rem      tools\pull_img.bat "C:\SDK\toolchains\hdc.exe"
rem      tools\pull_img.bat "C:\SDK\toolchains\hdc.exe" 127.0.0.1:5555 -Workers 8
rem
rem  Environment overrides:
rem      HDC_EXE         hdc executable
rem      HDC_TARGET      device id when several phones are connected
rem      PULL_WORKERS    number of parallel transfers (default 4)
rem      PULL_LOCAL_DIR  alternative local destination
rem
rem  The transfer itself is done by pull_img.ps1: every picture is received
rem  as "<name>.part", its size is compared with the size on the phone, and
rem  only then is it moved into data\raw_img and deleted from the phone.
rem  Interrupting the script (Ctrl+C / unplugged cable) never loses or
rem  truncates a screenshot; run the same command again to continue.
rem ==========================================================================

if /i "%~1"=="-h"     goto :usage
if /i "%~1"=="--help" goto :usage
if /i "%~1"=="/?"     goto :usage

if not exist "%~dp0pull_img.ps1" (
    echo [ERROR] missing "%~dp0pull_img.ps1"
    exit /b 1
)

rem pwsh (PowerShell 7) is faster; Windows PowerShell 5.1 always exists.
set "PS=powershell.exe"
where pwsh.exe >nul 2>&1 && set "PS=pwsh.exe"

"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0pull_img.ps1" %*
exit /b %errorlevel%

:usage
echo Usage: tools\pull_img.bat [hdc-path-or-command] [device-id] [-Workers N]
echo.
echo   Copies every image from /data/local/tmp/scd/shots on the phone
echo   into this repository's data\raw_img, deleting each file from the
echo   phone only after the local copy has been verified.
echo.
echo   -Workers N   parallel transfers, default 4 (also PULL_WORKERS).
echo   hdc may also be given through HDC_EXE, the device id through
echo   HDC_TARGET, and the destination through PULL_LOCAL_DIR.
echo.
echo   Safe to interrupt: run the same command again to continue.
exit /b 0
