@echo off
setlocal
title e4d-render (Local RuneLite Dink Relay)

set "SCRIPT_DIR=%~dp0"
set "BIN="

if exist "%SCRIPT_DIR%e4d-render.exe" set "BIN=%SCRIPT_DIR%e4d-render.exe"
if not defined BIN if exist "%SCRIPT_DIR%..\e4d-render.exe" set "BIN=%SCRIPT_DIR%..\e4d-render.exe"
if not defined BIN if exist "%SCRIPT_DIR%..\target\release\e4d-render.exe" set "BIN=%SCRIPT_DIR%..\target\release\e4d-render.exe"
if not defined BIN (
    where e4d-render.exe >nul 2>&1
    if not errorlevel 1 set "BIN=e4d-render.exe"
)

if not defined BIN (
    echo Could not find e4d-render.exe next to this script or in target\release.
    echo Build it first with: cargo build --release
    pause
    exit /b 1
)

"%BIN%" quickstart %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo e4d-render exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
