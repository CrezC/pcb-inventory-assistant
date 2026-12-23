@echo off
title PCB Inventory
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython
%PY% start.py %*
if errorlevel 1 pause
exit /b

:nopython
echo.
echo   Python is needed once. Install Python 3.12 from https://www.python.org/downloads/
echo   Tick "Add python.exe to PATH" on the first screen, then double-click this file again.
echo.
pause
