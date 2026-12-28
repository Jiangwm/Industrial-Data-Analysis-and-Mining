@echo off
rem Start the Streamlit app in one step (double-click, or run from cmd).
rem Arguments are passed to scripts\start_app.ps1, e.g.: start_app.bat -Port 8502 -Headless
rem Uses PowerShell 7 (pwsh) when it is installed, otherwise Windows PowerShell 5.1.
setlocal
set "PS_EXE=powershell"
where pwsh >nul 2>nul && set "PS_EXE=pwsh"
%PS_EXE% -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_app.ps1" %*
if errorlevel 1 pause
