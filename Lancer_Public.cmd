@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Lancer_Public.ps1"
set "RESULT=%ERRORLEVEL%"
echo.
if not "%RESULT%"=="0" echo Le lancement a echoue. Consultez les journaux dans %%LOCALAPPDATA%%\ONZEStudio.
pause
exit /b %RESULT%
