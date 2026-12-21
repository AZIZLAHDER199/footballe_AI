@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set "ONZE_PYTHON=.venv\Scripts\python.exe"
if not exist "%ONZE_PYTHON%" set "ONZE_PYTHON=python"
"%ONZE_PYTHON%" -m app.studio --open
if errorlevel 1 (
  echo Echec du lancement. Voir README.md pour les dependances et le port.
  pause
  exit /b 1
)
endlocal
