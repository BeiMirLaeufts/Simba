@echo off
rem Simba-Training starten (Windows, Doppelklick).
chcp 65001 >nul
cd /d "%~dp0.."
set PY=
where py >nul 2>&1 && (py -3 -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1 && set PY=py -3)
if not defined PY (
  where python >nul 2>&1 && (python -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>&1 && set PY=python)
)
if not defined PY (
  echo FEHLER: Python 3.10 oder neuer fehlt.
  echo Download: https://www.python.org/downloads/windows/  ^(Haken bei "Add python.exe to PATH" setzen!^)
  pause & exit /b 1
)
where git >nul 2>&1 || (
  echo FEHLER: Git fehlt. Download: https://git-scm.com/download/win
  pause & exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo Lege Python-Umgebung ^(.venv^) an ...
  %PY% -m venv .venv || (echo FEHLER beim Anlegen der .venv & pause & exit /b 1)
)
set V=.venv\Scripts\python.exe
%V% -c "import torch" >nul 2>&1
if errorlevel 1 (
  nvidia-smi >nul 2>&1
  if errorlevel 1 (
    echo Keine NVIDIA-Grafikkarte gefunden - installiere torch fuer CPU ...
    %V% -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  ) else (
    echo NVIDIA-Grafikkarte gefunden - installiere torch mit CUDA ...
    %V% -m pip install torch --index-url https://download.pytorch.org/whl/cu124
  )
)
if exist requirements.txt %V% -m pip install -q -r requirements.txt
%V% -m pip install -q -r trainer\requirements.txt
set PYTHONPATH=%CD%\src;%PYTHONPATH%
%V% -m trainer %*
pause
