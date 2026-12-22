@echo off
rem VSLM-1 running engine launcher for Windows: double-click this file.
setlocal
cd /d "%~dp0"

python --version >nul 2>nul
if errorlevel 1 (
  echo Python was not found.
  echo Install Python 3.10 or newer from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)

python -c "import torch, tokenizers" >nul 2>nul
if errorlevel 1 (
  echo Installing the two needed packages: torch and tokenizers ...
  python -m pip install --upgrade torch tokenizers
  if errorlevel 1 (
    echo Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

python chat.py %*
echo.
pause
endlocal
