@echo off
setlocal
cd /d "%~dp0\..\.."
echo Starting CrowdPulse GPU pipeline...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_gpu_pipeline.ps1" %*
if errorlevel 1 (
  echo.
  echo Pipeline stopped with an error. Review the message above.
  pause
  exit /b 1
)
echo.
echo Pipeline completed successfully.
pause
