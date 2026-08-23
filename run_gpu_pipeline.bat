@echo off
setlocal
cd /d "%~dp0"

echo Starting CrowdPulse GPU pipeline...
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0experiments\crowdpulse\run_gpu_pipeline.ps1"

if errorlevel 1 (
    echo.
    echo CrowdPulse GPU pipeline failed. Review the error shown above.
    pause
    exit /b 1
)

echo.
echo CrowdPulse GPU pipeline completed successfully.
pause
endlocal
