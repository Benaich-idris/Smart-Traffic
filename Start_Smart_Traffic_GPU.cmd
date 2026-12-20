@echo off
setlocal
title Smart Traffic 6.2 - GPU
cd /d "%~dp0"
if /i "%CONDA_DEFAULT_ENV%"=="vehicle-tracking-gpu" goto ready
if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" (
    call "%USERPROFILE%\anaconda3\condabin\conda.bat" activate vehicle-tracking-gpu
) else if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" (
    call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate vehicle-tracking-gpu
) else (
    call conda activate vehicle-tracking-gpu
)
if /i not "%CONDA_DEFAULT_ENV%"=="vehicle-tracking-gpu" goto noenv
:ready
python -c "import torch,cv2,ultralytics,PySide6.QtWidgets; print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'); raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto failed
python -m smart_traffic
if errorlevel 1 goto failed
exit /b 0
:noenv
echo Cannot activate vehicle-tracking-gpu. See docs/usage.md for PowerShell instructions.
pause
exit /b 1
:failed
echo Check the error above. No packages were changed.
pause
exit /b 1
