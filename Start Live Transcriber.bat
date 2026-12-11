@echo off
cd /d "%~dp0"

where py >nul 2>nul && (set PY=py) || (set PY=python)
%PY% --version >nul 2>nul
if errorlevel 1 (
    echo Python was not found.
    echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

%PY% -c "import faster_whisper, pyaudiowpatch, numpy" >nul 2>nul
if errorlevel 1 (
    echo Installing faster-whisper, pyaudiowpatch and numpy...
    %PY% -m pip install --upgrade faster-whisper pyaudiowpatch numpy
    if errorlevel 1 (
        echo Install failed. See the messages above.
        pause
        exit /b 1
    )
)

where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    %PY% -c "import importlib.util as u, sys; sys.exit(0 if u.find_spec('nvidia.cublas') and u.find_spec('nvidia.cudnn') else 1)" >nul 2>nul
    if errorlevel 1 (
        echo NVIDIA card found: installing CUDA libraries for GPU mode. This is a large download, about 1 GB...
        %PY% -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
        if errorlevel 1 (
            echo GPU library install failed. The app still works with NVIDIA GPU unticked.
            pause
        )
    )
)

%PY% live_transcriber.py %*
if errorlevel 1 pause
