@echo off
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

if exist "%SCRIPT_DIR%\pyproject.toml" (
    set "ROOT_DIR=%SCRIPT_DIR%"
) else (
    for %%I in ("%SCRIPT_DIR%\..") do set "ROOT_DIR=%%~fI"
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo Warning: ffmpeg not found on PATH. Install FFmpeg ^(e.g. winget install Gyan.FFmpeg^) before processing videos or GIFs. 1>&2
)
where ffprobe >nul 2>nul
if errorlevel 1 (
    echo Warning: ffprobe not found on PATH. Install FFmpeg ^(e.g. winget install Gyan.FFmpeg^) before processing videos. 1>&2
)

set "VENV_DIR=%ROOT_DIR%\.venv"
set "STAMP_FILE=%VENV_DIR%\.emote-cutout-installed"
set "EXTRAS="
if "%EMOTE_CUTOUT_GPU%"=="1" set "EXTRAS=[gpu]"

if not exist "%STAMP_FILE%" (
    echo Setting up virtual environment in "%VENV_DIR%"... 1>&2
    where uv >nul 2>nul
    if not errorlevel 1 (
        uv venv "%VENV_DIR%"
        if errorlevel 1 exit /b 1
        uv pip install --python "%VENV_DIR%\Scripts\python.exe" -e "%ROOT_DIR%%EXTRAS%"
        if errorlevel 1 exit /b 1
    ) else (
        set "PY_CMD="
        where py >nul 2>nul && set "PY_CMD=py -3"
        if "!PY_CMD!"=="" (
            where python >nul 2>nul && set "PY_CMD=python"
        )
        if "!PY_CMD!"=="" (
            echo Error: Python 3.10+ not found on PATH. 1>&2
            exit /b 1
        )
        !PY_CMD! -m venv "%VENV_DIR%"
        if errorlevel 1 exit /b 1
        "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
        if errorlevel 1 exit /b 1
        "%VENV_DIR%\Scripts\pip.exe" install -e "%ROOT_DIR%%EXTRAS%"
        if errorlevel 1 exit /b 1
    )
    type nul > "%STAMP_FILE%"
)

"%VENV_DIR%\Scripts\emote-cutout.exe" %*
exit /b %ERRORLEVEL%
