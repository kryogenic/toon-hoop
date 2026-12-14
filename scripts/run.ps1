$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (Test-Path (Join-Path $ScriptDir "pyproject.toml")) {
    $RootDir = $ScriptDir
} else {
    $RootDir = Split-Path -Parent $ScriptDir
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -or -not (Get-Command ffprobe -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg and/or ffprobe not found on PATH. Install FFmpeg (e.g. 'winget install Gyan.FFmpeg') before processing videos or GIFs."
}

$VenvDir = Join-Path $RootDir ".venv"
$StampFile = Join-Path $VenvDir ".emote-cutout-installed"
$Extras = if ($env:EMOTE_CUTOUT_GPU -eq "1") { "[gpu]" } else { "" }

if (-not (Test-Path $StampFile)) {
    Write-Host "Setting up virtual environment in $VenvDir..."
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv $VenvDir
        uv pip install --python (Join-Path $VenvDir "Scripts\python.exe") -e "$RootDir$Extras"
    } else {
        $PyExe = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } elseif (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { throw "Python 3.10+ not found on PATH." }
        if ($PyExe -eq "py") {
            & py -3 -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
        & (Join-Path $VenvDir "Scripts\python.exe") -m pip install --upgrade pip
        & (Join-Path $VenvDir "Scripts\pip.exe") install -e "$RootDir$Extras"
    }
    New-Item -ItemType File -Path $StampFile -Force | Out-Null
}

& (Join-Path $VenvDir "Scripts\emote-cutout.exe") @args
exit $LASTEXITCODE
