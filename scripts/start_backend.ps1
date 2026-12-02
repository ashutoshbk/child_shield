$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir
& "D:\ml_env\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
