$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location "$RootDir\frontend"
pnpm dev --port 3000
