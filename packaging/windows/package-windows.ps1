#Requires -Version 5.1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$DistDir = Join-Path $RepoRoot "dist\VEXS-win64"

Write-Host "Building VEXS release binary for Windows x64..." -ForegroundColor Cyan
Push-Location $RepoRoot
try {
    cargo build --release -p vexs-ui --bin vexs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "assets") | Out-Null

$ExeSrc = Join-Path $RepoRoot "target\release\vexs.exe"
if (-not (Test-Path $ExeSrc)) {
    throw "Expected binary not found: $ExeSrc"
}

Copy-Item -Force $ExeSrc (Join-Path $DistDir "vexs.exe")
Copy-Item -Force (Join-Path $RepoRoot "assets\logo.png") (Join-Path $DistDir "assets\logo.png")
Copy-Item -Force (Join-Path $RepoRoot "README.md") (Join-Path $DistDir "README.md")
Copy-Item -Force (Join-Path $RepoRoot "LICENSE-MIT") (Join-Path $DistDir "LICENSE-MIT")
Copy-Item -Force (Join-Path $RepoRoot "LICENSE-APACHE") (Join-Path $DistDir "LICENSE-APACHE")

# Bundle shared FFmpeg DLLs beside vexs.exe so the folder runs standalone without global PATH setup.
$DllDirs = @()
if ($env:FFMPEG_DIR) {
    $DllDirs += (Join-Path $env:FFMPEG_DIR "bin")
}
if ($env:VCPKG_ROOT) {
    $DllDirs += (Join-Path $env:VCPKG_ROOT "installed\x64-windows\bin")
}

$CopiedDlls = 0
foreach ($Dir in $DllDirs) {
    if (Test-Path $Dir) {
        Get-ChildItem -Path $Dir -Filter "*.dll" | ForEach-Object {
            Copy-Item -Force $_.FullName (Join-Path $DistDir $_.Name)
            $CopiedDlls++
        }
    }
}

Write-Host "Portable package created cleanly at: $DistDir ($CopiedDlls DLL(s) bundled)" -ForegroundColor Green
