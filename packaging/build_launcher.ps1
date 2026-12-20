# AI Video Enhancer - launcher / first-run setup build (one small exe)
#
#   powershell -ExecutionPolicy Bypass -File packaging\build_launcher.ps1
#
# Produces dist\launcher\ai-video-enhancer.exe (~50 MB, onefile):
#   1) fetch uv.exe (pinned version + zip sha256) -> packaging\build\uv.exe
#   2) zip the pure-Python app + assets           -> packaging\build\app.zip
#   3) PyInstaller onefile (python + tkinter + embedded uv.exe/app.zip/lock files)
#
# On first run the exe creates _internal\ next to itself (portable Python via uv,
# hash-pinned wheels from packaging\requirements-<set>.lock, app source) and asks
# which models to download inside the app.  See packaging/launcher.py.
#
# The old PyInstaller onedir bundle (packaging\build.ps1 -> dist\ai-video-enhancer\)
# remains as the offline/no-internet alternative.

param(
    [string]$Python = "C:\Python314\python.exe",
    [string]$UvVersion = "0.13.7",
    [string]$UvSha256 = "0cdc5b38fe5a8168ed6a25814f5ba43c21d313dd3187314fccb37b7cec46e021",
    [switch]$SkipUvDownload
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$build = Join-Path $PSScriptRoot "build"
New-Item -ItemType Directory -Force -Path $build | Out-Null

# --- 1) uv.exe (pinned) -----------------------------------------------------------
$uv = Join-Path $build "uv.exe"
$stamp = Join-Path $build "uv.stamp"
$want = "$UvVersion $UvSha256"
$have = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { "" }
if ((Test-Path $uv) -and ($have -eq $want)) {
    Write-Host "== 1/3 uv $UvVersion - already present ==" -ForegroundColor Cyan
} elseif ($SkipUvDownload) {
    if (-not (Test-Path $uv)) { throw "uv.exe missing at $uv and -SkipUvDownload was set" }
} else {
    Write-Host "== 1/3 Fetching uv $UvVersion ==" -ForegroundColor Cyan
    $zip = Join-Path $build "uv.zip"
    $url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
    Invoke-WebRequest -Uri $url -OutFile $zip
    $got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    if ($got -ne $UvSha256.ToLower()) {
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
        throw "uv.zip sha256 mismatch: got $got, expected $UvSha256"
    }
    $x = Join-Path $build "uv-unpack"
    if (Test-Path $x) { Remove-Item $x -Recurse -Force }
    Expand-Archive -Path $zip -DestinationPath $x -Force
    Copy-Item (Join-Path $x "uv.exe") $uv -Force
    Remove-Item $zip -Force
    Remove-Item $x -Recurse -Force
    Set-Content -Path $stamp -Value $want -NoNewline
}

# --- 2) app.zip --------------------------------------------------------------------
Write-Host "== 2/3 Building app.zip ==" -ForegroundColor Cyan
& $Python (Join-Path $PSScriptRoot "make_app_zip.py")
if ($LASTEXITCODE -ne 0) { throw "make_app_zip.py failed (exit $LASTEXITCODE)" }

# --- 3) PyInstaller onefile ----------------------------------------------------------
Write-Host "== 3/3 PyInstaller (onefile launcher) ==" -ForegroundColor Cyan
& $Python -m PyInstaller (Join-Path $PSScriptRoot "launcher.spec") --noconfirm `
    --distpath (Join-Path $repo "dist\launcher") `
    --workpath (Join-Path $build "pyi-work")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit $LASTEXITCODE)" }

$exe = Join-Path $repo "dist\launcher\ai-video-enhancer.exe"
if (-not (Test-Path $exe)) { throw "launcher exe not produced at $exe" }
$mb = [math]::Round((Get-Item $exe).Length / 1MB, 1)
$h = (Get-FileHash $exe -Algorithm SHA256).Hash.ToLower()
Write-Host "Done: $exe ($mb MB, sha256 $h)" -ForegroundColor Green
