<# Build a new Windows CPU beta installer without replacing previous releases. #>
param(
    [string]$VenvDir = ".venv-release-cpu",
    [string]$AppBundleDir = "dist\release-cpu\LyricPulse",
    [string]$BuildDir = "build\beta-setup",
    [string]$OutputFile = "release\LyricPulse_v0.1.0_windows_x64_setup.exe",
    [switch]$SkipAppBuild
)
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..")).Path
function Project-Path([string]$Path) {
    if ([IO.Path]::IsPathRooted($Path)) { return $Path }
    return Join-Path $ProjectRoot $Path
}
$VenvDir = Project-Path $VenvDir
$AppBundleDir = Project-Path $AppBundleDir
$BuildDir = Project-Path $BuildDir
$OutputFile = Project-Path $OutputFile
$PythonBin = Join-Path $VenvDir "Scripts\python.exe"
$AppZipPath = Join-Path $BuildDir "app_payload.zip"
$SetupGuiDistDir = Join-Path $BuildDir "setup_gui"
$SetupGuiExe = Join-Path $SetupGuiDistDir "LyricPulseSetupGUI.exe"
$LauncherExe = Join-Path $ProjectRoot "packaging\setup_launcher\target\release\setup_launcher.exe"
if (Test-Path -LiteralPath $OutputFile) { throw "Installer already exists; choose a new OutputFile" }
if (Test-Path -LiteralPath $AppZipPath) { throw "Build payload already exists; choose a new BuildDir" }
Set-Location -LiteralPath $ProjectRoot
if (-not $SkipAppBuild) {
    & (Join-Path $ProjectRoot "scripts\build_windows_x64.ps1") -Backend cpu -VenvDir $VenvDir -DistDir (Split-Path -Parent $AppBundleDir)
    if (-not $?) { throw "Standalone CPU application build failed" }
}
if (-not (Test-Path -LiteralPath $PythonBin)) { throw "Isolated CPU build Python is missing" }
& $PythonBin -m pip check
if ($LASTEXITCODE -ne 0) { throw "Build dependencies are inconsistent" }
if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot "packaging\LyricPulse.ico"))) {
    & $PythonBin (Join-Path $ProjectRoot "packaging\make_icon.py")
    if ($LASTEXITCODE -ne 0) { throw "Icon generation failed; install packaging extras (including Pillow)" }
}
New-Item -ItemType Directory -Force -Path $BuildDir, $SetupGuiDistDir | Out-Null
& $PythonBin (Join-Path $ProjectRoot "scripts\verify_frozen_bundle.py") $AppBundleDir --report (Join-Path $BuildDir "frozen-selftest.json")
if ($LASTEXITCODE -ne 0) { throw "Frozen application failed release self-test; installer build aborted" }
& $PythonBin (Join-Path $ProjectRoot "scripts\build_installer_payload.py") zip $AppBundleDir $AppZipPath
if ($LASTEXITCODE -ne 0) { throw "ZIP64 payload/CRC validation failed" }
$Freeze = Start-Process -FilePath $PythonBin -ArgumentList "-m PyInstaller --noconfirm --clean --distpath `"$SetupGuiDistDir`" --workpath `"$(Join-Path $BuildDir 'pyinstaller_setup')`" `"$(Join-Path $ProjectRoot 'packaging\setup_gui.spec')`"" -WorkingDirectory $ProjectRoot -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $BuildDir "setup-freeze-stdout.log") -RedirectStandardError (Join-Path $BuildDir "setup-freeze-stderr.log")
if ($Freeze.ExitCode -ne 0) { throw "Installer GUI freeze failed; inspect setup-freeze-stderr.log" }
& cargo build --release --locked --manifest-path (Join-Path $ProjectRoot "packaging\setup_launcher\Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "Rust SFX launcher build failed" }
if (-not (Test-Path -LiteralPath $SetupGuiExe) -or -not (Test-Path -LiteralPath $LauncherExe)) { throw "Setup components are missing" }
& $PythonBin (Join-Path $ProjectRoot "scripts\build_installer_payload.py") assemble $LauncherExe $SetupGuiExe $AppZipPath $OutputFile
if ($LASTEXITCODE -ne 0) { throw "Installer assembly/offset verification failed" }
Write-Host "Built new candidate: $OutputFile. Existing release installers were not replaced."
