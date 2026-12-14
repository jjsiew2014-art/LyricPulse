<# Builds a standalone Windows x64 bundle in an isolated, backend-specific venv. #>
param(
    [ValidateSet("cpu", "cuda")][string]$Backend = "cpu",
    [string]$RustTarget = "x86_64-pc-windows-msvc",
    [string]$VenvDir = "",
    [string]$DistDir = "",
    [string]$BasePython = "",
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..")).Path
if (-not $VenvDir) { $VenvDir = Join-Path $ProjectRoot ".venv-release-$Backend" }
if (-not $DistDir) { $DistDir = Join-Path $ProjectRoot "dist\release-$Backend" }
if (-not $BasePython) {
    $DevPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    $BasePython = if (Test-Path -LiteralPath $DevPython) { $DevPython } else { "python" }
}
$PythonBin = Join-Path $VenvDir "Scripts\python.exe"
$WheelDir = Join-Path $DistDir "wheels"
$SpecFile = Join-Path $ProjectRoot "packaging\karaoke_studio.spec"
$AiExtra = ".[ai-$Backend,packaging]"
$EffectiveTarget = $RustTarget
if (-not $PSBoundParameters.ContainsKey("RustTarget")) {
    $HostInfo = (& rustc -vV | Out-String)
    if ($LASTEXITCODE -ne 0) { throw "Rust toolchain is unavailable" }
    if ($HostInfo -match "x86_64-pc-windows-gnu") { $EffectiveTarget = "x86_64-pc-windows-gnu" }
}
if ($DryRun) {
    Write-Host "[Dry-Run] Isolated Windows x64 $Backend release: $VenvDir"
    Write-Host "rustup target add $EffectiveTarget"
    Write-Host "$PythonBin -m pip install $AiExtra"
    Write-Host "$PythonBin -m maturin build --release --locked --target $EffectiveTarget --out $WheelDir"
    Write-Host "Install newest karaoke_studio-*.whl; stage native ffmpeg + ffprobe + licensed fonts"
    Write-Host "PyInstaller -> $DistDir; verify frozen --self-test; archive standalone bundle"
    exit 0
}
Set-Location -LiteralPath $ProjectRoot
if (Test-Path -LiteralPath (Join-Path $DistDir "LyricPulse")) { throw "Output already exists; choose a new -DistDir" }
if (-not (Test-Path -LiteralPath $PythonBin)) {
    & $BasePython -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Cannot create isolated release venv" }
}
& $PythonBin -c "import struct,sys; assert sys.platform=='win32' and struct.calcsize('P')==8, 'Use native Windows x64 Python'; import importlib.metadata as m; names={d.metadata['Name'].lower().replace('_','-') for d in m.distributions()}; assert not ({'onnxruntime-gpu'} & names) if '$Backend'=='cpu' else not ({'onnxruntime'} & names), 'CPU/GPU ORT environments must not be mixed; use a fresh VenvDir'"
if ($LASTEXITCODE -ne 0) { throw "Release environment preflight failed" }
& rustup target add $EffectiveTarget
if ($LASTEXITCODE -ne 0) { throw "Rust target installation failed" }
& $PythonBin -m pip install $AiExtra
if ($LASTEXITCODE -ne 0) { throw "Release dependency installation failed" }
& $PythonBin -m pip check
if ($LASTEXITCODE -ne 0) { throw "Release dependency consistency check failed" }
& $PythonBin (Join-Path $ProjectRoot "scripts\prepare_release_assets.py")
if ($LASTEXITCODE -ne 0) { throw "Native FFmpeg/FFprobe/font assets preparation failed" }
New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null
& $PythonBin -m maturin build --release --locked --target $EffectiveTarget --interpreter $PythonBin --out $WheelDir
if ($LASTEXITCODE -ne 0) { throw "Rust bridge release wheel build failed" }
$LatestWheel = Get-ChildItem -LiteralPath $WheelDir -Filter "karaoke_studio-*.whl" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $LatestWheel) { throw "No karaoke_studio release wheel found" }
& $PythonBin -m pip install --force-reinstall --no-deps $LatestWheel.FullName
if ($LASTEXITCODE -ne 0) { throw "Release wheel installation failed" }
$env:LYRICPULSE_AI_BACKEND = $Backend
& $PythonBin -m PyInstaller --noconfirm --clean --distpath $DistDir --workpath (Join-Path $ProjectRoot "build\release-$Backend") $SpecFile
if ($LASTEXITCODE -ne 0) { throw "PyInstaller application build failed" }
$OutFolder = Join-Path $DistDir "LyricPulse"
if (-not (Test-Path -LiteralPath (Join-Path $OutFolder "LyricPulse.exe"))) { throw "Frozen application is missing" }
& $PythonBin (Join-Path $ProjectRoot "scripts\verify_frozen_bundle.py") $OutFolder --report (Join-Path $DistDir "frozen-selftest.json")
if ($LASTEXITCODE -ne 0) { throw "Frozen self-test failed; release archive creation aborted" }
$ZipOut = Join-Path $DistDir "LyricPulse-win64-$Backend.zip"
if (Test-Path -LiteralPath $ZipOut) { throw "Archive already exists; choose a new DistDir" }
& $PythonBin (Join-Path $ProjectRoot "scripts\build_installer_payload.py") zip $OutFolder $ZipOut
if ($LASTEXITCODE -ne 0) { throw "ZIP64 archive/CRC validation failed" }
Write-Host "Built $ZipOut and frozen-selftest.json. External-machine acceptance is still required before publishing."
