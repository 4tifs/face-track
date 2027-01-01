$ErrorActionPreference = "Stop"

Write-Host "=== Face Track — Native Windows MSVC Build ===" -ForegroundColor Cyan

# Ensure generic x86-64 target (never target-cpu=native).
if ($env:RUSTFLAGS -and $env:RUSTFLAGS -match "target-cpu=native") {
    Write-Warning "Clearing target-cpu=native from RUSTFLAGS to ensure generic x86-64 portability."
    $env:RUSTFLAGS = ""
}

rustup target add x86_64-pc-windows-msvc

Write-Host "Running unit tests (including embedded YuNet ONNX check)..." -ForegroundColor Yellow
cargo test --release --target x86_64-pc-windows-msvc

Write-Host "Building release binary (x86_64-pc-windows-msvc)..." -ForegroundColor Yellow
cargo build --release --target x86_64-pc-windows-msvc

$exePath = "target\x86_64-pc-windows-msvc\release\face-track.exe"
if (-not (Test-Path $exePath)) {
    throw "Expected binary not found at $exePath"
}

$sizeBytes = (Get-Item $exePath).Length
$sizeMb = [Math]::Round($sizeBytes / 1MB, 2)
Write-Host ""
Write-Host "Build succeeded!" -ForegroundColor Green
Write-Host "EXE Path:   $((Resolve-Path $exePath).Path)"
Write-Host "Exact Size: $sizeBytes bytes ($sizeMb MB)"

# Optional DLL check if Visual Studio dumpbin is in PATH.
$dumpbin = Get-Command dumpbin -ErrorAction SilentlyContinue
if ($dumpbin) {
    Write-Host "`nLinked DLLs:" -ForegroundColor Yellow
    dumpbin /dependents $exePath
}

Write-Host "`nLaunching Face Track to confirm startup..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $exePath -PassThru
Start-Sleep -Seconds 3
if ($proc.HasExited) {
    Write-Error "face-track.exe exited early with code $($proc.ExitCode). Check face-track.log next to the exe or in %TEMP%."
} else {
    Write-Host "Confirmed: Face Track is running (PID $($proc.Id)) and window did not crash at startup!" -ForegroundColor Green
}
