param(
  [string]$Port = "",
  [switch]$NoBuild
)
$ErrorActionPreference = "Stop"

# =====================================================================
# Tim arduino-cli (portable - chay duoc tren bat ky may nao)
# Thu tu uu tien: ARDUINO_CLI > PATH > Arduino CLI > Arduino IDE
# =====================================================================
$cli = $null
if ($env:ARDUINO_CLI) { $cli = $env:ARDUINO_CLI }
if (-not $cli) {
  $cmd = Get-Command arduino-cli -ErrorAction SilentlyContinue
  if ($cmd) { $cli = $cmd.Source }
}
if (-not $cli) {
  $candidates = @(
    "$env:ProgramFiles\Arduino CLI\arduino-cli.exe",
    "$env:LOCALAPPDATA\Programs\arduino-ide\resources\app\lib\backend\resources\arduino-cli.exe"
  )
  $cli = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $cli -or -not (Test-Path $cli)) {
  Write-Error "Khong tim thay arduino-cli. Dat bien moi truong ARDUINO_CLI (duong dan den arduino-cli.exe) hoac cai Arduino CLI/IDE roi chay lai."
}

$cfg    = Join-Path $PSScriptRoot "..\arduino-cli.yaml"
$sketch = Join-Path $PSScriptRoot "..\Calib17"
$fqbn   = "esp32:esp32:esp32s3"

# =====================================================================
# Tam thoi dung tren O D: neu co (project nay dat Arduinno data o D:).
# Neu khong co O D thi de nguyen temp he thong.
# =====================================================================
if (Test-Path "D:\Arduino15") {
  $tmp = Join-Path "D:\Arduino15" "tmp"
  if (-not (Test-Path $tmp)) { New-Item -ItemType Directory -Path $tmp -Force | Out-Null }
  $env:TEMP = $tmp
  $env:TMP  = $tmp
}

# =====================================================================
# Tu dong tim COM port cua ESP32-S3 (neu khong truyen -Port)
# =====================================================================
if (-not $Port) {
  foreach ($ln in (& $cli --config-file $cfg board list 2>$null)) {
    if ($ln -match "^COM\d+\s+serial" -and $ln -match "esp32|ESP32") {
      $Port = ($ln -split "\s+")[0]
      break
    }
  }
  if (-not $Port) {
    Write-Error "Khong tim thay ESP32-S3 dang cai tren COM nao. Cai day vao hoac truyen -Port COMx."
  }
}

# =====================================================================
# Compile + upload
# =====================================================================
if (-not $NoBuild) {
  & $cli --config-file $cfg compile --fqbn $fqbn $sketch
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $cli --config-file $cfg upload -p $Port --fqbn $fqbn $sketch
exit $LASTEXITCODE