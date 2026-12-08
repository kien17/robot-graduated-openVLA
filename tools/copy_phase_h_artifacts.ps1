$ErrorActionPreference = 'Stop'
$key = "$HOME/.ssh/worldnav_colab_ed25519"
$port = 14469
$remoteHost = 'root@bore.pub'
$base = '/content/drive/MyDrive/RoboWorld'
$dest = Join-Path (Get-Location) 'artifacts/phase_h'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $dest 'zips') | Out-Null

$files = @(
    "$base/submissions/test_phase_h_cross_scale_fixed.zip",
    "$base/submissions/test_phase_h_7b_tta_support_fixed.zip",
    "$base/artifacts/phase_h/phase_h_metrics_table.tsv",
    "$base/artifacts/phase_h/phase_h_metrics_cross_scale.json",
    "$base/artifacts/phase_h/phase_h_metrics_tta_support.json",
    "$base/artifacts/phase_h/phase_h_tune_report.json",
    "$base/artifacts/phase_h/phase_h_metrics.json",
    "$base/artifacts/phase_h/postprocess_phase_h.json",
    "$base/artifacts/phase_h/phase_h_zip_check.json",
    "/content/worldnav/logs/phase_h_train.log",
    "/content/worldnav/logs/phase_h_full.log"
)

foreach ($remote in $files) {
    $name = Split-Path $remote -Leaf
    if ($name -like '*.zip') {
        $target = Join-Path $dest (Join-Path 'zips' $name)
    } else {
        $target = Join-Path $dest $name
    }
    Write-Host "COPY $remote -> $target"
    scp -4 -i $key -P $port -o BatchMode=yes -o StrictHostKeyChecking=no "${remoteHost}:${remote}" $target
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $remote" }
}
Get-ChildItem -Recurse $dest | Select-Object FullName, Length
