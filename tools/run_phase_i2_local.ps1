$ErrorActionPreference = "Stop"
$root = "D:\Research\robot-graduated-openVLA"
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    throw "missing local venv python: $py"
}

$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

Push-Location $root
try {
    & $py tools\cv_phase_i2.py `
        --init-config worldnav\configs\postprocess_phase_i.json `
        --workers 16 `
        --folds 5 `
        --seed 42
    if ($LASTEXITCODE -ne 0) { throw "Phase I.2 cross-validation failed" }

    $generateTimer = [System.Diagnostics.Stopwatch]::StartNew()
    & $py worldnav\scripts\generate_phase_h_submission.py `
        --manifest data\manifests\test_with_source.jsonl `
        --cache-dir data\cache_preds `
        --train-manifest data\manifests\train.jsonl `
        --source-stats worldnav\configs\source_stats_train.json `
        --config worldnav\configs\postprocess_phase_i2.json `
        --output-dir artifacts\phase_h\zips `
        --prefix test_phase_i2_kinematic_raw `
        --test-triplets data\triplets\phase_g_test_triplets.json `
        --workers 16
    if ($LASTEXITCODE -ne 0) { throw "Phase I.2 submission generation failed" }
    $generateTimer.Stop()
    Write-Host ("TEST_GENERATION_SECONDS=" + [math]::Round($generateTimer.Elapsed.TotalSeconds, 2))

    & $py worldnav\scripts\repair_submission.py `
        --input-json artifacts\phase_h\zips\test_phase_i2_kinematic_raw.json `
        --output-json artifacts\phase_h\zips\test_phase_i2_kinematic_fixed.json `
        --output-zip artifacts\phase_h\zips\test_phase_i2_kinematic_fixed.zip `
        --split test
    if ($LASTEXITCODE -ne 0) { throw "Phase I.2 submission repair failed" }

    & $py worldnav\scripts\validate_phase_h_zips.py `
        --zip artifacts\phase_h\zips\test_phase_i2_kinematic_fixed.zip `
        --output artifacts\phase_h\phase_i2_zip_check.json
    if ($LASTEXITCODE -ne 0) { throw "Phase I.2 ZIP validation failed" }

    Write-Host "PHASE_I2_LOCAL_DONE"
}
finally {
    Pop-Location
}
