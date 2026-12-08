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
    & $py worldnav\scripts\tune_phase_h_per_source.py `
        --val-seen data\manifests\val_seen_groups100.jsonl `
        --val-unseen data\manifests\val_unseen_groups100.jsonl `
        --val-seen-triplets data\triplets\val_seen_triplets.json `
        --val-unseen-triplets data\triplets\val_unseen_triplets.json `
        --cache-dir data\cache_preds `
        --train-manifest data\manifests\train.jsonl `
        --source-stats worldnav\configs\source_stats_train.json `
        --output-config worldnav\configs\postprocess_phase_i.json `
        --output-report artifacts\phase_h\phase_i_tune_report.json `
        --output-metrics artifacts\phase_h\phase_i_tune_metrics.json `
        --workers 16 `
        --fast-top-k 5 `
        --rounds 2
    if ($LASTEXITCODE -ne 0) { throw "Phase I tuning failed" }

    & $py worldnav\scripts\evaluate_phase_h.py `
        --val-seen data\manifests\val_seen_groups100.jsonl `
        --val-unseen data\manifests\val_unseen_groups100.jsonl `
        --val-seen-triplets data\triplets\val_seen_triplets.json `
        --val-unseen-triplets data\triplets\val_unseen_triplets.json `
        --cache-dir data\cache_preds `
        --train-manifest data\manifests\train.jsonl `
        --source-stats worldnav\configs\source_stats_train.json `
        --config worldnav\configs\postprocess_phase_i.json `
        --output artifacts\phase_h\phase_i_metrics_eval.json
    if ($LASTEXITCODE -ne 0) { throw "Phase I evaluation failed" }

    & $py tools\make_phase_i_report.py
    if ($LASTEXITCODE -ne 0) { throw "Phase I report failed" }

    & $py worldnav\scripts\generate_phase_h_submission.py `
        --manifest data\manifests\test_with_source.jsonl `
        --cache-dir data\cache_preds `
        --train-manifest data\manifests\train.jsonl `
        --source-stats worldnav\configs\source_stats_train.json `
        --config worldnav\configs\postprocess_phase_i.json `
        --output-dir artifacts\phase_h\zips `
        --prefix test_phase_i_frf_htf_raw `
        --test-triplets data\triplets\phase_g_test_triplets.json
    if ($LASTEXITCODE -ne 0) { throw "Phase I submission generation failed" }

    & $py worldnav\scripts\repair_submission.py `
        --input-json artifacts\phase_h\zips\test_phase_i_frf_htf_raw.json `
        --output-json artifacts\phase_h\zips\test_phase_i_frf_htf_fixed.json `
        --output-zip artifacts\phase_h\zips\test_phase_i_frf_htf_fixed.zip `
        --split test
    if ($LASTEXITCODE -ne 0) { throw "Phase I submission repair failed" }

    & $py worldnav\scripts\validate_phase_h_zips.py `
        --zip artifacts\phase_h\zips\test_phase_i_frf_htf_fixed.zip `
        --output artifacts\phase_h\phase_i_zip_check.json
    if ($LASTEXITCODE -ne 0) { throw "Phase I ZIP validation failed" }

    Write-Host "PHASE_I_LOCAL_DONE"
}
finally {
    Pop-Location
}
