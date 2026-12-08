$ErrorActionPreference = "Stop"
$key = "$HOME\.ssh\worldnav_colab_ed25519"
$port = 14469
$sshHost = "root@bore.pub"
$remoteRoot = "/content/drive/MyDrive/RoboWorld"
$localRoot = "D:\Research\robot-graduated-openVLA\data"

function Copy-RemoteFile([string]$remote, [string]$local) {
    $localDir = Split-Path -Parent $local
    if (-not (Test-Path -LiteralPath $localDir)) {
        New-Item -ItemType Directory -Force -Path $localDir | Out-Null
    }
    Write-Host "COPY $remote -> $local"
    & scp -4 -i $key -P $port -o BatchMode=yes -o StrictHostKeyChecking=no "${sshHost}:${remote}" $local
    if ($LASTEXITCODE -ne 0) { throw "scp failed: $remote" }
}

$cacheNames = @(
    "head_b_merged24k_val_seen_256.npz",
    "head_b_e2e_val_seen_256.npz",
    "head_b_e2e_v2_392_val_seen_392.npz",
    "head_b_e2e_v2_392_mirror_val_seen_392.npz",
    "head_b_qwen7b_val_seen_392.npz",
    "head_b_qwen7b_mirror_val_seen_392.npz",
    "head_b_merged24k_val_unseen_256.npz",
    "head_b_e2e_val_unseen_256.npz",
    "head_b_e2e_v2_392_val_unseen_392.npz",
    "head_b_e2e_v2_392_mirror_val_unseen_392.npz",
    "head_b_qwen7b_val_unseen_392.npz",
    "head_b_qwen7b_mirror_val_unseen_392.npz",
    "head_b_merged24k_test_with_source_256.npz",
    "head_b_e2e_test_with_source_256.npz",
    "head_b_e2e_v2_392_test_392.npz",
    "head_b_e2e_v2_392_mirror_test_with_source_392.npz",
    "head_b_qwen7b_test_with_source_392.npz",
    "head_b_qwen7b_mirror_test_with_source_392.npz"
)
foreach ($name in $cacheNames) {
    Copy-RemoteFile "$remoteRoot/cache_preds/$name" "$localRoot/cache_preds/$name"
}

Copy-RemoteFile "/content/worldnav/data/manifests/val_seen_groups100.jsonl" "$localRoot/manifests/val_seen_groups100.jsonl"
Copy-RemoteFile "/content/worldnav/data/manifests/val_unseen_groups100.jsonl" "$localRoot/manifests/val_unseen_groups100.jsonl"
Copy-RemoteFile "/content/worldnav/data/manifests/test_with_source.jsonl" "$localRoot/manifests/test_with_source.jsonl"
Copy-RemoteFile "/content/worldnav/data/manifests/train.jsonl" "$localRoot/manifests/train.jsonl"

Copy-RemoteFile "$remoteRoot/val_seen_triplets.json" "$localRoot/triplets/val_seen_triplets.json"
Copy-RemoteFile "$remoteRoot/val_unseen_triplets.json" "$localRoot/triplets/val_unseen_triplets.json"
Copy-RemoteFile "$remoteRoot/phase_g_test_triplets.json" "$localRoot/triplets/phase_g_test_triplets.json"

Write-Host "DONE"
