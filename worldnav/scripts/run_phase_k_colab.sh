#!/usr/bin/env bash
set -euo pipefail

ROOT="${WORLDNAV_ROOT:-/content/worldnav}"
DRIVE=/content/drive/MyDrive/RoboWorld
PHASE_K_MODE="${PHASE_K_MODE:-full}"
PHASE_K_EPOCHS="${PHASE_K_EPOCHS:-1.0}"

case "$PHASE_K_MODE" in
    full)
        CHECKPOINT_NAME="head_b_qwen3b_phase_k_full"
        CACHE_PREFIX="head_b_phase_k_full"
        ;;
    ablation_vlora)
        CHECKPOINT_NAME="head_b_qwen3b_phase_k_vlora"
        CACHE_PREFIX="head_b_phase_k_vlora"
        ;;
    ablation_world)
        CHECKPOINT_NAME="head_b_qwen3b_phase_k_world"
        CACHE_PREFIX="head_b_phase_k_world"
        ;;
    *)
        printf 'error: invalid PHASE_K_MODE=%s (expected full, ablation_vlora, ablation_world)\n' "$PHASE_K_MODE" >&2
        exit 2
        ;;
esac

CHECKPOINT="$DRIVE/checkpoints/$CHECKPOINT_NAME"
WARM_START="$DRIVE/checkpoints/head_b_e2e_v2_392/head_b.pt"
CACHE="$DRIVE/cache_preds"
STATS="$ROOT/worldnav/configs/source_stats_train.json"
LOG="$ROOT/logs/phase_k.log"
STATUS="$ROOT/logs/phase_k.status"
DONE_DIR="$DRIVE/phase_k_done/$PHASE_K_MODE"
TRAIN_TAR="${LCVN_TRAIN_TAR:-/content/train.tar}"
SMOKE_DIR=/tmp/smoke_phase_k
NUM_FUTURE_FRAMES=4
FUTURE_IMAGE_SIZE=168

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs data data/manifests data/extracted "$CHECKPOINT" "$CACHE" "$DONE_DIR"
exec >>"$LOG" 2>&1

on_error() {
    printf 'error: %s\n' "$BASH_COMMAND" >"$STATUS"
}
trap on_error ERR

step() {
    printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
    printf '%s\n' "$*" >"$STATUS"
}

run_step() {
    local name="$1"
    shift
    if [[ -f "$DONE_DIR/$name.done" ]]; then
        printf 'SKIP_DONE %s\n' "$name"
        return
    fi
    step "running:$name"
    "$@"
    touch "$DONE_DIR/$name.done"
    step "done:$name"
}

uses_future_frames() {
    [[ "$PHASE_K_MODE" == "full" || "$PHASE_K_MODE" == "ablation_world" ]]
}

patch_peft() {
    python3 -u worldnav/scripts/patch_peft_torchao.py
}

manifest_has_future_frames() {
    python3 - <<'PY'
import json
from pathlib import Path

path = Path("data/manifests/train.jsonl")
if not path.exists():
    raise SystemExit(1)
with path.open(encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        paths = row.get("future_image_paths") or []
        if paths and Path(paths[0]).is_file():
            raise SystemExit(0)
        break
raise SystemExit(1)
PY
}

extract_future_frames() {
    test -s "$TRAIN_TAR"
    python3 -u worldnav/data/prepare_lcvn.py \
        --tar "$TRAIN_TAR" \
        --split train \
        --output-root data/extracted \
        --manifest data/manifests/train.jsonl \
        --source-stats "$STATS" \
        --extract-future-frames \
        --num-future-frames "$NUM_FUTURE_FRAMES" \
        --future-image-size "$FUTURE_IMAGE_SIZE"
}

ensure_future_frames() {
    if manifest_has_future_frames; then
        printf 'FUTURE_FRAMES_PRESENT\n'
        return
    fi
    step "extract_future_frames"
    extract_future_frames
    manifest_has_future_frames
}

mode_train_args() {
    case "$PHASE_K_MODE" in
        full)
            cat <<EOF
--use-future-frames
--num-future-frames $NUM_FUTURE_FRAMES
--future-image-size $FUTURE_IMAGE_SIZE
--world-loss-weight 0.25
--use-flow-refiner
--flow-loss-weight 0.5
EOF
            ;;
        ablation_vlora)
            cat <<EOF
--world-loss-weight 0.0
--flow-loss-weight 0.0
EOF
            ;;
        ablation_world)
            cat <<EOF
--use-future-frames
--num-future-frames $NUM_FUTURE_FRAMES
--future-image-size $FUTURE_IMAGE_SIZE
--world-loss-weight 0.25
--flow-loss-weight 0.0
EOF
            ;;
    esac
}

train_args() {
    cat <<EOF
--train-manifest data/manifests/train.jsonl
--val-manifest data/manifests/val_seen_groups100.jsonl
--val-unseen-manifest data/manifests/val_unseen_groups100.jsonl
--source-stats $STATS
--model-name Qwen/Qwen2.5-VL-3B-Instruct
--image-size 392
--temporal-layers 2
--temporal-heads 8
--train-lora
--lora-r 16
--lora-alpha 32
--vision-lora
--vision-lora-blocks 4
--world-dim 0
--flow-hidden-dim 256
--flow-steps 8
--metric-loss
--length-weight 1.0
--action-loss
--frf-loss
--frf-weight 1.0
--mirror-prob 0.5
--grad-checkpoint
--eval-every-steps 2700
--early-stop-patience 2
--save-steps 500
EOF
    mode_train_args
}

smoke_test() {
    local extra=(--limit 32 --val-limit 8 --epochs 1.0 --batch-size 2 --grad-accum 8)
    local warm=()
    if [[ -s "$WARM_START" ]]; then
        warm=(--init-checkpoint "$WARM_START")
    fi
    rm -rf "$SMOKE_DIR"
    # shellcheck disable=SC2046
    python3 -u worldnav/train/train_head_b.py \
        $(train_args) \
        "${extra[@]}" \
        ${warm[@]+"${warm[@]}"} \
        --output-dir "$SMOKE_DIR"
    test -s "$SMOKE_DIR/head_b.pt"
    rm -rf "$SMOKE_DIR"
    step "smoke_done"
}

train_phase_k() {
    local resume_args=()
    local latest
    latest="$(python3 -c 'from transformers.trainer_utils import get_last_checkpoint; import sys; print(get_last_checkpoint(sys.argv[1]) or "")' "$CHECKPOINT")"
    if [[ -n "$latest" ]]; then
        resume_args=(--resume "$latest")
        printf 'RESUMING_FROM %s\n' "$latest"
    elif [[ -s "$CHECKPOINT/head_b.pt" ]]; then
        resume_args=(--init-checkpoint "$CHECKPOINT/head_b.pt")
        printf 'INITIALIZING_FROM %s/head_b.pt\n' "$CHECKPOINT"
    elif [[ -s "$WARM_START" ]]; then
        resume_args=(--init-checkpoint "$WARM_START")
        printf 'WARM_START_FROM %s\n' "$WARM_START"
    fi
    # shellcheck disable=SC2046
    python3 -u worldnav/train/train_head_b.py \
        $(train_args) \
        --epochs "$PHASE_K_EPOCHS" \
        --batch-size 2 \
        --grad-accum 8 \
        --lr 5e-5 \
        ${resume_args[@]+"${resume_args[@]}"} \
        --output-dir "$CHECKPOINT"
    test -s "$CHECKPOINT/head_b.pt"
}

cache_one() {
    local checkpoint_file="$1"
    local manifest="$2"
    local output="$3"
    local mirror="$4"
    local extra=()
    if [[ "$mirror" -eq 1 ]]; then
        extra+=(--mirror-tta)
    fi
    if [[ -s "$output" ]]; then
        printf 'CACHE_EXISTS %s\n' "$output"
        return
    fi
    python3 -u worldnav/infer/cache_predictions.py \
        --manifest "$manifest" \
        --checkpoint-dir "$CHECKPOINT" \
        --checkpoint-file "$checkpoint_file" \
        --model-name Qwen/Qwen2.5-VL-3B-Instruct \
        --source-stats "$STATS" \
        --output-npz "$output" \
        --image-size 392 \
        --batch-size 16 \
        --chunk-size 500 \
        --flow-samples 8 \
        ${extra[@]+"${extra[@]}"}
}

cache_predictions() {
    test -s "$CHECKPOINT/head_b.pt"
    # Q1 model-selection hygiene: only best_seen.pt is ever cached. best_unseen.pt
    # is intentionally NOT cached (it leaks unseen-model selection and doubles
    # CU/Drive usage). Fall back to the final head_b.pt when no best_seen exists.
    local checkpoint_file="$CHECKPOINT/best_seen.pt"
    if [[ ! -s "$checkpoint_file" ]]; then
        checkpoint_file="$CHECKPOINT/head_b.pt"
    fi
    cache_one "$checkpoint_file" data/manifests/val_seen_groups100.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_val_seen_392.npz" 0
    cache_one "$checkpoint_file" data/manifests/val_seen_groups100.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_mirror_val_seen_392.npz" 1
    cache_one "$checkpoint_file" data/manifests/val_unseen_groups100.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_val_unseen_392.npz" 0
    cache_one "$checkpoint_file" data/manifests/val_unseen_groups100.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_mirror_val_unseen_392.npz" 1
    cache_one "$checkpoint_file" data/manifests/test_with_source.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_test_with_source_392.npz" 0
    cache_one "$checkpoint_file" data/manifests/test_with_source.jsonl \
        "$CACHE/${CACHE_PREFIX}_best_seen_mirror_test_with_source_392.npz" 1
}

benchmark_latency() {
    mkdir -p "$DRIVE/artifacts/phase_k"
    python3 -u tools/benchmark_phase_k_latency.py \
        --drive "$DRIVE" \
        --manifest data/manifests/val_seen_groups100.jsonl \
        --source-stats "$STATS" \
        --warmup-steps 5 \
        --episodes 50 \
        --flow-samples 8 \
        --output "$DRIVE/artifacts/phase_k/latency_benchmark.json"
}

for manifest in \
    data/manifests/val_seen_groups100.jsonl \
    data/manifests/val_unseen_groups100.jsonl \
    data/manifests/test_with_source.jsonl; do
    test -s "$manifest"
done
test -d /content/drive/MyDrive

printf 'PHASE_K_MODE=%s\n' "$PHASE_K_MODE"
printf 'PHASE_K_EPOCHS=%s\n' "$PHASE_K_EPOCHS"
printf 'CHECKPOINT=%s\n' "$CHECKPOINT"

step "running:patch_peft"
patch_peft
if uses_future_frames; then
    ensure_future_frames
else
    printf 'SKIP_FUTURE_FRAMES mode=%s\n' "$PHASE_K_MODE"
fi
run_step smoke_test smoke_test
run_step train_phase_k train_phase_k
run_step prediction_caches cache_predictions
if [[ "$PHASE_K_MODE" == "full" ]]; then
    run_step latency_benchmark benchmark_latency
fi
step done
printf 'PHASE_K_DONE\n'
