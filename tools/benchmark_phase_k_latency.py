#!/usr/bin/env python3
"""Benchmark real-time Head B inference latency for the Phase K Q1 table.

The benchmark runs one episode at a time (``batch_size=1``), performs a small
number of warmup steps, then times each remaining episode after an explicit
``torch.cuda.synchronize()`` so the reported milliseconds reflect wall-clock
inference rather than asynchronous kernel launches.

Results for every checkpoint that exists on Drive are merged into a single
JSON file (``--output``), which is what the Phase K paper table consumes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL_SPECS = (
    {
        "name": "3b_v2_392",
        "checkpoint": "head_b_e2e_v2_392/head_b.pt",
        "model_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "image_size": 392,
        "flow_steps": None,
    },
    {
        "name": "7b_frf",
        "checkpoint": "head_b_qwen7b_frf/head_b.pt",
        "model_name": "Qwen/Qwen2.5-VL-7B-Instruct",
        "image_size": 392,
        "flow_steps": None,
    },
    {
        "name": "3b_phase_k_full_ode4",
        "checkpoint": "head_b_qwen3b_phase_k_full/best_seen.pt",
        "fallback_checkpoint": "head_b_qwen3b_phase_k_full/head_b.pt",
        "model_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "image_size": 392,
        "flow_steps": 4,
    },
    {
        "name": "3b_phase_k_full_ode8",
        "checkpoint": "head_b_qwen3b_phase_k_full/best_seen.pt",
        "fallback_checkpoint": "head_b_qwen3b_phase_k_full/head_b.pt",
        "model_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "image_size": 392,
        "flow_steps": 8,
    },
    {
        "name": "3b_phase_k_full_ode10",
        "checkpoint": "head_b_qwen3b_phase_k_full/best_seen.pt",
        "fallback_checkpoint": "head_b_qwen3b_phase_k_full/head_b.pt",
        "model_name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "image_size": 392,
        "flow_steps": 10,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drive",
        type=Path,
        default=Path("/content/drive/MyDrive/RoboWorld"),
        help="RoboWorld Drive root that contains checkpoints/.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/val_seen_groups100.jsonl"),
        help="Manifest used for the 5 warmup + 50 timed episodes.",
    )
    parser.add_argument(
        "--source-stats",
        type=Path,
        default=ROOT / "worldnav" / "configs" / "source_stats_train.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "phase_k" / "latency_benchmark.json",
    )
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--flow-samples", type=int, default=8)
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model names to benchmark.",
    )
    return parser.parse_args()


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_vram() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024.0**2), 1)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[rank]


def _resolve_checkpoint(drive: Path, spec: dict) -> Path | None:
    primary = Path(spec["checkpoint"])
    if not primary.is_absolute():
        primary = drive / "checkpoints" / primary
    if primary.is_file():
        return primary
    fallback = spec.get("fallback_checkpoint")
    if fallback:
        fallback_path = Path(fallback)
        if not fallback_path.is_absolute():
            fallback_path = drive / "checkpoints" / fallback_path
        if fallback_path.is_file():
            return fallback_path
    return None


def _inference_args(args: argparse.Namespace, spec: dict, checkpoint: Path):
    image_size = int(spec.get("image_size", 392))
    return argparse.Namespace(
        manifest=args.manifest,
        output=ROOT / "artifacts" / "phase_k" / "latency_episodes.jsonl",
        checkpoint_dir=checkpoint.parent,
        checkpoint_file=checkpoint,
        model_name=str(spec["model_name"]),
        source_stats=args.source_stats,
        image_size=image_size,
        depth_root=args.depth_root,
        depth_image_size=int(args.depth_image_size),
        batch_size=1,
        stop_threshold=0.5,
        deadband_deg=2.0,
        shrink_factor=0.95,
        clamp_margin=1.15,
        limit=0,
        start=0,
        flow_samples=int(args.flow_samples),
        lora_adapter=None,
        mirror_tta=False,
        no_bf16=bool(args.no_bf16),
    )


def _load_rows(manifest: Path, required: int) -> list[dict]:
    from worldnav.data.lcvn_dataset import load_manifest_rows

    rows = load_manifest_rows(
        manifest, limit=0, require_actions=False, require_image=True
    )
    if not rows:
        raise ValueError(f"manifest has no usable rows: {manifest}")
    if len(rows) < required:
        repeats = math.ceil(required / len(rows))
        rows = (rows * repeats)[:required]
    return rows


def benchmark_model(
    args: argparse.Namespace,
    spec: dict,
    checkpoint: Path,
    rows: list[dict],
    source_stats: dict,
) -> dict:
    import torch

    from worldnav.infer.head_b_infer import generate_batch, load_model

    result: dict = {
        "name": str(spec["name"]),
        "checkpoint": str(checkpoint),
        "model_name": str(spec["model_name"]),
        "image_size": int(spec.get("image_size", 392)),
        "flow_steps": spec.get("flow_steps"),
        "flow_samples": int(args.flow_samples),
        "status": "ok",
    }

    _reset_peak_vram()
    model_args = _inference_args(args, spec, checkpoint)
    model = processor = None
    try:
        model, processor = load_model(model_args)
        if spec.get("flow_steps") is not None:
            model.head.flow_steps = int(spec["flow_steps"])
        device = next(model.parameters()).device
        result["device"] = str(device)

        warmup = rows[: int(args.warmup_steps)]
        timed = rows[int(args.warmup_steps) : int(args.warmup_steps) + int(args.episodes)]

        for row in warmup:
            generate_batch(model, processor, [row], source_stats, model_args)

        import time

        timings_ms: list[float] = []
        for row in timed:
            _sync()
            t0 = time.perf_counter()
            generate_batch(model, processor, [row], source_stats, model_args)
            _sync()
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        result.update(
            {
                "episodes": len(timings_ms),
                "mean_ms": round(statistics.fmean(timings_ms), 3),
                "median_ms": round(statistics.median(timings_ms), 3),
                "p95_ms": round(_percentile(timings_ms, 95.0), 3),
                "min_ms": round(min(timings_ms), 3),
                "max_ms": round(max(timings_ms), 3),
                "episodes_per_sec": round(1000.0 / statistics.fmean(timings_ms), 3),
                "peak_vram_mb": _peak_vram_mb(),
            }
        )
    except Exception as exc:  # keep the table complete even if one ckpt fails
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)
    if args.source_stats is not None and not Path(args.source_stats).is_file():
        args.source_stats = None

    from worldnav.models.prompt import load_source_stats

    source_stats = load_source_stats(args.source_stats)
    required = int(args.warmup_steps) + int(args.episodes)
    rows = _load_rows(args.manifest, required)

    selected = set(args.models) if args.models else None
    results: dict[str, dict] = {}
    for spec in DEFAULT_MODEL_SPECS:
        name = str(spec["name"])
        if selected is not None and name not in selected:
            continue
        checkpoint = _resolve_checkpoint(args.drive, spec)
        if checkpoint is None:
            results[name] = {
                "name": name,
                "status": "missing",
                "checked": str(args.drive / "checkpoints" / spec["checkpoint"]),
            }
            print(json.dumps({"model": name, "status": "missing"}), flush=True)
            continue
        print(json.dumps({"model": name, "status": "running"}), flush=True)
        results[name] = benchmark_model(
            args, spec, checkpoint, rows, source_stats
        )
        summary = dict(results[name])
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "batch_size": 1,
        "warmup_steps": int(args.warmup_steps),
        "timed_episodes": int(args.episodes),
        "flow_samples": int(args.flow_samples),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "models": list(results)}), flush=True)


if __name__ == "__main__":
    main()
