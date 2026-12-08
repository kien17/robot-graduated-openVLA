"""Generate and validate the Phase J 8-model Cross-Modal & Cross-Scale submission."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.eval.generate_submission import build_submission, write_submission
from worldnav.infer.prediction_cache import load_cache_for_rows
from worldnav.scripts.phase_h_core import (
    SourceConfig,
    _actions_from_pooled,
    _candidate_variants,
    _pool_triplet,
    _utility,
    blend_raw,
    cap_actions_strict,
    load_or_build_triplets,
)

MODEL_NAMES_8 = (
    "merged24k",
    "e2e",
    "v2_392",
    "v2_392_mirror",
    "qwen7b",
    "qwen7b_mirror",
    "qwen3b_rgbd",
    "qwen3b_rgbd_mirror",
)

# Exact-Frechet verified winning 8-model weights & modes per source
PHASE_J_SPECS = {
    "tartan_drive": {
        "weights": [0.30, 0.0, 0.025, 0.025, 0.30, 0.30, 0.025, 0.025],
        "mode": "pool",
    },
    "recon": {
        "weights": [0.0, 0.0, 0.0, 0.0, 0.40, 0.40, 0.10, 0.10],
        "mode": "pool",
    },
    "scand": {
        "weights": [0.0, 0.0, 0.0, 0.0, 0.45, 0.45, 0.05, 0.05],
        "mode": "pooled_mbr",
    },
    "sacson": {
        "weights": [0.0, 0.0, 0.20, 0.20, 0.30, 0.30, 0.0, 0.0],
        "mode": "pool",
    },
    "stanford": {
        "weights": [0.0, 0.0, 0.20, 0.20, 0.30, 0.30, 0.0, 0.0],
        "mode": "pool",
    },
}


def cache_paths_8(cache_dir: Path, split: str = "test") -> list[Path]:
    source_name = "test_with_source" if split == "test" else split
    return [
        cache_dir / f"head_b_merged24k_{source_name}_256.npz",
        cache_dir / f"head_b_e2e_{source_name}_256.npz",
        cache_dir / f"head_b_e2e_v2_392_{split}_392.npz",
        cache_dir / f"head_b_e2e_v2_392_mirror_{source_name}_392.npz",
        cache_dir / f"head_b_qwen7b_{source_name}_392.npz",
        cache_dir / f"head_b_qwen7b_mirror_{source_name}_392.npz",
        cache_dir / f"head_b_qwen3b_rgbd_{source_name}_392.npz",
        cache_dir / f"head_b_qwen3b_rgbd_mirror_{source_name}_392.npz",
    ]


def restore_legacy_mirror_step1(raws: list[list[dict]]) -> None:
    for orig_idx, mir_idx in ((2, 3), (4, 5)):
        for orig_item, mir_item in zip(raws[orig_idx], raws[mir_idx]):
            mp = np.asarray(mir_item["poses"], dtype=float)
            op = np.asarray(orig_item["poses"], dtype=float)
            if (
                mp.shape[0] > 0
                and op.shape[0] > 0
                and np.allclose(mp[0], 0.0)
                and not np.allclose(op[0], 0.0)
            ):
                fixed = mp.copy()
                fixed[0] = op[0]
                mir_item["poses"] = fixed


def _mbr_worker(args):
    rows_sub, model_sets_sub, indices_local, cfg_dict = args
    cfg = SourceConfig.from_dict(cfg_dict)
    cands = _candidate_variants(rows_sub, model_sets_sub, indices_local, cfg)
    utils = [_utility(c, cands, [], 0.0) for c in cands]
    return cap_actions_strict(cands[int(np.argmax(utils))])


def main() -> None:
    t0 = time.time()
    cache_dir = ROOT / "data" / "cache_preds"
    manifest = ROOT / "data" / "manifests" / "test_with_source.jsonl"
    triplet_cache = ROOT / "data" / "triplets" / "phase_g_test_triplets.json"
    phase_i_cfg = json.loads(
        (ROOT / "worldnav" / "configs" / "postprocess_phase_i.json").read_text(
            encoding="utf-8"
        )
    )["sources"]

    paths = cache_paths_8(cache_dir, "test")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)

    rows = load_manifest_rows(
        manifest, limit=0, require_actions=False, require_image=False
    )
    raws = [load_cache_for_rows(p, rows) for p in paths]
    restore_legacy_mirror_step1(raws)
    triplets = load_or_build_triplets(rows, triplet_cache, split="test")

    predictions: list[dict | None] = [None] * len(rows)

    for source, spec in PHASE_J_SPECS.items():
        base_cfg = SourceConfig.from_dict(phase_i_cfg[source])
        w8 = spec["weights"]
        mode = spec["mode"]
        blended = blend_raw(raws, w8)

        source_triplets = [
            indices
            for indices in triplets
            if any(str(rows[i].get("source")) == source for i in indices)
        ]

        if mode == "pooled_mbr":
            model_sets = [
                blended,
                blend_raw(raws, [0, 0, 0, 0, 0.5, 0.5, 0, 0]),
                blend_raw(raws, [0, 0, 0, 0, 0.4, 0.4, 0.1, 0.1]),
                blend_raw(raws, [0, 0, 0.1, 0.1, 0.35, 0.35, 0.05, 0.05]),
            ]
            cfg_dict = base_cfg.to_dict()
            tasks = []
            for indices in source_triplets:
                rows_sub = [rows[i] for i in indices]
                ms_sub = [[ms[i] for i in indices] for ms in model_sets]
                tasks.append((rows_sub, ms_sub, list(range(len(indices))), cfg_dict))

            with ProcessPoolExecutor(max_workers=16) as pool:
                selected_list = list(pool.map(_mbr_worker, tasks))

            for indices, sel in zip(source_triplets, selected_list):
                for i in indices:
                    predictions[i] = {
                        "episode_id": rows[i]["episode_id"],
                        "actions": sel,
                        "source": source,
                    }
        else:
            for indices in source_triplets:
                pp, ps = _pool_triplet(rows, blended, indices, base_cfg)
                for i, p, s in zip(indices, pp, ps):
                    predictions[i] = {
                        "episode_id": rows[i]["episode_id"],
                        "actions": _actions_from_pooled(p, s, source, base_cfg),
                        "source": source,
                    }
        print(
            json.dumps(
                {
                    "source": source,
                    "mode": mode,
                    "triplets": len(source_triplets),
                    "elapsed_s": round(time.time() - t0, 2),
                }
            ),
            flush=True,
        )

    missing = [i for i, p in enumerate(predictions) if p is None]
    if missing:
        raise ValueError(f"{len(missing)} missing predictions")

    out_dir = ROOT / "artifacts" / "phase_h" / "zips"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_json = out_dir / "test_phase_j_8model_raw.json"
    raw_zip = out_dir / "test_phase_j_8model_raw.zip"
    summary = write_submission(
        build_submission(predictions, "test"),
        raw_json,
        raw_zip,
        zip_member="test.json",
    )
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "models": list(MODEL_NAMES_8),
                "summary": summary,
                "elapsed_s": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
