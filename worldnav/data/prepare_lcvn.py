"""Stream-extract LCVN tar episodes and build normalized JSONL manifests."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import (
    DEFAULT_SOURCE_STEP_SCALE,
    detect_source_from_id,
    global_to_local_poses,
    local_poses_to_actions,
    parse_position_yaw,
    scale_normalized_poses,
)


def _safe_relative_dir(name: str) -> Path:
    parts = [
        part
        for part in PurePosixPath(name).parent.parts
        if part not in ("", ".", "..")
    ]
    return Path(*parts) if parts else Path(".")


_STYLE_BY_SUFFIX: dict[str, str] = {
    "0": "concise",
    "1": "intricate",
    "2": "landmark_grounded",
}


def _extract_instructions(
    data: dict, episode_id: str = ""
) -> list[tuple[str, str]]:
    inferred_style = "default"
    if "_" in episode_id:
        suffix = episode_id.rsplit("_", 1)[-1]
        inferred_style = _STYLE_BY_SUFFIX.get(suffix, "default")

    raw = data.get("instruction")
    if raw is None:
        raw = data.get("instruction_str")
    if raw is None:
        raw = data.get("instructions")
    if raw is None:
        return [(inferred_style, "")]

    if isinstance(raw, str):
        return [(inferred_style, raw)]
    if isinstance(raw, dict):
        if "text" in raw:
            return [(str(raw.get("style", inferred_style)), str(raw["text"]))]
        return [(str(style), str(text)) for style, text in raw.items()]
    if isinstance(raw, (list, tuple)):
        output: list[tuple[str, str]] = []
        for index, item in enumerate(raw):
            if isinstance(item, dict):
                text = item.get("text", item.get("instruction", ""))
                style = item.get("style", f"style_{index}")
                output.append((str(style), str(text)))
            else:
                output.append((f"style_{index}", str(item)))
        return output or [(inferred_style, "")]
    return [(inferred_style, str(raw))]


def _load_source_stats(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("sources", payload)


def _step_scale_for(source: str, source_stats: dict) -> float:
    entry = source_stats.get(source, {})
    value = entry.get("median_step_length") if isinstance(entry, dict) else None
    if value is None or value <= 0:
        return DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
    return float(value)


def _build_rows(
    data: dict,
    relative_dir: Path,
    split: str,
    source_stats: dict,
    image_path: Path | None,
    traj_path: Path | None,
) -> list[dict]:
    positions, yaws = parse_position_yaw(data)
    if positions is None or yaws is None or len(positions) < 2:
        raise ValueError("invalid position/yaw")

    source = detect_source_from_id(relative_dir.as_posix())
    step_scale = _step_scale_for(source, source_stats)
    poses_norm = global_to_local_poses(positions, yaws, step_scale)
    poses_metres = scale_normalized_poses(poses_norm, step_scale)
    actions = local_poses_to_actions(poses_metres)
    step_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    route_length = float(step_lengths.sum())
    episode_id = relative_dir.name or relative_dir.as_posix().replace("/", "_")
    base = {
        "split": split,
        "episode_id": episode_id,
        "relative_dir": relative_dir.as_posix(),
        "source": source,
        "step_scale": step_scale,
        "image_path": str(image_path) if image_path is not None else None,
        "traj_path": str(traj_path) if traj_path is not None else None,
        "T": int(poses_norm.shape[0]),
        "route_length": route_length,
        "start_pose": [
            float(positions[0, 0]),
            float(positions[0, 1]),
            float(yaws[0]),
        ],
        "poses_norm": poses_norm.tolist(),
        "actions": actions,
    }
    rows = []
    for style, instruction in _extract_instructions(data, episode_id):
        row = dict(base)
        row["style"] = style
        row["instruction"] = instruction
        rows.append(row)
    return rows


def prepare_tar(
    tar_path: Path,
    split: str,
    output_root: Path,
    manifest_path: Path,
    source_stats: dict,
    limit: int = 0,
    extract_images: bool = True,
) -> dict:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    pending: dict[str, dict] = {}
    counts = defaultdict(int)
    written = 0
    episodes = 0
    seen_sources = defaultdict(int)

    def process(relative_dir: Path) -> None:
        nonlocal written, episodes
        key = relative_dir.as_posix()
        record = pending.get(key)
        if record is None or record.get("traj_path") is None:
            return
        data = record.get("data")
        if data is None:
            return
        try:
            rows = _build_rows(
                data,
                relative_dir,
                split,
                source_stats,
                record.get("image_path"),
                record.get("traj_path"),
            )
        except Exception as exc:
            counts[f"skipped:{type(exc).__name__}"] += 1
            pending.pop(key, None)
            return
        for row in rows:
            manifest_handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )
            written += 1
            seen_sources[row["source"]] += 1
        episodes += 1
        pending.pop(key, None)

    with tarfile.open(tar_path, mode="r|*") as archive, manifest_path.open(
        "w", encoding="utf-8"
    ) as manifest_handle:
        for member in archive:
            if not member.isfile():
                continue
            basename = PurePosixPath(member.name).name
            if basename not in ("0.jpg", "0000.jpg", "traj_data.pkl"):
                continue
            relative_dir = _safe_relative_dir(member.name)
            key = relative_dir.as_posix()
            record = pending.setdefault(key, {})
            handle = archive.extractfile(member)
            if handle is None:
                continue
            payload = handle.read()
            if basename in ("0.jpg", "0000.jpg"):
                if extract_images:
                    image_path = output_root / relative_dir / "0.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image_path.write_bytes(payload)
                    record["image_path"] = image_path
                else:
                    record["image_path"] = None
                if "traj_path" in record:
                    process(relative_dir)
            else:
                traj_path = output_root / relative_dir / "traj_data.pkl"
                traj_path.parent.mkdir(parents=True, exist_ok=True)
                traj_path.write_bytes(payload)
                record["traj_path"] = traj_path
                record["data"] = pickle.loads(payload)
                if "image_path" in record:
                    process(relative_dir)
            if limit and episodes >= limit:
                break

        if not (limit and episodes >= limit):
            for relative_dir in list(pending):
                process(Path(relative_dir))

    return {
        "split": split,
        "tar": str(tar_path),
        "manifest": str(manifest_path),
        "output_root": str(output_root),
        "episodes": episodes,
        "rows": written,
        "sources": dict(seen_sources),
        "counts": dict(counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", required=True, type=Path)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("worldnav/data/extracted"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--source-stats",
        type=Path,
        default=Path("worldnav/configs/source_stats.json"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest or (
        Path("worldnav/data/manifests") / f"{args.split}.jsonl"
    )
    source_stats = _load_source_stats(args.source_stats)
    summary = prepare_tar(
        args.tar,
        args.split,
        args.output_root,
        manifest_path,
        source_stats,
        limit=args.limit,
        extract_images=not args.no_images,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
