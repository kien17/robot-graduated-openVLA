#!/usr/bin/env python3
"""Package Phase K source files without datasets, caches, or model artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = (ROOT / "worldnav", ROOT / "tools")
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "artifacts",
    "cache",
    "cache_preds",
    "extracted",
}
SOURCE_SUFFIXES = {
    ".json",
    ".md",
    ".py",
    ".ps1",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
REQUIRED_FILES = (
    "tools/benchmark_phase_k_latency.py",
    "tools/make_phase_k_bundle.py",
    "worldnav/scripts/run_phase_k_colab.sh",
)


def source_files() -> list[Path]:
    files = []
    for source_dir in SOURCE_DIRS:
        for path in source_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in SOURCE_SUFFIXES:
                continue
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDED_PARTS for part in relative.parts):
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def create_bundle(output: Path) -> Path:
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = source_files()
    if not files:
        raise RuntimeError("no source files found for Phase K bundle")
    relative_names = {path.relative_to(ROOT).as_posix() for path in files}
    missing = [name for name in REQUIRED_FILES if name not in relative_names]
    if missing:
        raise RuntimeError(f"Phase K bundle is missing required files: {missing}")
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "phase_k_bundle.zip",
    )
    args = parser.parse_args()
    bundle = create_bundle(args.output)
    print(f"created {bundle} ({len(source_files())} source files)")


if __name__ == "__main__":
    main()
