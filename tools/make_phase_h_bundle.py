"""Create a compact code bundle for syncing Phase H to Colab."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "phase_h_bundle.zip"
EXCLUDED_DIRS = {"__pycache__", "raw", "extracted", "predictions"}


def should_skip(path: Path) -> bool:
    relative = path.relative_to(ROOT).as_posix()
    if path.suffix == ".pyc":
        return True
    parts = set(relative.split("/"))
    if parts & EXCLUDED_DIRS:
        return True
    return relative.startswith("artifacts/") and not relative.endswith(
        "postprocess_phase_g.json"
    )


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted((ROOT / "worldnav").rglob("*")):
            if path.is_file() and not should_skip(path):
                archive.write(path, path.relative_to(ROOT).as_posix())
        config = ROOT / "artifacts/phase_g/postprocess_phase_g.json"
        if config.exists():
            archive.write(config, "worldnav/configs/postprocess_phase_g.json")
        metrics = ROOT / "artifacts/phase_g/phase_g_metrics.json"
        if metrics.exists():
            archive.write(metrics, "artifacts/phase_g/phase_g_metrics.json")
    print(OUT)
    print(OUT.stat().st_size)


if __name__ == "__main__":
    main()
