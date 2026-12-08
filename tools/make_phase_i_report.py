"""Build the Phase H vs Phase I per-source comparison table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_TABLE = ROOT / "artifacts" / "phase_h" / "phase_h_metrics_table.tsv"
NEW_METRICS = ROOT / "artifacts" / "phase_h" / "phase_i_metrics_eval.json"
OUTPUT = ROOT / "artifacts" / "phase_h" / "phase_i_metrics_table.tsv"
KEYS = ("sr", "ate", "rpe", "frf", "htf", "score")


def parse_old() -> dict[str, dict]:
    with OLD_TABLE.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    result: dict[str, dict] = {}
    for row in rows:
        raw_source = row.get("source", "")
        if ":" in raw_source:
            mode, src = raw_source.split(":", 1)
            if mode == "cross_scale":
                result[src] = row
        elif row.get("mode") == "cross_scale":
            result[row.get("source")] = row
    return result


def main() -> None:
    old = parse_old()
    new = json.loads(NEW_METRICS.read_text(encoding="utf-8"))
    header = (
        ["source", "split"]
        + [f"phase_h_{key}" for key in KEYS]
        + [f"phase_i_{key}" for key in KEYS]
        + ["delta_score"]
    )
    lines = ["\t".join(header)]
    print("\t".join(header))
    for source in ("recon", "sacson", "scand", "stanford", "tartan_drive"):
        if source not in old or source not in new:
            raise KeyError(f"missing metrics for {source}")
        current = new[source]
        values = [source, current["split"]]
        values.extend(f"{float(old[source][key]):.4f}" for key in KEYS)
        values.extend(f"{float(current[key]):.4f}" for key in KEYS)
        values.append(f"{float(current['score']) - float(old[source]['score']):+.4f}")
        line = "\t".join(values)
        lines.append(line)
        print(line)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {OUTPUT}")


if __name__ == "__main__":
    main()
