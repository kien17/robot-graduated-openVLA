"""Verify offline Phase H evaluation matches the committed metric table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "artifacts" / "phase_h" / "phase_h_metrics_table.tsv"
OFFLINE = ROOT / "artifacts" / "phase_h" / "phase_h_offline_recheck.json"
KEYS = ("sr", "ate", "rpe", "frf", "htf", "score")
TOL = 5e-5


def main() -> None:
    with TABLE.open("r", encoding="utf-8", newline="") as handle:
        old_rows = list(csv.DictReader(handle, delimiter="\t"))
    old = {
        row["source"]: row
        for row in old_rows
        if row["mode"] == "cross_scale"
    }
    new = json.loads(OFFLINE.read_text(encoding="utf-8"))
    assert set(old) == set(new), (sorted(old), sorted(new))
    for source in sorted(old):
        for key in KEYS:
            expected = float(old[source][key])
            actual = float(new[source][key])
            if abs(expected - actual) > TOL:
                raise AssertionError(
                    f"{source}.{key}: offline={actual}, table={expected}"
                )
        print(source, "OK", old[source]["score"], new[source]["score"])
    print("OFFLINE_MATCH_OK")


if __name__ == "__main__":
    main()
