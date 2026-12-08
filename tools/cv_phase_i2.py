"""Run per-source 5-fold grouped OOF validation for Phase I.2."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.scripts.generate_phase_h_submission import SOURCES, cache_paths
from worldnav.scripts.phase_h_core import (
    MODEL_NAMES,
    SourceConfig,
    build_retrieval,
    build_retrieval_anchors,
    load_context,
    load_or_build_triplets,
    metrics_for_source,
    predict_with_config,
)
from worldnav.scripts.tune_phase_h_per_source import GRID_SEEN, GRID_TARTAN

ROOT = Path(__file__).resolve().parents[1]
PHASE_I_CONFIG = ROOT / "worldnav" / "configs" / "postprocess_phase_i.json"
_WORKER: dict = {}

TUNED_PARAMETERS = (
    "yaw_shrink",
    "smooth_xy",
    "tangent_blend",
    "shrink_factor",
    "deadband_deg",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--val-seen",
        type=Path,
        default=ROOT / "data" / "manifests" / "val_seen_groups100.jsonl",
    )
    parser.add_argument(
        "--val-unseen",
        type=Path,
        default=ROOT / "data" / "manifests" / "val_unseen_groups100.jsonl",
    )
    parser.add_argument(
        "--val-seen-triplets",
        type=Path,
        default=ROOT / "data" / "triplets" / "val_seen_triplets.json",
    )
    parser.add_argument(
        "--val-unseen-triplets",
        type=Path,
        default=ROOT / "data" / "triplets" / "val_unseen_triplets.json",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT / "data" / "cache_preds"
    )
    parser.add_argument(
        "--train-manifest", type=Path, default=ROOT / "data" / "manifests" / "train.jsonl"
    )
    parser.add_argument(
        "--source-stats",
        type=Path,
        default=ROOT / "worldnav" / "configs" / "source_stats_train.json",
    )
    parser.add_argument("--init-config", type=Path, default=PHASE_I_CONFIG)
    parser.add_argument(
        "--output-config",
        type=Path,
        default=ROOT / "worldnav" / "configs" / "postprocess_phase_i2.json",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=ROOT / "artifacts" / "phase_h" / "phase_i2_oof_report.json",
    )
    parser.add_argument(
        "--output-table",
        type=Path,
        default=ROOT / "artifacts" / "phase_h" / "phase_i2_metrics_table.tsv",
    )
    parser.add_argument(
        "--phase-h-table",
        type=Path,
        default=ROOT / "artifacts" / "phase_h" / "phase_h_metrics_table.tsv",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--fast-top-k", type=int, default=5)
    return parser.parse_args()


def _init_worker(init: dict) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _WORKER.clear()
    cache_dir = Path(init["cache_dir"])
    stats_path = Path(init["source_stats"])
    _WORKER["retrieval_anchors"] = init["retrieval_anchors"]
    contexts = {}
    for split, manifest_key, triplet_key in (
        ("val_seen", "val_seen", "val_seen_triplets"),
        ("val_unseen", "val_unseen", "val_unseen_triplets"),
    ):
        rows, raws, _ = load_context(
            Path(init[manifest_key]),
            cache_paths(cache_dir, split),
            stats_path,
            require_image=False,
        )
        triplets = load_or_build_triplets(
            rows, Path(init[triplet_key]), split=split
        )
        contexts[split] = {"rows": rows, "raws": raws, "triplets": triplets}
    _WORKER["contexts"] = contexts


def _score_task(task: tuple[str, str, list[list[int]], dict, bool]) -> dict[str, float]:
    source, split, triplets, config_data, fast_frechet = task
    context = _WORKER["contexts"][split]
    config = SourceConfig.from_dict(config_data).normalized(source)
    predictions = predict_with_config(
        context["rows"],
        context["raws"],
        triplets,
        config,
        None,
        {source},
        _WORKER["retrieval_anchors"][split],
    )
    return metrics_for_source(
        predictions, context["rows"], source, fast_frechet=fast_frechet
    )


def _evaluate(
    executor: ProcessPoolExecutor,
    source: str,
    split: str,
    triplets: list[list[int]],
    configs: list[SourceConfig],
    fast_frechet: bool,
) -> list[tuple[SourceConfig, dict[str, float]]]:
    tasks = [
        (source, split, triplets, config.to_dict(), fast_frechet)
        for config in configs
    ]
    return list(zip(configs, executor.map(_score_task, tasks)))


def _row_count(rows: list[dict], source: str, triplets: list[list[int]]) -> int:
    return sum(
        str(rows[index].get("source")) == source
        for group in triplets
        for index in group
    )


def _source_triplets(
    rows: list[dict], triplets: list[list[int]], source: str
) -> list[list[int]]:
    return [
        group
        for group in triplets
        if any(str(rows[index].get("source")) == source for index in group)
    ]


def _folds(
    triplets: list[list[int]], count: int, seed: int
) -> list[list[list[int]]]:
    shuffled = list(triplets)
    random.Random(seed).shuffle(shuffled)
    quotient, remainder = divmod(len(shuffled), count)
    output = []
    start = 0
    for index in range(count):
        size = quotient + (1 if index < remainder else 0)
        output.append(shuffled[start : start + size])
        start += size
    return output


def _weighted_metrics(
    folds: list[dict[str, float]], counts: list[int]
) -> dict[str, float]:
    total = sum(counts)
    if total == 0:
        raise ValueError("cannot aggregate empty OOF folds")
    keys = ("score", "sr", "ate", "rpe", "frf", "htf")
    return {
        key: sum(metrics[key] * count for metrics, count in zip(folds, counts))
        / total
        for key in keys
    }


def _tune(
    executor: ProcessPoolExecutor,
    source: str,
    split: str,
    triplets: list[list[int]],
    start_config: SourceConfig,
    grid: dict,
    rounds: int,
) -> tuple[SourceConfig, list[tuple[float, SourceConfig]]]:
    current = start_config.normalized(source)
    baseline = _evaluate(
        executor, source, split, triplets, [current], fast_frechet=True
    )[0][1]
    current_score = baseline["score"]
    evaluated = [(current_score, current)]
    for _ in range(rounds):
        for key in TUNED_PARAMETERS:
            candidates = [
                replace(current, **{key: value})
                for value in grid[key]
            ]
            results = _evaluate(
                executor, source, split, triplets, candidates, fast_frechet=True
            )
            evaluated.extend(
                (metrics["score"], config) for config, metrics in results
            )
            if results:
                candidate, metrics = max(
                    results, key=lambda item: item[1]["score"]
                )
                if metrics["score"] > current_score:
                    current, current_score = candidate, metrics["score"]
    return current, evaluated


def _exact_best(
    executor: ProcessPoolExecutor,
    source: str,
    split: str,
    triplets: list[list[int]],
    evaluated: list[tuple[float, SourceConfig]],
    base_config: SourceConfig,
    top_k: int,
) -> tuple[SourceConfig, dict[str, float]]:
    shortlist = [
        config
        for _, config in sorted(evaluated, key=lambda item: item[0], reverse=True)[
            :top_k
        ]
    ]
    known = {_config_key(config) for config in shortlist}
    if _config_key(base_config) not in known:
        shortlist.append(base_config)
    unique = []
    seen = set()
    for config in shortlist:
        key = _config_key(config)
        if key not in seen:
            unique.append(config)
            seen.add(key)
    results = _evaluate(
        executor, source, split, triplets, unique, fast_frechet=False
    )
    return max(results, key=lambda item: item[1]["score"])


def _config_key(config: SourceConfig) -> str:
    return json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))


def _phase_h_metrics(path: Path) -> dict[str, dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        metrics = {}
        for row in rows:
            source = row["source"].split(":", 1)[-1]
            metrics[source] = {
                key: float(row[key])
                for key in ("sr", "ate", "rpe", "frf", "htf", "score")
            }
    return metrics


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 6) for key, value in metrics.items()}


def main() -> None:
    args = parse_args()
    if args.workers <= 0 or args.folds < 2 or args.rounds <= 0 or args.fast_top_k <= 0:
        raise ValueError("workers, rounds, fast-top-k must be positive and folds >= 2")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

    initial_payload = json.loads(args.init_config.read_text(encoding="utf-8"))
    initial_sources = initial_payload.get("sources", initial_payload)
    init = {
        "cache_dir": str(args.cache_dir),
        "source_stats": str(args.source_stats),
        "train_manifest": str(args.train_manifest),
        "val_seen": str(args.val_seen),
        "val_unseen": str(args.val_unseen),
        "val_seen_triplets": str(args.val_seen_triplets),
        "val_unseen_triplets": str(args.val_unseen_triplets),
    }
    split_inputs = {
        "val_seen": (args.val_seen, args.val_seen_triplets),
        "val_unseen": (args.val_unseen, args.val_unseen_triplets),
    }
    fold_data = {}
    for split, (manifest, triplet_path) in split_inputs.items():
        rows = load_manifest_rows(
            manifest, limit=0, require_actions=False, require_image=False
        )
        all_triplets = load_or_build_triplets(
            rows, triplet_path, split=split
        )
        fold_data[split] = (rows, all_triplets)

    pooled_sources = {
        source
        for source in SOURCES
        if initial_sources[source].get("mode") == "pooled_mbr"
        and float(initial_sources[source].get("retrieval_weight", 0.0)) != 0.0
    }
    retrieval_anchors = {"val_seen": {}, "val_unseen": {}}
    if pooled_sources:
        retrieval = build_retrieval(args.train_manifest)
        for split, (rows, _) in fold_data.items():
            split_sources = {
                source
                for source in pooled_sources
                if ("val_unseen" if source == "tartan_drive" else "val_seen")
                == split
            }
            retrieval_anchors[split] = build_retrieval_anchors(
                rows, retrieval, split_sources
            )
        del retrieval
    init["retrieval_anchors"] = retrieval_anchors

    source_configs: dict[str, dict] = {}
    report: dict[str, dict] = {}
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(init,)
    ) as executor:
        for source in SOURCES:
            split = "val_unseen" if source == "tartan_drive" else "val_seen"
            rows, triplets = fold_data[split]
            groups = _source_triplets(rows, triplets, source)
            if not groups:
                raise ValueError(f"no validation triplets found for {source}")
            config = SourceConfig.from_dict(initial_sources[source]).normalized(source)
            grid = GRID_TARTAN if source == "tartan_drive" else GRID_SEEN
            grid = {key: grid[key] for key in TUNED_PARAMETERS}
            split_folds = _folds(groups, args.folds, args.seed)
            fold_counts = [_row_count(rows, source, fold) for fold in split_folds]

            baseline_fold_metrics = []
            candidate_fold_metrics = []
            fold_reports = []
            for fold_index, held_out in enumerate(split_folds):
                training = [
                    group
                    for index, fold in enumerate(split_folds)
                    if index != fold_index
                    for group in fold
                ]
                tuned, _ = _tune(
                    executor,
                    source,
                    split,
                    training,
                    config,
                    grid,
                    args.rounds,
                )
                baseline_metrics = _evaluate(
                    executor, source, split, held_out, [config], False
                )[0][1]
                candidate_metrics = _evaluate(
                    executor, source, split, held_out, [tuned], False
                )[0][1]
                baseline_fold_metrics.append(baseline_metrics)
                candidate_fold_metrics.append(candidate_metrics)
                fold_reports.append(
                    {
                        "fold": fold_index,
                        "validation_triplets": len(held_out),
                        "validation_rows": fold_counts[fold_index],
                        "baseline_exact": _round_metrics(baseline_metrics),
                        "candidate_exact": _round_metrics(candidate_metrics),
                        "tuned_config": tuned.to_dict(),
                    }
                )
                print(
                    json.dumps(
                        {
                            "source": source,
                            "fold": fold_index + 1,
                            "baseline_oof": round(baseline_metrics["score"], 4),
                            "candidate_oof": round(candidate_metrics["score"], 4),
                        }
                    ),
                    flush=True,
                )

            baseline_oof = _weighted_metrics(baseline_fold_metrics, fold_counts)
            candidate_oof = _weighted_metrics(candidate_fold_metrics, fold_counts)
            accepted = candidate_oof["score"] > baseline_oof["score"]
            full_baseline = _evaluate(
                executor, source, split, groups, [config], False
            )[0][1]
            final_config = config
            full_candidate = full_baseline
            full_tuning_summary = None
            if accepted:
                tuned, evaluated = _tune(
                    executor,
                    source,
                    split,
                    groups,
                    config,
                    grid,
                    args.rounds,
                )
                full_config, full_candidate = _exact_best(
                    executor,
                    source,
                    split,
                    groups,
                    evaluated,
                    config,
                    args.fast_top_k,
                )
                final_config = full_config.normalized(source)
                full_tuning_summary = {
                    "fast_best_config": tuned.to_dict(),
                    "exact_selected_config": final_config.to_dict(),
                }

            source_configs[source] = final_config.to_dict()
            report[source] = {
                "split": split,
                "triplets": len(groups),
                "rows": sum(fold_counts),
                "seed": args.seed,
                "fold_count": args.folds,
                "phase_i_oof_exact": _round_metrics(baseline_oof),
                "phase_i2_oof_exact": _round_metrics(candidate_oof),
                "oof_score_delta": round(
                    candidate_oof["score"] - baseline_oof["score"], 6
                ),
                "accepted": accepted,
                "phase_i_full_exact": _round_metrics(full_baseline),
                "phase_i2_full_exact": _round_metrics(full_candidate),
                "phase_i_config": config.to_dict(),
                "phase_i2_config": final_config.to_dict(),
                "full_tuning": full_tuning_summary,
                "folds": fold_reports,
            }

    phase_h = _phase_h_metrics(args.phase_h_table)
    table_header = [
        "source",
        "phase_h_score",
        "phase_i_oof_exact",
        "phase_i2_oof_exact",
        "oof_delta",
        "phase_i_full_exact",
        "phase_i2_full_exact",
        "accepted",
    ]
    table_lines = ["\t".join(table_header)]
    for source in SOURCES:
        item = report[source]
        fields = [
            source,
            f"{phase_h[source]['score']:.6f}",
            f"{item['phase_i_oof_exact']['score']:.6f}",
            f"{item['phase_i2_oof_exact']['score']:.6f}",
            f"{item['oof_score_delta']:+.6f}",
            f"{item['phase_i_full_exact']['score']:.6f}",
            f"{item['phase_i2_full_exact']['score']:.6f}",
            str(item["accepted"]).lower(),
        ]
        table_lines.append("\t".join(fields))

    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(
            {"model_names": list(MODEL_NAMES), "sources": source_configs},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    args.output_table.parent.mkdir(parents=True, exist_ok=True)
    args.output_table.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    print("\n".join(table_lines), flush=True)


if __name__ == "__main__":
    main()
