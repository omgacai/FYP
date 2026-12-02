#!/usr/bin/env python3
"""Freeze a reproducible, plan-disjoint Codex topology annotation sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

SOURCE_PARTITIONS = ("train", "val", "test")
TARGET_SPLITS = (("train", 75), ("validation", 15), ("internal_holdout", 10))


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def proportional_counts(capacities: dict[tuple[str, str], int], total: int) -> dict[tuple[str, str], int]:
    available = sum(capacities.values())
    if available < total:
        raise ValueError(f"Need {total} eligible plans; found only {available}.")
    raw = {key: total * value / available for key, value in capacities.items()}
    counts = {key: int(value) for key, value in raw.items()}
    remainder = total - sum(counts.values())
    for key in sorted(raw, key=lambda item: (raw[item] - counts[item], item), reverse=True)[:remainder]:
        counts[key] += 1
    return counts


def assign_splits(records_by_stratum: dict[tuple[str, str], list[dict]], seed: int) -> None:
    """Assign exactly 75/15/10 while keeping every stratum near those proportions."""
    rng = random.Random(seed + 1)
    remaining = dict(TARGET_SPLITS)
    rates = {name: count / 100 for name, count in TARGET_SPLITS}
    assigned: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for stratum in sorted(records_by_stratum, key=lambda key: (-len(records_by_stratum[key]), key)):
        records = records_by_stratum[stratum]
        rng.shuffle(records)
        desired = {name: len(records) * rate for name, rate in rates.items()}
        for record in records:
            choices = [name for name, available in remaining.items() if available]
            selected = max(choices, key=lambda name: (desired[name] - assigned[stratum][name], remaining[name], name))
            record["assigned_split"] = selected
            assigned[stratum][selected] += 1
            remaining[selected] -= 1
    if any(remaining.values()):
        raise AssertionError(f"Could not satisfy assigned split quotas: {remaining}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cubicasa-root", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--quality-folder", action="append", dest="quality_folders",
                        help="Restrict selection to this physical quality folder; may be repeated.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.cubicasa_root.resolve()
    output = args.output.resolve()
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite frozen manifest: {output}")
    excluded = {str(Path(value).resolve()) for value in json.loads(args.exclude_manifest.read_text())}
    candidates: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for partition in SOURCE_PARTITIONS:
        for line in (root / f"{partition}.txt").read_text().splitlines():
            relative_dir = line.strip().strip("/")
            if not relative_dir:
                continue
            plan_dir = root / relative_dir
            image = plan_dir / "F1_original.png"
            if not image.is_file() or str(plan_dir.resolve()) in excluded:
                continue
            quality_folder, identity = relative_dir.split("/", maxsplit=1)
            if args.quality_folders and quality_folder not in args.quality_folders:
                continue
            with Image.open(image) as raster:
                width, height = raster.size
            candidates[(partition, quality_folder)].append({
                "plan_id": f"{identity.replace('/', '_')}_{quality_folder}",
                "source_partition": partition,
                "quality_folder": quality_folder,
                "source_dir": relative_dir,
                "image_path": str(image),
                "image_width": width,
                "image_height": height,
                "image_sha256": digest(image),
            })

    allocation = proportional_counts({key: len(value) for key, value in candidates.items()}, 100)
    rng = random.Random(args.seed)
    selected: dict[tuple[str, str], list[dict]] = {}
    for key, count in allocation.items():
        selected[key] = rng.sample(candidates[key], count)
    assign_splits(selected, args.seed)
    records = sorted((record for group in selected.values() for record in group), key=lambda record: record["plan_id"])
    payload = {
        "schema_version": "codex-topology-selection-manifest/1",
        "dataset": "CubiCasa5K",
        "selection_seed": args.seed,
        "selection_rules": {
            "image_name": "F1_original.png",
            "excluded_manifest": str(args.exclude_manifest.resolve()),
            "excluded_manual20_identities": len(excluded),
            "stratification": ["source_partition", "quality_folder"],
            "source_partitions": list(SOURCE_PARTITIONS),
            "available_quality_folders": sorted({key[1] for key in candidates}),
            "requested_quality_folders": args.quality_folders,
        },
        "target_assigned_splits": dict(TARGET_SPLITS),
        "selected_stratum_counts": [
            {"source_partition": key[0], "quality_folder": key[1], "count": allocation[key]}
            for key in sorted(allocation)
        ],
        "records": records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(records)} records to {output}")


if __name__ == "__main__":
    main()
