#!/usr/bin/env python3
"""Build deterministic Qwen-VL SFT data from canonical floorplan graph records.

The input is canonical JSONL from ``build_cubicasa_egtr_corpus`` (CubiGraph
edges in ``silver_edges``) or ``build_codex_topology_canonical`` (Codex edges in
``reviewed_edges``).
Images are model inputs; SVG and rule-derived data are labels only.  Manual20
or any other explicitly excluded source identity is never emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any


SCHEMA_VERSION = "qwen-floorplan-graph-sft/1"
LABEL_TIER = "silver_svg_rooms_cubigraph_edges"
TYPE_MAP = {
    "Bedroom": "bedroom", "Bath": "bathroom", "Kitchen": "kitchen",
    "LivingRoom": "living_room", "Dining": "dining_room", "Corridor": "corridor",
    "Storage": "storage", "Entry": "entrance", "Garage": "garage",
    "Outdoor": "outdoor", "Other": "other",
}
EDGE_TYPES = {"adjacent_to", "connected_by_door", "open_connected"}
EDGE_FIELDS = ("silver_edges", "reviewed_edges")
KNOWN_LIMITATIONS = {
    LABEL_TIER: "CubiGraph source-SVG rule labels; open-connected positives and absent-edge negatives may be incomplete.",
    "codex_silver": "Codex image annotations, unreviewed; door/open edges are positives only and missing pairs may be unknown.",
}


def record_edges(record: dict[str, Any]) -> list[Any]:
    """Return the edge list from whichever canonical edge field the record uses."""
    present = [field for field in EDGE_FIELDS if field in record]
    if len(present) > 1:
        raise ValueError(f"record has more than one edge field: {present}")
    edges = record.get(present[0], []) if present else []
    if not isinstance(edges, list):
        raise ValueError(f"{present[0]} must be a list")
    return edges


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def normalise_identity(value: str) -> str:
    """Make old absolute CubiCasa paths comparable with portable identities."""
    cleaned = value.strip().replace("\\\\", "/")
    parts = PurePosixPath(cleaned).parts
    corpus_indices = [index for index, part in enumerate(parts) if part == "cubicasa5k"]
    if corpus_indices:
        suffix = parts[corpus_indices[-1] + 1:]
        if suffix:
            return "/".join(suffix).strip("/")
    return cleaned.strip("/")


def load_exclusions(path: Path) -> set[str]:
    value = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("--exclude-identities must be a JSON array of source-plan identity strings")
    return {normalise_identity(item) for item in value}


CODEX_SPLIT_MAP = {"train": "train", "validation": "val", "internal_holdout": None}


def load_codex_splits(path: Path) -> dict[str, str]:
    """Codex sample manifest -> {source identity: assigned split}."""
    manifest = json.loads(path.expanduser().read_text(encoding="utf-8"))
    records = manifest.get("records") if isinstance(manifest, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a Codex selection manifest with a records list")
    splits = {}
    for record in records:
        split = record.get("assigned_split")
        if split not in CODEX_SPLIT_MAP:
            raise ValueError(f"{path}: unexpected assigned_split {split!r}")
        splits[normalise_identity(record["source_dir"])] = split
    return splits


def normalise_bbox(box: Any, image_size: Any) -> list[float]:
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(value, (int, float)) for value in box):
        raise ValueError("room bbox_xyxy must contain four numbers")
    if not isinstance(image_size, list) or len(image_size) != 2 or not all(isinstance(value, int) and value > 0 for value in image_size):
        raise ValueError("image_size must be [positive width, positive height]")
    width, height = image_size
    x0, y0, x1, y1 = (float(value) for value in box)
    if not 0 <= x0 < x1 <= width or not 0 <= y0 < y1 <= height:
        raise ValueError(f"bbox_xyxy must lie inside image_size; got {box!r} for {image_size!r}")
    return [round(x0 * 1000 / width, 2), round(y0 * 1000 / height, 2),
            round(x1 * 1000 / width, 2), round(y1 * 1000 / height, 2)]


def canonical_graph(record: dict[str, Any]) -> dict[str, Any]:
    image_size = record.get("image_size")
    prepared = []
    for room in record.get("rooms", []):
        if not isinstance(room, dict):
            raise ValueError("every room must be an object")
        source_id = room.get("room_id")
        room_type = TYPE_MAP.get(room.get("category_name"))
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("every room needs room_id")
        if room_type is None:
            raise ValueError(f"unsupported room category {room.get('category_name')!r}")
        bbox = normalise_bbox(room.get("bbox_xyxy"), image_size)
        prepared.append((bbox[1], bbox[0], bbox[3], bbox[2], room_type, source_id, bbox))
    if not prepared:
        raise ValueError("record has no rooms")
    prepared.sort()
    source_to_target: dict[str, str] = {}
    rooms = []
    for number, (_, _, _, _, room_type, source_id, bbox) in enumerate(prepared, start=1):
        if source_id in source_to_target:
            raise ValueError(f"duplicate source room ID {source_id!r}")
        target_id = f"R{number}"
        source_to_target[source_id] = target_id
        rooms.append({
            "id": target_id,
            "type": room_type,
            "bbox": bbox,
            "centroid": [round((bbox[0] + bbox[2]) / 2, 2), round((bbox[1] + bbox[3]) / 2, 2)],
        })
    edges: dict[tuple[str, str], str] = {}
    for edge in record_edges(record):
        if not isinstance(edge, dict):
            raise ValueError("every edge must be an object")
        source, target, relation = edge.get("room_a"), edge.get("room_b"), edge.get("predicate")
        if source not in source_to_target or target not in source_to_target or source == target:
            raise ValueError(f"edge has invalid source-room endpoints: {edge!r}")
        if relation not in EDGE_TYPES:
            raise ValueError(f"unsupported edge predicate {relation!r}")
        pair = tuple(sorted((source_to_target[source], source_to_target[target]), key=lambda item: int(item[1:])))
        prior = edges.get(pair)
        if prior is not None and prior != relation:
            raise ValueError(f"conflicting relations for target pair {pair!r}")
        edges[pair] = relation
    return {
        "canvas": {"width": 1000, "height": 1000},
        "rooms": rooms,
        "edges": [{"source": source, "target": target, "type": relation, "confidence": 1.0}
                  for (source, target), relation in sorted(edges.items(), key=lambda item: (int(item[0][0][1:]), int(item[0][1][1:]), item[1]))],
    }


def _box_iou(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 1.0


def _canvas_box(box: Any, image_size: Any) -> list[float] | None:
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
        return None
    if not isinstance(image_size, list) or len(image_size) != 2 or not all(isinstance(v, (int, float)) and v > 0 for v in image_size):
        return None
    width, height = image_size
    return [box[0] * 1000 / width, box[1] * 1000 / height, box[2] * 1000 / width, box[3] * 1000 / height]


def drop_sliver_rooms(record: dict[str, Any], min_box_side: float) -> tuple[dict[str, Any], list[str], int]:
    """Remove rooms whose box is a sliver (shorter side below ``min_box_side`` on
    the 0-1000 canvas) together with their edges.  These come from degenerate
    SVG spaces that are not visible in the image.  Malformed boxes are left for
    canonical_graph to reject."""
    if min_box_side <= 0 or not isinstance(record.get("rooms"), list):
        return record, [], 0
    removed = []
    for room in record["rooms"]:
        box = _canvas_box(room.get("bbox_xyxy"), record.get("image_size")) if isinstance(room, dict) else None
        if box is not None and min(box[2] - box[0], box[3] - box[1]) < min_box_side:
            removed.append(room.get("room_id"))
    if not removed:
        return record, [], 0
    gone = set(removed)
    cleaned = dict(record)
    cleaned["rooms"] = [room for room in record["rooms"] if room.get("room_id") not in gone]
    dropped_edges = 0
    for field in EDGE_FIELDS:
        if isinstance(record.get(field), list):
            kept = [edge for edge in record[field]
                    if not (isinstance(edge, dict) and (edge.get("room_a") in gone or edge.get("room_b") in gone))]
            dropped_edges += len(record[field]) - len(kept)
            cleaned[field] = kept
    return cleaned, removed, dropped_edges


def overlapping_box_reason(rooms: list[dict[str, Any]], image_size: Any, *, max_box_iou: float) -> str | None:
    """Flag two same-storey rooms whose boxes overlap with IoU above ``max_box_iou``
    (near-duplicate spaces; L-shaped rooms covering a neighbour stay well below)."""
    if max_box_iou >= 1:
        return None
    boxes = []
    for room in rooms:
        box = _canvas_box(room.get("bbox_xyxy"), image_size)
        if box is None:
            return f"invalid_bbox_{room.get('room_id')}"
        boxes.append((room.get("level", 1), room.get("room_id"), box))
    for index, (level_a, id_a, box_a) in enumerate(boxes):
        for level_b, id_b, box_b in boxes[index + 1:]:
            if level_a == level_b:
                iou = _box_iou(box_a, box_b)
                if iou > max_box_iou:
                    return f"overlapping_boxes_{id_a}_{id_b}_iou_{iou:.3f}_exceeds_{max_box_iou:g}"
    return None


REASON_KINDS = ("fewer_than", "other_fraction", "other_or_outdoor_fraction", "overlapping_boxes", "invalid")


def reason_kind(reason: str) -> str:
    return next((kind for kind in REASON_KINDS if reason.startswith(kind)), "other")


def quality_exclusion_reason(
    record: dict[str, Any], *, min_rooms: int, max_other_outdoor_fraction: float,
    max_other_fraction: float = 1.0, max_box_iou: float = 1.0,
) -> str | None:
    """Return a reproducible reason to omit weak silver supervision."""
    rooms = record.get("rooms")
    if not isinstance(rooms, list):
        return "invalid_rooms"
    if len(rooms) < min_rooms:
        return f"fewer_than_{min_rooms}_rooms"
    categories = [room.get("category_name") for room in rooms if isinstance(room, dict)]
    if len(categories) != len(rooms):
        return "invalid_room_record"
    total = len(categories) or 1
    other = sum(category == "Other" for category in categories) / total
    if not categories or other > max_other_fraction:
        return f"other_fraction_{other:.3f}_exceeds_{max_other_fraction:.3f}"
    weak = sum(category in {"Other", "Outdoor"} for category in categories) / total
    if weak > max_other_outdoor_fraction:
        return f"other_or_outdoor_fraction_{weak:.3f}_exceeds_{max_other_outdoor_fraction:.3f}"
    return overlapping_box_reason(rooms, record.get("image_size"), max_box_iou=max_box_iou)


def system_prompt() -> str:
    return (
        "You are an architectural floorplan parser. Return exactly one valid JSON object and nothing else. "
        "From the supplied floorplan image, identify enclosed rooms and direct room relations. "
        "Use room types bedroom, bathroom, kitchen, living_room, dining_room, corridor, storage, balcony, "
        "entrance, garage, outdoor, or other. Use a normalised 1000 by 1000 canvas; x increases left-to-right "
        "and y increases top-to-bottom. Every room needs an approximate bbox [x0,y0,x1,y1] and centroid [x,y]. "
        "Use adjacent_to for a shared boundary, connected_by_door for a visible door, and open_connected for a "
        "direct unobstructed opening. Use at most one relation per unordered pair."
    )


def make_record(record: dict[str, Any]) -> dict[str, Any]:
    plan_id, split, image_path, identity = (record.get("plan_id"), record.get("split"), record.get("image_path"), record.get("source_identity"))
    if not isinstance(plan_id, str) or not plan_id:
        raise ValueError("missing plan_id")
    if split not in {"train", "val"}:
        raise ValueError(f"{plan_id}: split must be train or val")
    if not isinstance(image_path, str) or not image_path:
        raise ValueError(f"{plan_id}: missing image_path")
    if not isinstance(identity, str) or not identity:
        raise ValueError(f"{plan_id}: missing source_identity")
    target = canonical_graph(record)
    label_tier = record.get("label_tier", LABEL_TIER)
    target_text = json.dumps(target, separators=(",", ":"), ensure_ascii=False)
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": plan_id,
        "plan_id": plan_id,
        "split": split,
        "image_path": image_path,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": "Parse this floorplan image into the required spatial room graph JSON."},
            ]},
            {"role": "assistant", "content": target_text},
        ],
        "target_graph": target,
        "provenance": {
            "label_tier": label_tier,
            "source_identity": identity,
            "source_svg": record.get("svg_path"),
            "source_graph": record.get("provenance", {}).get("graph_path"),
            "source_record_provenance": record.get("provenance", {}),
            "known_limitations": KNOWN_LIMITATIONS.get(label_tier, "See source record provenance."),
        },
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-corpus", type=Path, required=True, help="JSONL from build_cubicasa_egtr_corpus.py")
    parser.add_argument("--exclude-identities", type=Path, required=True, help="Manual/calibration source identities excluded from all SFT splits")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="Deterministic smoke-test record limit")
    parser.add_argument("--min-rooms", type=int, default=1, help="Exclude plans with fewer room instances (default keeps all valid records).")
    parser.add_argument("--max-other-outdoor-fraction", type=float, default=1.0,
                        help="Exclude when strictly more than this fraction of rooms are Other or Outdoor.")
    parser.add_argument("--max-other-fraction", type=float, default=1.0,
                        help="Exclude when strictly more than this fraction of rooms are Other (Outdoor not counted).")
    parser.add_argument("--min-box-side", type=float, default=0.0,
                        help="Remove rooms (and their edges) whose box's shorter side is below this on the 0-1000 canvas (0 = off).")
    parser.add_argument("--max-box-iou", type=float, default=1.0,
                        help="Exclude plans where two same-storey room boxes overlap with IoU strictly above this (1 = off).")
    parser.add_argument("--codex-manifest", type=Path,
                        help="Codex selection manifest: plans it covers follow its split (train -> train, "
                             "validation -> val, internal_holdout -> kept out as test), so a plan is on the same "
                             "side in every stage.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.min_rooms < 1:
        parser.error("--min-rooms must be at least 1")
    if not 0 <= args.max_other_outdoor_fraction <= 1:
        parser.error("--max-other-outdoor-fraction must be between 0 and 1")
    if not 0 <= args.max_other_fraction <= 1 or not 0 <= args.max_box_iou <= 1:
        parser.error("--max-other-fraction and --max-box-iou must be between 0 and 1")
    if not 0 <= args.min_box_side < 1000:
        parser.error("--min-box-side must be in [0, 1000)")

    source = args.canonical_corpus.expanduser().resolve()
    exclusions = load_exclusions(args.exclude_identities)
    destination = args.output_dir.expanduser().resolve()
    if destination.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {destination}; use --overwrite to replace it")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    source_rows = sorted(read_jsonl(source), key=lambda row: str(row.get("plan_id", "")))
    if args.limit:
        source_rows = source_rows[:args.limit]
    codex_splits = load_codex_splits(args.codex_manifest) if args.codex_manifest else {}
    split_changes: Counter[str] = Counter()
    records, excluded, quality_excluded, errors, sliver_removed = [], [], [], [], []
    for row in source_rows:
        identity = row.get("source_identity")
        if isinstance(identity, str) and identity.strip("/") in exclusions:
            excluded.append({"plan_id": row.get("plan_id"), "source_identity": identity, "reason": "explicit_training_exclusion"})
            continue
        codex_split = codex_splits.get(normalise_identity(identity)) if isinstance(identity, str) else None
        if codex_split == "internal_holdout":
            excluded.append({"plan_id": row.get("plan_id"), "source_identity": identity, "reason": "codex_internal_holdout_test"})
            split_changes["codex_internal_holdout -> excluded"] += 1
            continue
        if codex_split:
            target = CODEX_SPLIT_MAP[codex_split]
            split_changes[f"codex_{codex_split}: {row.get('split')} -> {target}"] += 1
            row = {**row, "split": target}
        row, slivers, sliver_edges = drop_sliver_rooms(row, args.min_box_side)
        if slivers:
            sliver_removed.append({"plan_id": row.get("plan_id"), "source_identity": identity,
                                   "rooms": slivers, "edges": sliver_edges})
        quality_reason = quality_exclusion_reason(
            row, min_rooms=args.min_rooms, max_other_outdoor_fraction=args.max_other_outdoor_fraction,
            max_other_fraction=args.max_other_fraction, max_box_iou=args.max_box_iou,
        )
        if quality_reason:
            quality_excluded.append({"plan_id": row.get("plan_id"), "source_identity": identity, "reason": quality_reason})
            continue
        try:
            records.append(make_record(row))
        except (TypeError, ValueError) as error:
            errors.append({"plan_id": row.get("plan_id"), "error": str(error)})
    plan_ids = [record["plan_id"] for record in records]
    if len(set(plan_ids)) != len(plan_ids):
        raise ValueError("duplicate plan_id after conversion")
    by_split = {split: [record for record in records if record["split"] == split] for split in ("train", "val")}
    if not by_split["train"] or not by_split["val"]:
        raise ValueError("both train and val need at least one valid, non-excluded record")
    write_jsonl(destination / "train.jsonl", by_split["train"])
    write_jsonl(destination / "val.jsonl", by_split["val"])
    write_jsonl(destination / "excluded.jsonl", excluded)
    write_jsonl(destination / "quality_excluded.jsonl", quality_excluded)
    write_jsonl(destination / "errors.jsonl", errors)
    write_jsonl(destination / "sliver_rooms_removed.jsonl", sliver_removed)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "label_tier": ",".join(sorted({record["provenance"]["label_tier"] for record in records})),
        "source_canonical_corpus": str(source),
        "source_canonical_corpus_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "excluded_identities_sha256": hashlib.sha256(args.exclude_identities.expanduser().read_bytes()).hexdigest(),
        "records": {"train": len(by_split["train"]), "val": len(by_split["val"]), "excluded": len(excluded),
                    "quality_excluded": len(quality_excluded), "errors": len(errors)},
        "room_types": dict(sorted(Counter(room["type"] for record in records for room in record["target_graph"]["rooms"]).items())),
        "edge_types": dict(sorted(Counter(edge["type"] for record in records for edge in record["target_graph"]["edges"]).items())),
        "manual20_policy": "All identities in --exclude-identities are excluded from training and validation.",
        "codex_split_alignment": {"codex_manifest": str(args.codex_manifest.expanduser().resolve()) if args.codex_manifest else None,
                                  "sha256": hashlib.sha256(args.codex_manifest.expanduser().read_bytes()).hexdigest() if args.codex_manifest else None,
                                  "changes": dict(sorted(split_changes.items()))},
        "quality_filter": {"min_rooms": args.min_rooms, "max_other_outdoor_fraction": args.max_other_outdoor_fraction,
                           "max_other_fraction": args.max_other_fraction, "min_box_side": args.min_box_side,
                           "max_box_iou": args.max_box_iou,
                           "rule": ("Drop when rooms < min_rooms; Other fraction > max_other_fraction; Other+Outdoor "
                                    "fraction > max_other_outdoor_fraction; or two same-storey boxes have IoU > max_box_iou. "
                                    "Before these checks, rooms whose box's shorter side < min_box_side on the 0-1000 "
                                    "canvas are removed with their edges (sliver_rooms_removed.jsonl)."),
                           "sliver_rooms_removed": sum(len(item["rooms"]) for item in sliver_removed),
                           "sliver_edges_removed": sum(item["edges"] for item in sliver_removed),
                           "plans_with_sliver_rooms": len(sliver_removed),
                           "reasons": dict(sorted(Counter(reason_kind(item["reason"]) for item in quality_excluded).items()))},
    }
    (destination / "dataset_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
