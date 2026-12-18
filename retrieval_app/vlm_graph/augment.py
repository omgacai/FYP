"""Training-time image augmentation for the image -> room graph LoRA.

Configured from the experiment TOML (``[augmentation]``, see
configs/graph_lora/TEMPLATE.toml). The training set grows to ``repeats`` times
its size (or to ``target_rows``): every plan is kept once unchanged and the
extra copies each get exactly ONE transform, chosen so the shares match the
``percent`` given per transform. Validation is never augmented.

A transform changes the image, so the target graph is changed with it: room
boxes are moved exactly, then rooms are re-sorted and renumbered R1, R2, ...
in reading order (the same order the dataset builder uses) and edges are
remapped. Only transforms whose box change is exact are allowed: flips,
90-degree rotations/transposes, and pixel-only transforms (colour, blur,
noise, compression...). Crops, arbitrary-angle rotations and affine warps
would make the axis-aligned room boxes wrong, so they are rejected.
"""
from __future__ import annotations

import json
import random
import warnings
from typing import Any

# Geometric transforms whose effect on an axis-aligned box is exact.
EXACT_GEOMETRIC = {"HorizontalFlip", "VerticalFlip", "RandomRotate90", "Transpose", "D4", "SquareSymmetry"}
SPEC_KEYS = {"repeats", "target_rows", "seed", "transforms"}
TRANSFORM_KEYS = {"name", "percent", "params"}


class AugmentationError(ValueError):
    pass


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Check the ``[augmentation]`` table's shape (no albumentations import needed)."""
    if not isinstance(spec, dict):
        raise AugmentationError("[augmentation] must be a table")
    unknown = sorted(set(spec) - SPEC_KEYS)
    if unknown:
        raise AugmentationError(f"[augmentation] unknown keys {unknown}; allowed {sorted(SPEC_KEYS)}")
    if ("repeats" in spec) == ("target_rows" in spec):
        raise AugmentationError("[augmentation] set exactly one of repeats (e.g. 4 = original + 3 augmented copies) "
                                "or target_rows (total training rows)")
    if "repeats" in spec and (not isinstance(spec["repeats"], (int, float)) or isinstance(spec["repeats"], bool)
                              or spec["repeats"] < 1):
        raise AugmentationError("[augmentation].repeats must be a number >= 1")
    if "target_rows" in spec and (not isinstance(spec["target_rows"], int) or isinstance(spec["target_rows"], bool)
                                  or spec["target_rows"] < 1):
        raise AugmentationError("[augmentation].target_rows must be a positive integer")
    if not isinstance(spec.get("seed", 0), int):
        raise AugmentationError("[augmentation].seed must be an integer")
    transforms = spec.get("transforms")
    if not isinstance(transforms, list) or not transforms:
        raise AugmentationError("[augmentation] needs at least one [[augmentation.transforms]] entry")
    names = []
    for index, item in enumerate(transforms):
        where = f"[[augmentation.transforms]] #{index + 1}"
        if not isinstance(item, dict):
            raise AugmentationError(f"{where} must be a table")
        bad = sorted(set(item) - TRANSFORM_KEYS)
        if bad:
            raise AugmentationError(f"{where}: unknown keys {bad}; allowed {sorted(TRANSFORM_KEYS)}")
        if not isinstance(item.get("name"), str) or not item["name"]:
            raise AugmentationError(f"{where}: name must be an albumentations class name, e.g. \"HorizontalFlip\"")
        percent = item.get("percent")
        if not isinstance(percent, (int, float)) or isinstance(percent, bool) or percent <= 0:
            raise AugmentationError(f"{where} ({item['name']}): percent must be > 0")
        if not isinstance(item.get("params", {}), dict):
            raise AugmentationError(f"{where} ({item['name']}): params must be a table")
        names.append(item["name"])
    if len(set(names)) != len(names):
        raise AugmentationError("[augmentation] lists the same transform twice; give each name once with its total percent")
    total = sum(float(item["percent"]) for item in transforms)
    if abs(total - 100.0) > 1e-6:
        raise AugmentationError(f"[augmentation] transform percents must add up to 100 (got {total:g})")
    return spec


def build_transforms(spec: dict[str, Any]) -> dict[str, Any]:
    """``{name: albumentations.Compose}``; each applies its one transform every time (p=1)."""
    import albumentations as A

    validate_spec(spec)
    composed = {}
    for index, item in enumerate(spec["transforms"]):
        name = item["name"]
        cls = getattr(A, name, None)
        if not isinstance(cls, type) or not issubclass(cls, A.BasicTransform):
            raise AugmentationError(f"{name!r} is not an albumentations transform (albumentations {A.__version__})")
        if not issubclass(cls, A.ImageOnlyTransform) and name not in EXACT_GEOMETRIC:
            raise AugmentationError(
                f"{name!r} moves pixels in a way that axis-aligned room boxes cannot follow exactly. "
                f"Allowed geometric transforms: {sorted(EXACT_GEOMETRIC)}; any pixel-only transform is fine.")
        params = {key: value for key, value in item.get("params", {}).items()}
        if "p" in params:
            raise AugmentationError(f"{name}: do not set p; how often it is used comes from percent")
        try:
            # albumentations validates values with pydantic but only warns about
            # unknown argument names; a typo in the TOML must fail instead.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                transform = cls(p=1.0, **params)
        except Exception as error:
            raise AugmentationError(f"{name}: invalid params {params}: {error}") from error
        for warning in caught:
            if "not valid for transform" in str(warning.message):
                raise AugmentationError(f"{name}: {warning.message}")
        geometric = not issubclass(cls, A.ImageOnlyTransform)
        bbox_params = A.BboxParams(format="albumentations", label_fields=["room_index"], clip=True,
                                   min_area=0.0, min_visibility=0.0) if geometric else None
        composed[name] = A.Compose([transform], seed=int(spec.get("seed", 0)) + index, bbox_params=bbox_params)
    return composed


def allocate(total: int, percents: list[float]) -> list[int]:
    """Split ``total`` into integer counts proportional to ``percents`` (largest remainder)."""
    raw = [total * p / 100.0 for p in percents]
    counts = [int(value) for value in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def expand_rows(rows: list[dict[str, Any]], spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return the training rows (originals + augmented copies) and a summary.

    Copies are spread evenly over plans (copy ``j`` belongs to plan ``j % N``),
    and the transform for each copy is drawn without replacement from a pool
    holding exactly the configured share of each transform.
    """
    validate_spec(spec)
    plans = len(rows)
    if plans == 0:
        return [], {"plans": 0, "rows": 0, "augmented_rows": 0, "per_transform": {}}
    total = round(spec["repeats"] * plans) if "repeats" in spec else int(spec["target_rows"])
    if total < plans:
        raise AugmentationError(f"[augmentation].target_rows ({total}) is below the {plans} training plans")
    extra = total - plans
    names = [item["name"] for item in spec["transforms"]]
    counts = allocate(extra, [float(item["percent"]) for item in spec["transforms"]])
    pool = [name for name, count in zip(names, counts) for _ in range(count)]
    rng = random.Random(int(spec.get("seed", 0)))
    rng.shuffle(pool)
    out = list(rows)
    for j, name in enumerate(pool):
        source = rows[j % plans]
        out.append({**source, "sample_id": f"{source.get('sample_id', source.get('plan_id'))}#aug{j // plans + 1}-{name}",
                    "augmentation": name})
    summary = {"plans": plans, "rows": len(out), "augmented_rows": extra,
               "repeats": round(len(out) / plans, 4), "per_transform": dict(zip(names, counts)),
               "seed": int(spec.get("seed", 0))}
    return out, summary


def renumber_graph(rooms: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
    """Sort rooms in reading order, number them R1..Rn and remap edges, as the SFT builder does."""
    prepared = []
    for index, room in enumerate(rooms):
        bbox = [round(float(value), 2) for value in room["bbox"]]
        prepared.append((bbox[1], bbox[0], bbox[3], bbox[2], room["type"], index, room["id"], bbox))
    prepared.sort()
    mapping, out_rooms = {}, []
    for number, (_, _, _, _, room_type, _, old_id, bbox) in enumerate(prepared, start=1):
        mapping[old_id] = f"R{number}"
        out_rooms.append({"id": f"R{number}", "type": room_type, "bbox": bbox,
                          "centroid": [round((bbox[0] + bbox[2]) / 2, 2), round((bbox[1] + bbox[3]) / 2, 2)]})
    out_edges = {}
    for edge in edges:
        a, b = sorted((mapping[edge["source"]], mapping[edge["target"]]), key=lambda item: int(item[1:]))
        out_edges[(a, b)] = edge
    return {
        "canvas": {"width": 1000, "height": 1000},
        "rooms": out_rooms,
        "edges": [{**edge, "source": a, "target": b}
                  for (a, b), edge in sorted(out_edges.items(), key=lambda kv: (int(kv[0][0][1:]), int(kv[0][1][1:]), kv[1]["type"]))],
    }


def target_text(graph: dict[str, Any]) -> str:
    """Serialise a target graph exactly as the SFT builder writes the assistant message."""
    return json.dumps(graph, separators=(",", ":"), ensure_ascii=False)


def apply(transform: Any, image: Any, graph: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Apply one composed transform to a PIL image and its target graph."""
    import numpy as np
    from PIL import Image

    rooms = graph["rooms"]
    if "bboxes" not in getattr(transform, "processors", {}):  # pixel-only: boxes and graph unchanged
        result = transform(image=np.asarray(image.convert("RGB")))
        return Image.fromarray(result["image"]), renumber_graph(rooms, graph["edges"])
    boxes = [[min(max(value / 1000.0, 0.0), 1.0) for value in room["bbox"]] for room in rooms]
    result = transform(image=np.asarray(image.convert("RGB")), bboxes=boxes, room_index=list(range(len(rooms))))
    moved = {int(index): box for index, box in zip(result["room_index"], result["bboxes"])}
    if len(moved) != len(rooms):
        raise AugmentationError(f"augmentation dropped {len(rooms) - len(moved)} of {len(rooms)} room boxes")
    new_rooms = [{**room, "bbox": [float(value) * 1000.0 for value in moved[index]]} for index, room in enumerate(rooms)]
    return Image.fromarray(result["image"]), renumber_graph(new_rooms, graph["edges"])
