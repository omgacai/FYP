"""Instance-level scores for predicted room graphs against reference graphs.

Both graphs use the SFT target format: rooms with ``id``, ``type`` and ``bbox``
on a 1000x1000 canvas, and undirected edges ``{source, target, type}``.

Rooms are matched one-to-one by box IoU, ignoring type, so a room that is found
but mislabelled counts as found (``room_detection``) but not as correct
(``room``). Edges are then translated through that matching: an edge is a true
positive only when both endpoints were matched to the reference rooms that the
reference edge joins.

Pure Python plus optional SciPy, so the same code can score saved predictions on
a laptop and serve as a reward function for later RL.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Iterable

EDGE_TYPES = ("adjacent_to", "connected_by_door", "open_connected")


# --------------------------------------------------------------------------- parsing

def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object in model output, or None if there is none."""
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else stripped
    for attempt in (candidate, candidate[candidate.find("{"): candidate.rfind("}") + 1]):
        try:
            value = json.loads(attempt)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _box(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        return None
    x0, y0, x1, y1 = (float(item) for item in value)
    return [x0, y0, x1, y1] if x1 > x0 and y1 > y0 else None


def lenient_graph(value: Any) -> tuple[dict[str, Any], list[str]]:
    """Keep the usable parts of a graph and list what was dropped.

    Strict schema validation rejects a whole graph for one bad edge; for scoring
    it is more informative to score what is there and count the problems.
    """
    problems: list[str] = []
    rooms: list[dict[str, Any]] = []
    ids: set[str] = set()
    raw_rooms = value.get("rooms") if isinstance(value, dict) else None
    if not isinstance(raw_rooms, list):
        return {"rooms": [], "edges": []}, ["missing rooms array"]
    for room in raw_rooms:
        room_id = room.get("id") if isinstance(room, dict) else None
        box = _box(room.get("bbox")) if isinstance(room, dict) else None
        if not isinstance(room_id, str) or not room_id or room_id in ids:
            problems.append(f"bad or duplicate room id: {room_id!r}")
            continue
        if box is None:
            problems.append(f"room {room_id} has no valid bbox")
            continue
        ids.add(room_id)
        rooms.append({"id": room_id, "type": str(room.get("type")), "bbox": box})
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    raw_edges = value.get("edges", [])
    for edge in raw_edges if isinstance(raw_edges, list) else []:
        if not isinstance(edge, dict):
            problems.append("edge is not an object")
            continue
        source, target, relation = edge.get("source"), edge.get("target"), edge.get("type")
        if source not in ids or target not in ids or source == target:
            problems.append(f"edge endpoints invalid: {source!r}-{target!r}")
            continue
        pair = tuple(sorted((source, target)))
        if pair in seen:
            problems.append(f"duplicate edge {pair}")
            continue
        seen.add(pair)
        edges.append({"source": source, "target": target, "type": str(relation)})
    return {"rooms": rooms, "edges": edges}, problems


def parse_prediction(raw_output: str) -> tuple[dict[str, Any] | None, list[str]]:
    value = extract_json_object(raw_output)
    if value is None:
        return None, ["no JSON object in output (truncated or prose?)"]
    return lenient_graph(value)


# --------------------------------------------------------------------------- matching

def box_iou(left: list[float], right: list[float]) -> float:
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match_rooms(predicted: list[dict[str, Any]], reference: list[dict[str, Any]], min_iou: float) -> dict[str, str]:
    """One-to-one predicted-id -> reference-id matching that maximises total IoU."""
    if not predicted or not reference:
        return {}
    ious = [[box_iou(p["bbox"], r["bbox"]) for r in reference] for p in predicted]
    pairs: list[tuple[int, int]]
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment([[-value for value in row] for row in ious])
        pairs = list(zip(rows.tolist(), cols.tolist()))
    except ImportError:  # greedy fallback
        candidates = sorted(((ious[i][j], i, j) for i in range(len(predicted)) for j in range(len(reference))), reverse=True)
        used_p: set[int] = set()
        used_r: set[int] = set()
        pairs = []
        for _, i, j in candidates:
            if i not in used_p and j not in used_r:
                pairs.append((i, j))
                used_p.add(i)
                used_r.add(j)
    return {predicted[i]["id"]: reference[j]["id"] for i, j in pairs if ious[i][j] >= min_iou}


# --------------------------------------------------------------------------- scoring

def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _edge_set(edges: Iterable[dict[str, Any]], rename: dict[str, str] | None = None) -> set[tuple[str, str, str]]:
    result = set()
    for edge in edges:
        source, target = edge["source"], edge["target"]
        if rename is not None:
            source = rename.get(source, f"unmatched:{source}")
            target = rename.get(target, f"unmatched:{target}")
        result.add((*sorted((source, target)), edge["type"]))
    return result


def score_plan(predicted: dict[str, Any] | None, reference: dict[str, Any], min_iou: float = 0.5) -> dict[str, Any]:
    """Count TP/FP/FN for one plan. ``predicted=None`` means unparseable output."""
    ref_rooms = reference["rooms"]
    ref_edges = _edge_set(reference["edges"])
    pred_rooms = predicted["rooms"] if predicted else []
    matches = match_rooms(pred_rooms, ref_rooms, min_iou)
    ref_type = {room["id"]: room["type"] for room in ref_rooms}
    typed_tp = sum(1 for room in pred_rooms if room["id"] in matches and room["type"] == ref_type[matches[room["id"]]])
    pred_edges = _edge_set(predicted["edges"], matches) if predicted else set()

    counts: dict[str, int] = {
        "room_detection_tp": len(matches), "room_detection_fp": len(pred_rooms) - len(matches),
        "room_detection_fn": len(ref_rooms) - len(matches),
        "room_tp": typed_tp, "room_fp": len(pred_rooms) - typed_tp, "room_fn": len(ref_rooms) - typed_tp,
        "edge_tp": len(pred_edges & ref_edges), "edge_fp": len(pred_edges - ref_edges), "edge_fn": len(ref_edges - pred_edges),
    }
    pred_pairs = {edge[:2] for edge in pred_edges}
    ref_pairs = {edge[:2] for edge in ref_edges}
    counts.update({"topology_tp": len(pred_pairs & ref_pairs), "topology_fp": len(pred_pairs - ref_pairs),
                   "topology_fn": len(ref_pairs - pred_pairs)})
    for relation in EDGE_TYPES:
        p = {edge for edge in pred_edges if edge[2] == relation}
        r = {edge for edge in ref_edges if edge[2] == relation}
        counts[f"{relation}_tp"], counts[f"{relation}_fp"], counts[f"{relation}_fn"] = len(p & r), len(p - r), len(r - p)
    result: dict[str, Any] = {"parsed": predicted is not None, "pred_rooms": len(pred_rooms),
                              "ref_rooms": len(ref_rooms), "pred_edges": len(pred_edges), "ref_edges": len(ref_edges),
                              "counts": counts}
    for name in ("room_detection", "room", "edge", "topology"):
        result[f"{name}_f1"] = prf(counts[f"{name}_tp"], counts[f"{name}_fp"], counts[f"{name}_fn"])["f1"]
    return result


METRIC_GROUPS = ("room_detection", "room", "edge", "topology", *EDGE_TYPES)


def aggregate(plans: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro (pooled counts) and macro (mean per-plan F1) summaries."""
    totals: dict[str, int] = defaultdict(int)
    for plan in plans:
        for key, value in plan["counts"].items():
            totals[key] += value
    summary: dict[str, Any] = {
        "plans": len(plans),
        "parse_rate": sum(plan["parsed"] for plan in plans) / len(plans) if plans else 0.0,
        "strict_valid_rate": sum(plan.get("strict_valid", False) for plan in plans) / len(plans) if plans else 0.0,
        "micro": {group: prf(totals[f"{group}_tp"], totals[f"{group}_fp"], totals[f"{group}_fn"]) for group in METRIC_GROUPS},
        "macro_f1": {group: sum(plan[f"{group}_f1"] for plan in plans) / len(plans) if plans else 0.0
                     for group in ("room_detection", "room", "edge", "topology")},
        "room_type_accuracy_on_matched": totals["room_tp"] / totals["room_detection_tp"] if totals["room_detection_tp"] else 0.0,
        "mean_room_count_abs_error": sum(abs(p["pred_rooms"] - p["ref_rooms"]) for p in plans) / len(plans) if plans else 0.0,
        "counts": dict(totals),
    }
    return summary


def graph_reward(raw_output: str, reference: dict[str, Any], min_iou: float = 0.5,
                 weights: tuple[float, float, float] = (0.1, 0.3, 0.6)) -> float:
    """Scalar in [0, 1] for RL: format + typed-room F1 + typed-edge F1."""
    predicted, _ = parse_prediction(raw_output)
    if predicted is None:
        return 0.0
    plan = score_plan(predicted, reference, min_iou)
    w_format, w_room, w_edge = weights
    return w_format + w_room * plan["room_f1"] + w_edge * plan["edge_f1"]
