from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, FeatureNotFound, XMLParsedAsHTMLWarning
from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from floorplan_app.core.models import GraphResult, SVGResult


def _repair_geometry(geometry):
    """Return a usable geometry and whether the source polygon needed repair."""
    if geometry.is_valid:
        return geometry, False
    repaired = geometry.buffer(0)
    if repaired.is_empty:
        raise ValueError("Invalid source polygon became empty during repair")
    return repaired, True


RELATION_POLICY = "gap-aware-v2"
# CubiCasa source SVG units are roughly centimetres. Room polygons stop at wall
# faces, so rooms separated by a wall are a wall thickness apart (about 10-24
# units, rarely above 35). Gaps wider than MAX_WALL_GAP are not neighbours.
MAX_WALL_GAP = 40.0
# A boundary point faces the other room only when its gap is close to the
# pair's narrowest gap; this stops diagonal reach around corners counting.
GAP_SLACK = 8.0
SAMPLE_STEP = 4.0
MIN_DOOR_CONTACT = 20.0
MIN_OPEN_CONTACT = 60.0
MIN_WALL_CONTACT = 50.0
WALL_CLEARANCE = 0.5
# ``Door None Beside`` is a doorway without a leaf, i.e. an open passage.
DOORLESS_DOOR_KINDS = frozenset({"None"})


def _points(value: str) -> list[tuple[float, float]]:
    """Parse the simple SVG polygon format used by CubiCasa model.svg files."""
    values = [float(number) for number in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", value)]
    if len(values) < 6 or len(values) % 2:
        raise ValueError("polygon needs at least three x,y points")
    return list(zip(values[::2], values[1::2]))


def source_wall_geometries(svg: Any) -> tuple[list[Any], int]:
    """Return valid top-level Wall polygons from a CubiCasa source SVG.

    Door and window polygons are nested inside Wall groups, so only a direct
    child polygon represents the wall body. This avoids treating a threshold
    itself as a blocker for an open-passage candidate.
    """
    walls: list[Any] = []
    skipped = 0
    for group in svg.find_all("g"):
        classes = set(group.get("class", []))
        if "Wall" not in classes:
            continue
        polygon = group.find("polygon", recursive=False)
        if polygon is None or not isinstance(polygon.get("points"), str):
            skipped += 1
            continue
        try:
            geometry, repaired = _repair_geometry(Polygon(_points(polygon["points"])))
            if geometry.is_empty or geometry.area <= 0:
                skipped += 1
                continue
            walls.append(geometry)
            skipped += int(repaired)
        except (TypeError, ValueError):
            skipped += 1
    return walls, skipped


def _first_polygon_geometry(group: Any):
    polygon = group.find("polygon", recursive=False)
    if polygon is None or not isinstance(polygon.get("points"), str):
        return None
    try:
        geometry, _ = _repair_geometry(Polygon(_points(polygon["points"])))
    except (TypeError, ValueError):
        return None
    return None if geometry.is_empty or geometry.area <= 0 else geometry


def source_blocker_geometries(svg: Any) -> list[Any]:
    """Return Railing and Window polygons, which block passage like walls."""
    blockers = []
    for group in svg.find_all("g"):
        classes = set(group.get("class", []))
        if classes & {"Railing", "Window"}:
            geometry = _first_polygon_geometry(group)
            if geometry is not None:
                blockers.append(geometry)
    return blockers


def source_door_kinds(svg: Any) -> list[str]:
    """Return the CubiCasa door kind for each Threshold, in CubiGraph's order.

    CubiGraph builds ``plan.doors`` from ``Threshold`` groups; each sits inside a
    ``Door <Kind> <Side>`` group. ``""`` means the kind is not recorded.
    """
    kinds = []
    for threshold in svg.find_all("g", attrs={"class": "Threshold"}):
        parent = threshold.find_parent("g", attrs={"class": "Door"})
        classes = parent.get("class", []) if parent is not None else []
        kinds.append(classes[1] if len(classes) > 1 else "")
    return kinds


def source_room_levels(svg: Any) -> list[int]:
    """Return a 1-based floor/level index for each Space, in CubiGraph's order.

    Multi-storey CubiCasa plans hold one top-level ``Floor`` group per storey.
    Plans without Floor groups put every room on level 1.
    """
    floors = svg.find_all("g", attrs={"class": "Floor"})
    index = {id(floor): number for number, floor in enumerate(floors, start=1)}
    levels = []
    for space in svg.find_all("g", attrs={"class": "Space"}):
        floor = space.find_parent("g", attrs={"class": "Floor"})
        levels.append(index.get(id(floor), 1) if floor is not None else 1)
    return levels


def _boundary_lines(geometry) -> list[LineString]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length > 0 else []
    lines = []
    for part in getattr(geometry, "geoms", []):
        lines.extend(_boundary_lines(part))
    return lines


def _crosses_perpendicular(line: LineString, position: float, point, target) -> bool:
    """Return whether point->target leaves the boundary within 45 degrees of its normal."""
    before = line.interpolate(max(0.0, position - 0.5))
    after = line.interpolate(min(line.length, position + 0.5))
    tx, ty = after.x - before.x, after.y - before.y
    px, py = target.x - point.x, target.y - point.y
    tangent, probe = (tx * tx + ty * ty) ** 0.5, (px * px + py * py) ** 0.5
    if tangent == 0 or probe == 0:
        return True
    return abs(tx * px + ty * py) / (tangent * probe) <= 0.7072


def measure_pair_contact(room_a, room_b, *, blocker_union, door_geometries: list[Any],
                         door_kinds: list[str], door_tree: STRtree | None) -> dict[str, float]:
    """Measure what separates two room polygons along their facing boundary.

    Points are sampled every SAMPLE_STEP along room A's boundary where it faces
    room B (gap within GAP_SLACK of the narrowest gap, crossing within 45
    degrees of the boundary normal). For each point, the shortest segment to room B crosses the gap
    between them. That gap is classified as a door, a doorless opening, a
    blocker (wall, railing or window), or nothing. Returned values are
    approximate lengths in source SVG units.
    """
    contact = {"door": 0.0, "doorless": 0.0, "wall": 0.0, "open": 0.0}
    distance = room_a.distance(room_b)
    if distance > MAX_WALL_GAP:
        return contact
    reach = distance + GAP_SLACK
    facing = room_a.boundary.intersection(room_b.buffer(reach))
    for line in _boundary_lines(facing):
        samples = max(1, int(line.length / SAMPLE_STEP))
        step = line.length / samples
        for sample in range(samples):
            point = line.interpolate((sample + 0.5) * step)
            target = nearest_points(point, room_b)[1]
            gap = point.distance(target)
            if gap > reach:
                continue
            if gap > WALL_CLEARANCE and not _crosses_perpendicular(line, (sample + 0.5) * step, point, target):
                continue
            probe = LineString([point, target]) if gap > WALL_CLEARANCE else point.buffer(WALL_CLEARANCE + 0.1)
            door_kind = None
            if door_tree is not None:
                for door_index in door_tree.query(probe):
                    if door_geometries[door_index].buffer(1.0).intersects(probe):
                        door_kind = door_kinds[door_index]
                        break
            if door_kind is not None:
                contact["doorless" if door_kind in DOORLESS_DOOR_KINDS else "door"] += step
            elif blocker_union is not None and blocker_union.intersects(probe):
                contact["wall"] += step
            else:
                contact["open"] += step
    return contact


def classify_contact(contact: dict[str, float], *, walls_available: bool) -> int:
    """Return the CubiGraph relation code for measured contact (0 = none).

    Codes: 1 adjacent_to, 2 connected_by_door (via-door), 3 open_connected.
    A door takes priority, then an open passage, then a shared wall. Without any
    source wall geometry an empty gap is unknown, so it can only support
    adjacency and never an open passage.
    """
    if contact["door"] + contact["doorless"] >= MIN_DOOR_CONTACT:
        return 2 if contact["door"] >= contact["doorless"] else 3
    if walls_available and contact["open"] >= MIN_OPEN_CONTACT:
        return 3
    blocked = contact["wall"] + (0.0 if walls_available else contact["open"])
    return 1 if blocked >= MIN_WALL_CONTACT else 0


def generate_door_open_relations(plan, wall_geometries: list[Any], *, blocker_geometries: list[Any] | None = None,
                                 door_kinds: list[str] | None = None, room_levels: list[int] | None = None) -> dict[str, Any]:
    """Generate door, open-passage and wall-adjacency relations from source SVG.

    CubiCasa room polygons stop at wall faces, so rooms on either side of a wall
    are a wall thickness apart rather than touching. Each nearby room pair is
    therefore classified by what fills the gap between them (see
    ``measure_pair_contact``): a door leaf gives ``via-door``, a doorless doorway
    or an empty gap gives ``open_connected``, and a wall, railing or window gives
    adjacency. Rooms on different levels are never related.
    """
    plan.relation = []
    door_kinds = list(door_kinds) if door_kinds is not None else [""] * len(plan.doors)
    room_levels = list(room_levels) if room_levels is not None else [1] * len(plan.rooms)
    if len(door_kinds) != len(plan.doors) or len(room_levels) != len(plan.rooms):
        raise ValueError("door_kinds and room_levels must align with the CubiGraph plan")
    repairs: dict[str, Any] = {"room_polygons_repaired": 0, "door_polygons_repaired": 0,
                               "open_connected_edges": 0, "doorless_door_edges": 0}
    room_geometries = []
    for room in plan.rooms:
        geometry, repaired = _repair_geometry(room.to_shapely_polygon())
        room_geometries.append(geometry)
        repairs["room_polygons_repaired"] += int(repaired)
    door_geometries = []
    for door in plan.doors:
        geometry, repaired = _repair_geometry(door.to_shapely_polygon())
        door_geometries.append(geometry)
        repairs["door_polygons_repaired"] += int(repaired)
    blockers = list(wall_geometries) + list(blocker_geometries or [])
    blocker_union = unary_union(blockers).buffer(WALL_CLEARANCE) if blockers else None
    door_tree = STRtree(door_geometries) if door_geometries else None
    walls_available = bool(wall_geometries)
    evidence = {}
    for index, room1 in enumerate(plan.rooms):
        for other in range(index + 1, len(plan.rooms)):
            room2 = plan.rooms[other]
            label = 0
            if room_levels[index] == room_levels[other]:
                contact = measure_pair_contact(
                    room_geometries[index], room_geometries[other], blocker_union=blocker_union,
                    door_geometries=door_geometries, door_kinds=door_kinds, door_tree=door_tree,
                )
                label = classify_contact(contact, walls_available=walls_available)
                if label:
                    evidence[f"{room1.name}|{room2.name}"] = {key: round(value, 1) for key, value in contact.items() if value}
                    if label == 3:
                        repairs["open_connected_edges"] += 1
                        repairs["doorless_door_edges"] += int(contact["doorless"] >= MIN_DOOR_CONTACT)
            plan.relation.append((room1.name, label, room2.name))
    repairs["relation_evidence"] = evidence
    return repairs


def extract_graph(svg_result: SVGResult, cubigraph_repo: Path, output_path: Path) -> GraphResult:
    src = cubigraph_repo / 'src'
    if not src.exists():
        raise FileNotFoundError('CubiGraph5K is missing. Run the notebook setup cell first.')
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from plan import Plan

    warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)
    # The cluster may intentionally keep the login-home environment tiny.  lxml
    # is preferable for SVG/XML, but CubiGraph only needs basic tag traversal;
    # fall back to Python's built-in parser so a small inspection job does not
    # fail solely because the optional C-extension cannot be installed.
    try:
        soup = BeautifulSoup(svg_result.svg_text, 'lxml')
        parser_backend = 'lxml'
    except FeatureNotFound:
        warnings.warn(
            'lxml is unavailable; using Python html.parser for CubiGraph SVG parsing. '
            'Install lxml in a quota-safe environment before large-scale runs.',
            RuntimeWarning,
        )
        soup = BeautifulSoup(svg_result.svg_text, 'html.parser')
        parser_backend = 'html.parser fallback'
    plan = Plan(soup.find('svg'))
    wall_geometries, walls_skipped = source_wall_geometries(soup)
    room_levels = source_room_levels(soup)
    repairs = generate_door_open_relations(
        plan, wall_geometries, blocker_geometries=source_blocker_geometries(soup),
        door_kinds=source_door_kinds(soup), room_levels=room_levels,
    )
    adjacency = plan.get_adjacency_list()
    output_path.write_text(str(plan.generate_relation_svg()), encoding='utf-8')
    relation_counts = {1: 0, 2: 0, 3: 0}
    for neighbours in adjacency.values():
        for relation in neighbours.values():
            if relation in relation_counts:
                relation_counts[relation] += 1
    # adjacency is symmetric, so count undirected edges once.
    relation_counts = {key: value // 2 for key, value in relation_counts.items()}
    return GraphResult(
        svg_text=output_path.read_text(encoding='utf-8'), adjacency=adjacency, path=output_path,
        diagnostics={
            'nodes': len(adjacency), 'adjacent_edges': relation_counts[1],
            'door_connected_edges': relation_counts[2],
            'open_connected_edges': relation_counts[3],
            'source_wall_polygons': len(wall_geometries),
            'source_wall_polygons_skipped': walls_skipped,
            'open_connection_inference_available': bool(wall_geometries),
            'relation_policy': RELATION_POLICY,
            'room_levels': {room.name: level for room, level in zip(plan.rooms, room_levels)},
            'level_count': max(room_levels, default=1),
            'svg_parser_backend': parser_backend,
            **repairs,
            'adjacency_json': json.dumps(adjacency, indent=2),
        },
    )
