from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from floorplan_app.core.models import SVGResult
from floorplan_app.pipeline.graph_extractor import extract_graph


REPO_ROOT = Path(__file__).resolve().parents[2]
CUBIGRAPH_ROOT = REPO_ROOT / "third_party" / "CubiGraph5K"


def svg(*, wall: bool = False, outer_wall: bool = False, door: bool = False) -> str:
    wall_svg = (
        '<g class="Wall"><polygon points="98,0 102,0 102,100 98,100"/></g>' if wall else ""
    )
    outer_wall_svg = (
        '<g class="Wall"><polygon points="0,0 4,0 4,100 0,100"/></g>' if outer_wall else ""
    )
    door_svg = (
        '<g class="Threshold"><polygon points="98,40 102,40 102,60 98,60"/></g>' if door else ""
    )
    return f'''<svg width="200" height="100">
      <g class="Space LivingRoom"><polygon points="0,0 100,0 100,100 0,100"/></g>
      <g class="Space Kitchen"><polygon points="100,0 200,0 200,100 100,100"/></g>
      {wall_svg}{outer_wall_svg}{door_svg}
    </svg>'''


class OpenConnectionExtractionTests(unittest.TestCase):
    def extract(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "relations.svg"
            return extract_graph(
                SVGResult(svg_text=svg(**kwargs), path=Path("synthetic.svg"), diagnostics={}),
                CUBIGRAPH_ROOT,
                output,
            )

    def test_unblocked_shared_boundary_is_open_connected_when_walls_are_available(self):
        graph = self.extract(outer_wall=True)
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 3)
        self.assertEqual(graph.diagnostics["open_connected_edges"], 1)

    def test_missing_wall_geometry_keeps_boundary_as_unknown_adjacency(self):
        graph = self.extract()
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 1)
        self.assertFalse(graph.diagnostics["open_connection_inference_available"])

    def test_wall_blocks_open_connection(self):
        graph = self.extract(wall=True)
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 1)
        self.assertEqual(graph.diagnostics["open_connected_edges"], 0)

    def test_detected_door_has_priority_over_open_connection(self):
        graph = self.extract(door=True)
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 2)
        self.assertEqual(graph.diagnostics["open_connected_edges"], 0)


def plan_svg(body: str, width: int = 220) -> str:
    return f'<svg width="{width}" height="100">{body}</svg>'


def space(kind: str, x0: float, x1: float, y0: float = 0, y1: float = 100) -> str:
    return f'<g class="Space {kind}"><polygon points="{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"/></g>'


def wall(x0: float, x1: float, y0: float = 0, y1: float = 100, inner: str = "") -> str:
    return f'<g class="Wall"><polygon points="{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"/>{inner}</g>'


def door(kind: str, x0: float, x1: float, y0: float, y1: float) -> str:
    points = f"{x0},{y0} {x1},{y0} {x1},{y1} {x0},{y1}"
    return (f'<g class="Door {kind} Beside"><polygon points="{points}"/>'
            f'<g class="Threshold"><polygon points="{points}"/></g></g>')


class GapAwareRelationTests(unittest.TestCase):
    """CubiCasa room polygons stop at wall faces, leaving a wall-thick gap."""

    def extract(self, body: str, width: int = 220):
        with tempfile.TemporaryDirectory() as directory:
            return extract_graph(
                SVGResult(svg_text=plan_svg(body, width), path=Path("synthetic.svg"), diagnostics={}),
                CUBIGRAPH_ROOT,
                Path(directory) / "relations.svg",
            )

    def rooms_with_wall(self, inner: str = "", wall_y1: float = 100) -> str:
        return space("LivingRoom", 0, 100) + space("Kitchen", 110, 210) + wall(100, 110, 0, wall_y1, inner)

    def test_rooms_separated_by_a_wall_are_adjacent(self):
        graph = self.extract(self.rooms_with_wall())
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 1)

    def test_door_leaf_in_the_wall_gives_door_connection(self):
        graph = self.extract(self.rooms_with_wall(door("Swing", 100, 110, 30, 70)))
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 2)

    def test_doorless_doorway_gives_open_connection(self):
        graph = self.extract(self.rooms_with_wall(door("None", 100, 110, 30, 70)))
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 3)
        self.assertEqual(graph.diagnostics["doorless_door_edges"], 1)

    def test_long_unwalled_gap_gives_open_connection(self):
        graph = self.extract(self.rooms_with_wall(wall_y1=20))
        self.assertEqual(graph.adjacency["LivingRoom_1"]["Kitchen_1"], 3)

    def test_short_wall_contact_is_not_a_relation(self):
        body = space("LivingRoom", 0, 100, 0, 100) + space("Kitchen", 110, 210, 70, 170) + wall(100, 110, 0, 170)
        graph = self.extract(body)
        self.assertNotIn("Kitchen_1", graph.adjacency["LivingRoom_1"])

    def test_gap_wider_than_a_wall_is_not_a_relation(self):
        body = space("LivingRoom", 0, 100) + space("Kitchen", 160, 260) + wall(100, 160)
        graph = self.extract(body, width=260)
        self.assertNotIn("Kitchen_1", graph.adjacency["LivingRoom_1"])

    def test_rooms_on_different_floors_are_never_related(self):
        body = (f'<g class="Floor">{space("LivingRoom", 0, 100)}</g>'
                f'<g class="Floor">{space("Kitchen", 110, 210)}</g>{wall(100, 110)}')
        graph = self.extract(body)
        self.assertNotIn("Kitchen_1", graph.adjacency["LivingRoom_1"])
        self.assertEqual(graph.diagnostics["room_levels"], {"LivingRoom_1": 1, "Kitchen_1": 2})
        self.assertEqual(graph.diagnostics["level_count"], 2)


if __name__ == "__main__":
    unittest.main()
