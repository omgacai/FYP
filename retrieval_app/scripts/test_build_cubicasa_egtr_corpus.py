from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from retrieval_app.scripts.build_cubicasa_egtr_corpus import source_rooms


REPO_ROOT = Path(__file__).resolve().parents[2]
CUBIGRAPH_ROOT = REPO_ROOT / "third_party" / "CubiGraph5K"


def space(kind: str, x0: int, x1: int) -> str:
    return f'<g class="Space {kind}"><polygon points="{x0},0 {x1},0 {x1},100 {x0},100"/></g>'


class SourceRoomLevelTests(unittest.TestCase):
    def rooms(self, body: str):
        with tempfile.TemporaryDirectory() as directory:
            svg_path = Path(directory) / "model.svg"
            svg_path.write_text(f'<svg width="400" height="100">{body}</svg>', encoding="utf-8")
            rooms, _ = source_rooms(svg_path, (400, 100), CUBIGRAPH_ROOT, svg_coordinate_size=(400, 100))
            return rooms

    def test_rooms_record_their_svg_floor_level(self):
        rooms = self.rooms(f'<g class="Floor">{space("Bedroom", 0, 100)}{space("Bath", 100, 200)}</g>'
                           f'<g class="Floor">{space("Kitchen", 220, 400)}</g>')
        self.assertEqual([(room["category_name"], room["level"]) for room in rooms],
                         [("Bedroom", 1), ("Bath", 1), ("Kitchen", 2)])

    def test_plan_without_floor_groups_is_level_one(self):
        rooms = self.rooms(space("LivingRoom", 0, 100))
        self.assertEqual(rooms[0]["level"], 1)


if __name__ == "__main__":
    unittest.main()
