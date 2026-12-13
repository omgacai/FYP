from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from retrieval_app.scripts.build_qwen_graph_sft_dataset import canonical_graph, drop_sliver_rooms, main, quality_exclusion_reason
from retrieval_app.scripts.train_qwen_graph_lora import token_accuracy


def source_record(*, plan_id: str = "plan-a", split: str = "train", identity: str = "colorful/1") -> dict:
    return {
        "plan_id": plan_id, "source_identity": identity, "split": split,
        "image_path": "colorful/1/F1_scaled.png", "svg_path": "colorful/1/model.svg", "image_size": [200, 100],
        "rooms": [
            {"room_id": "bed", "category_name": "Bedroom", "bbox_xyxy": [100, 10, 180, 80]},
            {"room_id": "entry", "category_name": "Entry", "bbox_xyxy": [10, 20, 80, 90]},
        ],
        "silver_edges": [{"room_a": "bed", "room_b": "entry", "predicate": "connected_by_door"}],
        "provenance": {"graph_path": "derived/plan-a.json"},
    }


class BuildQwenGraphSftDatasetTest(unittest.TestCase):
    def test_canonical_graph_is_stably_relabelled_and_normalised(self):
        graph = canonical_graph(source_record())
        self.assertEqual([room["id"] for room in graph["rooms"]], ["R1", "R2"])
        self.assertEqual(graph["rooms"][0]["type"], "bedroom")
        self.assertEqual(graph["rooms"][0]["bbox"], [500.0, 100.0, 900.0, 800.0])
        self.assertEqual(graph["edges"], [{"source": "R1", "target": "R2", "type": "connected_by_door", "confidence": 1.0}])

    def test_codex_reviewed_edges_are_read(self):
        record = source_record()
        record["reviewed_edges"] = record.pop("silver_edges") + [
            {"room_a": "entry", "room_b": "bed", "predicate": "adjacent_to", "confidence": 0.9}]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            canonical_graph(record)
        record["reviewed_edges"] = [{"room_a": "bed", "room_b": "entry", "predicate": "adjacent_to", "confidence": 0.9}]
        self.assertEqual(canonical_graph(record)["edges"],
                         [{"source": "R1", "target": "R2", "type": "adjacent_to", "confidence": 1.0}])

    def test_two_edge_fields_are_rejected(self):
        record = source_record()
        record["reviewed_edges"] = []
        with self.assertRaisesRegex(ValueError, "more than one edge field"):
            canonical_graph(record)

    def test_builder_excludes_manual_identity_and_writes_split_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "canonical.jsonl"
            val = source_record(plan_id="plan-b", split="val", identity="high_quality/2")
            train = source_record(plan_id="plan-c", split="train", identity="colorful/3")
            corpus.write_text("\n".join(json.dumps(item) for item in [source_record(identity="colorful/1"), train, val]) + "\n", encoding="utf-8")
            exclusions = root / "exclude.json"
            exclusions.write_text(json.dumps([
                "/Users/example/Downloads/cubicasa5k/cubicasa5k/colorful/1/"
            ]), encoding="utf-8")
            output = root / "sft"
            import sys
            previous = sys.argv
            try:
                sys.argv = ["builder", "--canonical-corpus", str(corpus), "--exclude-identities", str(exclusions), "--output-dir", str(output)]
                main()
            finally:
                sys.argv = previous
            self.assertEqual(len((output / "train.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len((output / "val.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(len((output / "excluded.jsonl").read_text(encoding="utf-8").splitlines()), 1)

    def test_quality_filter_uses_strict_other_outdoor_threshold(self):
        weak = source_record()
        weak["rooms"] = [
            {"room_id": "other", "category_name": "Other", "bbox_xyxy": [0, 0, 50, 50]},
            {"room_id": "outdoor", "category_name": "Outdoor", "bbox_xyxy": [50, 0, 100, 50]},
            {"room_id": "bed", "category_name": "Bedroom", "bbox_xyxy": [0, 50, 100, 100]},
        ]
        self.assertIsNotNone(quality_exclusion_reason(weak, min_rooms=2, max_other_outdoor_fraction=0.5))
        self.assertIsNone(quality_exclusion_reason(weak, min_rooms=2, max_other_outdoor_fraction=0.7))

    def test_other_only_threshold_ignores_outdoor(self):
        record = source_record()
        record["rooms"] = [
            {"room_id": "other", "category_name": "Other", "bbox_xyxy": [0, 0, 50, 50]},
            {"room_id": "outdoor", "category_name": "Outdoor", "bbox_xyxy": [50, 0, 100, 50]},
            {"room_id": "bed", "category_name": "Bedroom", "bbox_xyxy": [0, 50, 100, 100]},
        ]
        self.assertIsNone(quality_exclusion_reason(record, min_rooms=1, max_other_outdoor_fraction=1.0, max_other_fraction=0.5))
        record["rooms"][1]["category_name"] = "Other"
        reason = quality_exclusion_reason(record, min_rooms=1, max_other_outdoor_fraction=1.0, max_other_fraction=0.5)
        self.assertTrue(reason.startswith("other_fraction_0.667"))

    def test_sliver_room_and_its_edges_are_removed_not_the_plan(self):
        record = source_record()
        record["rooms"].append({"room_id": "line", "category_name": "Other", "bbox_xyxy": [90, 10, 90.4, 80]})
        record["silver_edges"].append({"room_a": "line", "room_b": "bed", "predicate": "adjacent_to"})
        cleaned, removed, edges = drop_sliver_rooms(record, 5)
        self.assertEqual((removed, edges), (["line"], 1))
        self.assertEqual([room["room_id"] for room in cleaned["rooms"]], ["bed", "entry"])
        self.assertEqual(len(cleaned["silver_edges"]), 1)
        self.assertEqual(len(record["rooms"]), 3)  # input is not mutated
        self.assertEqual(len(canonical_graph(cleaned)["edges"]), 1)
        self.assertIs(drop_sliver_rooms(record, 0)[0], record)

    def test_duplicate_boxes_flagged_only_on_same_storey(self):
        record = source_record()
        record["rooms"][1]["bbox_xyxy"] = [100, 10, 180, 79]
        reason = quality_exclusion_reason(record, min_rooms=1, max_other_outdoor_fraction=1.0, max_box_iou=0.95)
        self.assertTrue(reason.startswith("overlapping_boxes_bed_entry"))
        record["rooms"][0]["level"], record["rooms"][1]["level"] = 1, 2
        self.assertIsNone(quality_exclusion_reason(record, min_rooms=1, max_other_outdoor_fraction=1.0, max_box_iou=0.95))

    def test_token_accuracy_ignores_prompt_labels(self):
        metrics = token_accuracy(([[2, 7, 0]], [[-100, 2, 7]]))
        self.assertEqual(metrics, {"token_accuracy": 1.0})


if __name__ == "__main__":
    unittest.main()
