"""Tests for training-time augmentation (retrieval_app/vlm_graph/augment.py)."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from retrieval_app.vlm_graph.augment import (AugmentationError, allocate, expand_rows, renumber_graph, target_text,
                                             validate_spec)

try:
    import albumentations  # noqa: F401
    from PIL import Image, ImageDraw
    HAVE_ALBUMENTATIONS = True
except ImportError:  # pragma: no cover
    HAVE_ALBUMENTATIONS = False

GRAPH = {
    "canvas": {"width": 1000, "height": 1000},
    "rooms": [
        {"id": "R1", "type": "bedroom", "bbox": [0.0, 0.0, 400.0, 500.0], "centroid": [200.0, 250.0]},
        {"id": "R2", "type": "kitchen", "bbox": [400.0, 0.0, 1000.0, 500.0], "centroid": [700.0, 250.0]},
        {"id": "R3", "type": "bathroom", "bbox": [0.0, 500.0, 1000.0, 1000.0], "centroid": [500.0, 750.0]},
    ],
    "edges": [
        {"source": "R1", "target": "R2", "type": "connected_by_door", "confidence": 1.0},
        {"source": "R1", "target": "R3", "type": "adjacent_to", "confidence": 1.0},
        {"source": "R2", "target": "R3", "type": "open_connected", "confidence": 1.0},
    ],
}


def spec(**overrides):
    base = {"repeats": 4, "seed": 1, "transforms": [{"name": "HorizontalFlip", "percent": 50},
                                                    {"name": "ToGray", "percent": 50}]}
    return {**base, **overrides}


class SpecTest(unittest.TestCase):
    def test_valid_spec(self):
        validate_spec(spec())
        validate_spec(spec(repeats=1.5))

    def test_rejects_bad_specs(self):
        bad = [
            spec(transforms=[{"name": "HorizontalFlip", "percent": 60}, {"name": "ToGray", "percent": 30}]),  # 90%
            {**{k: v for k, v in spec().items() if k != "repeats"}},                       # no size
            spec(target_rows=100),                                                          # both sizes
            spec(repeats=0.5),
            spec(transforms=[{"name": "HorizontalFlip", "percent": 50}, {"name": "HorizontalFlip", "percent": 50}]),
            spec(transforms=[{"name": "HorizontalFlip", "percent": 100, "prob": 1}]),     # typo key
            spec(extra=1),
        ]
        for item in bad:
            with self.assertRaises(AugmentationError, msg=item):
                validate_spec(item)

    def test_allocate_is_exact(self):
        self.assertEqual(allocate(10, [50, 30, 20]), [5, 3, 2])
        self.assertEqual(sum(allocate(7, [100 / 3] * 3)), 7)

    def test_expand_rows_sizes_and_shares(self):
        rows = [{"plan_id": f"p{i}", "sample_id": f"p{i}"} for i in range(10)]
        out, summary = expand_rows(rows, spec())
        self.assertEqual(len(out), 40)
        self.assertEqual(out[:10], rows)  # originals kept once, unchanged
        self.assertTrue(all(row["augmentation"] for row in out[10:]))
        self.assertEqual(summary["per_transform"], {"HorizontalFlip": 15, "ToGray": 15})
        per_plan = {}
        for row in out[10:]:
            per_plan[row["plan_id"]] = per_plan.get(row["plan_id"], 0) + 1
        self.assertEqual(set(per_plan.values()), {3})  # copies spread evenly over plans
        out2, summary2 = expand_rows(rows, {**{k: v for k, v in spec().items() if k != "repeats"}, "target_rows": 13})
        self.assertEqual((len(out2), summary2["augmented_rows"]), (13, 3))
        self.assertEqual(expand_rows(rows, spec())[0], out)  # same seed, same rows
        with self.assertRaises(AugmentationError):
            expand_rows(rows, {**{k: v for k, v in spec().items() if k != "repeats"}, "target_rows": 5})


class RenumberTest(unittest.TestCase):
    def test_identity_matches_builder_output(self):
        self.assertEqual(target_text(renumber_graph(GRAPH["rooms"], GRAPH["edges"])), target_text(GRAPH))

    def test_flipped_boxes_are_renumbered_in_reading_order(self):
        flipped = [{**room, "bbox": [1000 - room["bbox"][2], room["bbox"][1], 1000 - room["bbox"][0], room["bbox"][3]]}
                   for room in GRAPH["rooms"]]
        graph = renumber_graph(flipped, GRAPH["edges"])
        self.assertEqual([(r["id"], r["type"]) for r in graph["rooms"]],
                         [("R1", "kitchen"), ("R2", "bedroom"), ("R3", "bathroom")])
        self.assertEqual({(e["source"], e["target"], e["type"]) for e in graph["edges"]},
                         {("R1", "R2", "connected_by_door"), ("R2", "R3", "adjacent_to"), ("R1", "R3", "open_connected")})

    def test_real_codex_targets_round_trip(self):
        path = Path(__file__).resolve().parents[2] / "dataset/codex_train_annotations/qwen_graph_sft_adjacency_v1/train.jsonl"
        if not path.is_file():
            self.skipTest("Codex SFT data not present")
        for line in path.read_text().splitlines():
            text = json.loads(line)["messages"][2]["content"]
            graph = json.loads(text)
            self.assertEqual(target_text(renumber_graph(graph["rooms"], graph["edges"])), text)


@unittest.skipUnless(HAVE_ALBUMENTATIONS, "albumentations not installed")
class AlbumentationsTest(unittest.TestCase):
    def test_rejects_inexact_and_unknown_transforms(self):
        from retrieval_app.vlm_graph.augment import build_transforms
        for name, params in [("RandomCrop", {"height": 10, "width": 10}), ("Rotate", {}), ("Affine", {}), ("NotATransform", {})]:
            with self.assertRaises(AugmentationError, msg=name):
                build_transforms(spec(transforms=[{"name": name, "percent": 100, "params": params}]))
        with self.assertRaises(AugmentationError):
            build_transforms(spec(transforms=[{"name": "ToGray", "percent": 100, "params": {"p": 0.5}}]))
        with self.assertRaises(AugmentationError):
            build_transforms(spec(transforms=[{"name": "GaussianBlur", "percent": 100, "params": {"no_such": 1}}]))

    def test_geometric_transforms_move_boxes_with_pixels(self):
        from retrieval_app.vlm_graph.augment import apply, build_transforms
        names = ["HorizontalFlip", "VerticalFlip", "RandomRotate90", "Transpose", "D4"]
        transforms = build_transforms(spec(transforms=[{"name": n, "percent": 20} for n in names]))
        width, height = 300, 200
        for name, transform in transforms.items():
            for room in GRAPH["rooms"]:
                x0, y0, x1, y1 = room["bbox"]
                image = Image.new("RGB", (width, height))
                ImageDraw.Draw(image).rectangle([x0 * width / 1000, y0 * height / 1000,
                                                 x1 * width / 1000 - 1, y1 * height / 1000 - 1], fill="white")
                out, graph = apply(transform, image, {"rooms": [room], "edges": []})
                mask = [[out.getpixel((x, y))[0] > 127 for x in range(out.width)] for y in range(out.height)]
                xs = [x for row in mask for x, on in enumerate(row) if on]
                ys = [y for y, row in enumerate(mask) if any(row)]
                pixels = [min(xs) * 1000 / out.width, min(ys) * 1000 / out.height,
                          (max(xs) + 1) * 1000 / out.width, (max(ys) + 1) * 1000 / out.height]
                for got, want in zip(pixels, graph["rooms"][0]["bbox"]):
                    self.assertAlmostEqual(got, want, delta=1e-6, msg=f"{name} {room['id']}")

    def test_pixel_transform_keeps_graph(self):
        from retrieval_app.vlm_graph.augment import apply, build_transforms
        transform = build_transforms(spec(transforms=[{"name": "ToGray", "percent": 100}]))["ToGray"]
        image, graph = apply(transform, Image.new("RGB", (50, 40), (200, 30, 30)), GRAPH)
        self.assertEqual(target_text(graph), target_text(GRAPH))
        red, green, blue = image.getpixel((5, 5))
        self.assertEqual(red, green)

    def test_collator_uses_augmented_image_and_target(self):
        from retrieval_app.scripts.train_qwen_graph_lora import RasterSftCollator
        from retrieval_app.vlm_graph.augment import build_transforms

        seen = {}

        def process_vision_info(messages):
            seen["image"] = messages[-1]["content"][0]["image"]
            return [seen["image"]], None

        class Tokens(dict):
            __getattr__ = dict.__getitem__

        class Processor:
            tokenizer = types.SimpleNamespace(pad_token_id=0, eos_token_id=0)

            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                if not add_generation_prompt:
                    seen["assistant"] = messages[-1]["content"]
                return "x" * (3 if add_generation_prompt else 5)

            def __call__(self, text, images, videos, return_tensors):
                import torch
                length = len(text[0])
                return Tokens(input_ids=torch.ones(1, length, dtype=torch.long),
                              attention_mask=torch.ones(1, length, dtype=torch.long))

        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        sys.modules.setdefault("qwen_vl_utils", types.ModuleType("qwen_vl_utils")).process_vision_info = process_vision_info
        with tempfile.TemporaryDirectory() as tmp:
            Image.new("RGB", (100, 80), "white").save(Path(tmp) / "plan.png")
            record = {"plan_id": "p", "sample_id": "p#aug1-HorizontalFlip", "image_path": "plan.png",
                      "augmentation": "HorizontalFlip",
                      "messages": [{"role": "system", "content": "s"},
                                   {"role": "user", "content": [{"type": "image", "image": "plan.png"},
                                                                {"type": "text", "text": "t"}]},
                                   {"role": "assistant", "content": target_text(GRAPH)}]}
            collator = RasterSftCollator(processor=Processor(), corpus_root=Path(tmp),
                                         augmenters=build_transforms(spec(transforms=[{"name": "HorizontalFlip", "percent": 100}])))
            collator([record])
            self.assertIsInstance(seen["image"], Image.Image)
            self.assertEqual(json.loads(seen["assistant"])["rooms"][0]["type"], "kitchen")
            plain = {k: v for k, v in record.items() if k != "augmentation"}
            collator([plain])
            self.assertEqual(seen["image"], str(Path(tmp) / "plan.png"))
            self.assertEqual(seen["assistant"], target_text(GRAPH))


class ConfigTest(unittest.TestCase):
    def test_config_loader_reads_and_checks_augmentation(self):
        from retrieval_app.scripts.training_config import ConfigError, load_experiment_config
        root = Path(__file__).resolve().parents[2] / "configs/graph_lora"
        loaded = load_experiment_config(root / "2026-12-18_r2-s2-codex-replay-aug.toml")
        self.assertEqual(loaded["augmentation"]["repeats"], 4)
        self.assertNotIn("augmentation", loaded["defaults"])
        self.assertIsNone(load_experiment_config(root / "2026-12-18_r1-s2-codex-replay.toml")["augmentation"])
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "2026-12-18_bad-aug.toml"
            bad.write_text('[experiment]\nname = "bad-aug"\ndate = 2026-12-18\ndescription = "x"\n'
                           '[augmentation]\nrepeats = 2\n[[augmentation.transforms]]\nname = "HorizontalFlip"\npercent = 90\n')
            with self.assertRaises(ConfigError):
                load_experiment_config(bad)


if __name__ == "__main__":
    unittest.main()
