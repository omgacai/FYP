from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from retrieval_app.scripts.evaluate_graph_f1 import load_references, manual_graph


def sft_row(plan_id: str, identity: str, tier: str) -> dict:
    return {"plan_id": plan_id, "image_path": f"{identity}/x.png", "messages": [],
            "target_graph": {"rooms": [{"id": "R1", "type": "bedroom", "bbox": [0, 0, 10, 10]}],
                             "edges": [{"source": "R1", "target": "R1", "type": "adjacent_to"}]},
            "provenance": {"source_identity": identity, "label_tier": tier}}


def write_dataset(path: Path, train: list, val: list) -> None:
    path.mkdir(parents=True)
    for name, rows in (("train", train), ("val", val)):
        (path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (path / "dataset_manifest.json").write_text("{}")


def run(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True)


class Round1DataToolsTest(unittest.TestCase):
    def test_cubicasa_split_follows_codex_split(self):
        from retrieval_app.scripts.test_build_qwen_graph_sft_dataset import source_record

        rows = [
            source_record(plan_id="a", split="val", identity="high_quality/10"),    # Codex train -> train
            source_record(plan_id="b", split="train", identity="high_quality/11"),  # Codex validation -> val
            source_record(plan_id="c", split="train", identity="high_quality/12"),  # Codex holdout -> out
            source_record(plan_id="d", split="train", identity="colorful/1"),       # not Codex -> unchanged
            source_record(plan_id="e", split="val", identity="colorful/2"),
            source_record(plan_id="f", split="train", identity="colorful/3"),       # Manual20 -> out
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "canonical.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (tmp / "manual.json").write_text(json.dumps(["colorful/3"]))
            (tmp / "codex.json").write_text(json.dumps({"records": [
                {"source_dir": "high_quality/10", "assigned_split": "train"},
                {"source_dir": "/high_quality/11/", "assigned_split": "validation"},
                {"source_dir": "high_quality/12", "assigned_split": "internal_holdout"}]}))
            result = run("retrieval_app.scripts.build_qwen_graph_sft_dataset", "--canonical-corpus", str(tmp / "canonical.jsonl"),
                         "--exclude-identities", str(tmp / "manual.json"), "--codex-manifest", str(tmp / "codex.json"),
                         "--output-dir", str(tmp / "out"))
            self.assertEqual(result.returncode, 0, result.stderr)
            split = {}
            for name in ("train", "val"):
                for line in (tmp / "out" / f"{name}.jsonl").read_text().splitlines():
                    split[json.loads(line)["plan_id"]] = name
            self.assertEqual(split, {"a": "train", "b": "val", "d": "train", "e": "val"})
            excluded = {json.loads(line)["plan_id"]: json.loads(line)["reason"]
                        for line in (tmp / "out" / "excluded.jsonl").read_text().splitlines()}
            self.assertEqual(excluded, {"c": "codex_internal_holdout_test", "f": "explicit_training_exclusion"})

    def test_replay_never_uses_codex_plans_by_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stage1 = [sft_row(f"cubicasa-{i}", f"colorful/{i}", "cubigraph") for i in range(20)]
            stage1.append(sft_row("cubicasa-x", "high_quality/11", "cubigraph"))  # same plan as a Codex val row
            write_dataset(tmp / "s1", stage1, [])
            write_dataset(tmp / "s2", [sft_row(f"{i}_hq", f"high_quality/{i}", "codex_silver") for i in range(1, 7)],
                          [sft_row("11_hq", "high_quality/11", "codex_silver")])
            result = run("retrieval_app.scripts.mix_graph_sft_replay", "--stage1", str(tmp / "s1"),
                         "--stage2", str(tmp / "s2"), "--output", str(tmp / "mix"), "--replay-fraction", "0.25")
            self.assertEqual(result.returncode, 0, result.stderr)
            train = [json.loads(line) for line in (tmp / "mix" / "train.jsonl").read_text().splitlines()]
            self.assertEqual(len(train), 8)  # 6 Codex + 2 replay = 25%
            self.assertNotIn("high_quality/11", {r["provenance"]["source_identity"] for r in train})

    def test_manual_gold_converts_to_canvas_and_sft_types(self):
        graph = manual_graph({"nodes": [{"id": "a", "type": "Bath", "bbox_xyxy": [0.1, 0.2, 0.3, 0.4]},
                                         {"id": "b", "type": "LivingRoom", "bbox_xyxy": [0.3, 0.2, 0.6, 0.4]}],
                              "edges": [{"a": "a", "b": "b", "relation": "connected_by_door"}]})
        self.assertEqual(graph["rooms"][0]["type"], "bathroom")
        self.assertEqual([round(v) for v in graph["rooms"][0]["bbox"]], [100, 200, 300, 400])
        self.assertEqual(graph["edges"], [{"source": "a", "target": "b", "type": "connected_by_door"}])

    def test_real_manual20_scores_perfectly_against_itself(self):
        annotations = Path(__file__).resolve().parents[2] / "dataset/manually_labelled/annotations"
        if not annotations.is_dir():
            self.skipTest("Manual20 annotations are not on this machine")
        references = load_references(annotations, None)
        self.assertEqual(len(references), 20)
        with tempfile.TemporaryDirectory() as tmp:
            predictions = Path(tmp) / "pred.jsonl"
            predictions.write_text("".join(json.dumps({"plan_id": r["plan_id"], "graph": r["target_graph"]}) + "\n"
                                           for r in references))
            result = run("retrieval_app.scripts.evaluate_graph_f1", "--references", str(annotations),
                         "--predictions", str(predictions), "--output-dir", str(Path(tmp) / "out"))
            self.assertEqual(result.returncode, 0, result.stderr)
            metrics = json.loads((Path(tmp) / "out" / "metrics.json").read_text())
            self.assertEqual(metrics["micro"]["edge"]["f1"], 1.0)
            self.assertEqual(metrics["counts"]["edge_tp"], 357)


if __name__ == "__main__":
    unittest.main()
