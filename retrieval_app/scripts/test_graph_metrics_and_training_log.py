from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from retrieval_app.vlm_graph.graph_metrics import aggregate, graph_reward, parse_prediction, score_plan

REFERENCE = {
    "rooms": [
        {"id": "R1", "type": "bedroom", "bbox": [0, 0, 100, 100]},
        {"id": "R2", "type": "corridor", "bbox": [100, 0, 200, 100]},
        {"id": "R3", "type": "kitchen", "bbox": [200, 0, 300, 100]},
    ],
    "edges": [
        {"source": "R1", "target": "R2", "type": "connected_by_door"},
        {"source": "R2", "target": "R3", "type": "open_connected"},
    ],
}


class GraphMetricsTest(unittest.TestCase):
    def test_perfect_prediction_with_other_ids_and_order(self):
        prediction = {
            "rooms": [{"id": "a", "type": "kitchen", "bbox": [201, 1, 299, 99]},
                      {"id": "b", "type": "bedroom", "bbox": [0, 0, 100, 100]},
                      {"id": "c", "type": "corridor", "bbox": [100, 0, 200, 100]}],
            "edges": [{"source": "c", "target": "b", "type": "connected_by_door"},
                      {"source": "a", "target": "c", "type": "open_connected"}],
        }
        plan = score_plan(parse_prediction(json.dumps(prediction))[0], REFERENCE)
        self.assertEqual((plan["room_f1"], plan["edge_f1"], plan["topology_f1"]), (1.0, 1.0, 1.0))

    def test_wrong_type_and_wrong_predicate(self):
        prediction = {
            "rooms": [{"id": "a", "type": "living_room", "bbox": [0, 0, 100, 100]},
                      {"id": "b", "type": "corridor", "bbox": [100, 0, 200, 100]}],
            "edges": [{"source": "a", "target": "b", "type": "adjacent_to"}],
        }
        plan = score_plan(parse_prediction(json.dumps(prediction))[0], REFERENCE)
        counts = plan["counts"]
        self.assertEqual((counts["room_detection_tp"], counts["room_tp"]), (2, 1))
        self.assertEqual((counts["edge_tp"], counts["edge_fp"], counts["edge_fn"]), (0, 1, 2))
        self.assertEqual(counts["topology_tp"], 1)  # right pair, wrong predicate

    def test_unmatched_room_edges_are_false_positives(self):
        prediction = {
            "rooms": [{"id": "a", "type": "bedroom", "bbox": [0, 0, 100, 100]},
                      {"id": "ghost", "type": "corridor", "bbox": [500, 500, 600, 600]}],
            "edges": [{"source": "a", "target": "ghost", "type": "connected_by_door"}],
        }
        plan = score_plan(parse_prediction(json.dumps(prediction))[0], REFERENCE)
        self.assertEqual(plan["counts"]["edge_fp"], 1)
        self.assertEqual(plan["counts"]["room_detection_fp"], 1)

    def test_unparseable_output_counts_everything_missed(self):
        graph, problems = parse_prediction('{"rooms": [{"id": "R1", "type": "bed')
        self.assertIsNone(graph)
        self.assertTrue(problems)
        plan = score_plan(graph, REFERENCE)
        self.assertEqual((plan["counts"]["room_fn"], plan["counts"]["edge_fn"]), (3, 2))
        self.assertEqual(aggregate([plan])["parse_rate"], 0.0)

    def test_bad_edges_are_dropped_not_fatal(self):
        text = '```json\n{"rooms":[{"id":"x","type":"bedroom","bbox":[0,0,100,100]}],' \
               '"edges":[{"source":"x","target":"nope","type":"adjacent_to"}]}\n```'
        graph, problems = parse_prediction(text)
        self.assertEqual((len(graph["rooms"]), len(graph["edges"]), len(problems)), (1, 0, 1))

    def test_reward_is_ordered(self):
        perfect = json.dumps(REFERENCE)
        self.assertAlmostEqual(graph_reward(perfect, REFERENCE), 1.0)
        self.assertEqual(graph_reward("no json", REFERENCE), 0.0)
        self.assertGreater(graph_reward(json.dumps({**REFERENCE, "edges": []}), REFERENCE), 0.0)


class TrainingArgumentsCompatTest(unittest.TestCase):
    def test_warmup_ratio_translated_when_removed(self):
        from retrieval_app.scripts.train_qwen_graph_lora import make_training_arguments

        class V5Args:  # transformers 5: no warmup_ratio, float warmup_steps
            def __init__(self, output_dir, warmup_steps=0, learning_rate=1e-4):
                self.kwargs = {"output_dir": output_dir, "warmup_steps": warmup_steps}

        class V4Args:
            def __init__(self, output_dir, warmup_ratio=0.0, warmup_steps=0):
                self.kwargs = {"output_dir": output_dir, "warmup_ratio": warmup_ratio}

        self.assertEqual(make_training_arguments(V5Args, output_dir="o", warmup_ratio=0.03).kwargs["warmup_steps"], 0.03)
        self.assertEqual(make_training_arguments(V5Args, output_dir="o", warmup_ratio=0.0).kwargs["warmup_steps"], 0)
        self.assertEqual(make_training_arguments(V4Args, output_dir="o", warmup_ratio=0.03).kwargs["warmup_ratio"], 0.03)
        with self.assertRaisesRegex(TypeError, "does not accept"):
            make_training_arguments(V5Args, output_dir="o", not_a_real_arg=1)


try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "needs torch and transformers")
class TrainingLogAndResumeTest(unittest.TestCase):
    """Runs the real Trainer hooks on a tiny random GPT-2 on CPU."""

    def run_trainer(self, output_dir: Path, max_steps: int, resume: str | None = None):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel, PrinterCallback, TrainingArguments

        from retrieval_app.scripts.train_qwen_graph_lora import (
            accuracy_trainer_class, preprocess_logits_for_metrics, resolve_resume, run_logger, token_accuracy)

        torch.manual_seed(0)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=2))
        rows = [{"input_ids": torch.arange(8) % 32} for _ in range(8)]

        def collate(features):
            ids = torch.stack([feature["input_ids"] for feature in features])
            labels = ids.clone()
            labels[:, :3] = -100  # prompt tokens
            return {"input_ids": ids, "labels": labels}

        args = TrainingArguments(
            output_dir=str(output_dir), per_device_train_batch_size=2, gradient_accumulation_steps=2,
            max_steps=max_steps, logging_steps=1, logging_first_step=True, disable_tqdm=True,
            eval_strategy="steps", eval_steps=2, save_strategy="steps", save_steps=2, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_token_accuracy",
            report_to="none", use_cpu=True, remove_unused_columns=False, learning_rate=1e-2)
        output_dir.mkdir(parents=True, exist_ok=True)
        trainer = accuracy_trainer_class()(
            model=model, args=args, train_dataset=rows, eval_dataset=rows[:2], data_collator=collate,
            compute_metrics=token_accuracy, preprocess_logits_for_metrics=preprocess_logits_for_metrics,
            callbacks=[run_logger(output_dir, use_tensorboard=False)])
        trainer.remove_callback(PrinterCallback)
        checkpoint = resolve_resume(resume, output_dir) if resume else None
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        return trainer

    def test_lines_checkpoints_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            self.run_trainer(run, max_steps=4)
            lines = (run / "train.log").read_text().splitlines()
            train_lines = [line for line in lines if line.startswith("[train]")]
            self.assertEqual(len(train_lines), 4)
            self.assertRegex(train_lines[0], r"step +1/4 \| epoch [\d.]+/\d+ \| loss [\d.]+ \| acc 0\.\d{4} \| lr ")
            self.assertTrue(any(line.startswith("[eval ]") and "eval_acc" in line for line in lines))
            saved = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in saved], [2, 4])
            self.assertTrue(all(Path(row["path"]).name == f"checkpoint-{row['step']}" for row in saved))

            trainer = self.run_trainer(run, max_steps=6, resume="latest")
            self.assertEqual(trainer.state.global_step, 6)
            resumed = [line for line in (run / "train.log").read_text().splitlines() if line.startswith("[train]")]
            self.assertIn("step      5/6", resumed[4])


if __name__ == "__main__":
    unittest.main()
