#!/usr/bin/env python3
"""Free-generation graph evaluation: room / edge precision, recall and F1.

Unlike ``eval_token_accuracy`` (teacher-forced), this lets the model write the
whole graph and compares it with the reference graph instance by instance.

Two ways to run it:

1. Generate and score (GPU node). Base model alone = zero-shot baseline::

       python -m retrieval_app.scripts.evaluate_graph_f1 \
           --references ~/data/qwen_graph_sft/full_v1/val.jsonl \
           --corpus-root ~/data/cubicasa5k \
           --adapter-dir ~/outputs/qwen_graph_lora/<run>/adapter \
           --output-dir ~/outputs/graph_eval/<run>-val

2. Score saved predictions only (no GPU, works on a laptop)::

       python -m retrieval_app.scripts.evaluate_graph_f1 \
           --references val.jsonl --predictions predictions.jsonl --output-dir out/

``--references`` is SFT JSONL (rows with ``target_graph``), canonical corpus
JSONL (rows with ``rooms[].bbox_xyxy`` and ``silver_edges``/``reviewed_edges``),
or the Manual20 ``annotations/`` directory of ``*.graph.json`` gold files (its
images are read from ``../images/<plan_id>.png`` unless ``--images-dir`` is given).
``--predictions`` rows need ``plan_id`` and ``raw_output`` (text) or ``graph`` (object).

Outputs in ``--output-dir``: ``predictions.jsonl`` (when generating),
``per_plan.jsonl`` and ``metrics.json``. Re-running with ``--resume`` skips plans
already in ``predictions.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval_app.vlm_graph.graph_metrics import aggregate, lenient_graph, parse_prediction, score_plan


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manual_graph(annotation: dict[str, Any]) -> dict[str, Any]:
    """Manual20 gold graph (0-1 coordinates, CubiCasa type names) -> SFT target format."""
    from retrieval_app.scripts.build_qwen_graph_sft_dataset import TYPE_MAP

    rooms = []
    for node in annotation["nodes"]:
        x0, y0, x1, y1 = (float(value) * 1000 for value in node["bbox_xyxy"])
        rooms.append({"id": node["id"], "type": TYPE_MAP[node["type"]], "bbox": [x0, y0, x1, y1]})
    edges = [{"source": edge["a"], "target": edge["b"], "type": edge["relation"]} for edge in annotation["edges"]]
    return {"rooms": rooms, "edges": edges}


def load_references(path: Path, images_dir: Path | None) -> list[dict[str, Any]]:
    """SFT/canonical JSONL, or a directory of Manual20 ``*.graph.json`` gold files."""
    if path.is_file():
        return read_jsonl(path)
    files = sorted(path.glob("*.graph.json"))
    if not files:
        raise FileNotFoundError(f"{path}: not a JSONL file and has no *.graph.json annotations")
    images = images_dir or path.parent / "images"
    rows = []
    for file in files:
        annotation = json.loads(file.read_text(encoding="utf-8"))
        rows.append({"plan_id": annotation["plan_id"], "image_path": str((images / f"{annotation['plan_id']}.png").resolve()),
                     "target_graph": manual_graph(annotation),
                     "provenance": {"label_tier": "manual_gold", "source_identity": annotation.get("source_dir")}})
    return rows


def reference_graph(row: dict[str, Any]) -> dict[str, Any]:
    if isinstance(row.get("target_graph"), dict):
        return row["target_graph"]
    from retrieval_app.scripts.build_qwen_graph_sft_dataset import canonical_graph
    return canonical_graph(row)


def strict_valid(raw_output: str) -> bool:
    try:
        from retrieval_app.vlm_graph.schema import extract_json, validate_graph
        validate_graph(extract_json(raw_output), require_spatial=True)
        return True
    except Exception:  # noqa: BLE001 - any failure means "not strictly valid"
        return False


def prediction_graph(row: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str], bool]:
    if isinstance(row.get("raw_output"), str):
        graph, problems = parse_prediction(row["raw_output"])
        return graph, problems, strict_valid(row["raw_output"])
    if isinstance(row.get("graph"), dict):
        graph, problems = lenient_graph(row["graph"])
        return graph, problems, not problems
    return None, ["prediction row has neither raw_output nor graph"], False


def prompt_messages(row: dict[str, Any], corpus_root: Path) -> list[dict[str, Any]]:
    """System + user turns: the SFT row's own prompt, or the standard graph prompt."""
    from retrieval_app.scripts.build_qwen_graph_sft_dataset import system_prompt
    from retrieval_app.scripts.train_qwen_graph_lora import resolve_image

    messages = row.get("messages")
    if isinstance(messages, list) and messages and messages[-1].get("role") == "assistant":
        messages = messages[:-1]
    if not messages:
        messages = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": [
                {"type": "image", "image": row["image_path"]},
                {"type": "text", "text": "Parse this floorplan image into the required spatial room graph JSON."},
            ]},
        ]
    image = str(resolve_image(row, corpus_root))
    user = messages[-1]
    content = [{**item, "image": image} if item.get("type") == "image" else item for item in user["content"]]
    return [*messages[:-1], {**user, "content": content}]


class Generator:
    def __init__(self, model_name: str | None, adapter_dir: Path | None, max_pixels: int, max_new_tokens: int):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("Generation needs a CUDA GPU node; use --predictions to score saved outputs.")
        if adapter_dir is not None:
            from peft import PeftConfig, PeftModel
            if not (adapter_dir / "adapter_config.json").is_file():
                raise FileNotFoundError(f"No adapter_config.json in {adapter_dir}")
            model_name = model_name or PeftConfig.from_pretrained(str(adapter_dir)).base_model_name_or_path
        processor_source = str(adapter_dir) if adapter_dir and (adapter_dir / "preprocessor_config.json").is_file() else model_name
        self.processor = AutoProcessor.from_pretrained(processor_source, max_pixels=max_pixels)
        self.processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda")
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self.model = model.eval()
        self.max_new_tokens = max_new_tokens
        self.model_name = model_name

    def __call__(self, messages: list[dict[str, Any]]) -> tuple[str, int]:
        import torch
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info(messages)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, videos=videos or None, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        new_tokens = output[0, inputs.input_ids.shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True), int(new_tokens.shape[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--references", type=Path, required=True,
                        help="SFT val.jsonl, canonical corpus JSONL, or a Manual20 annotations/ directory")
    parser.add_argument("--images-dir", type=Path, help="Manual20 images (default: <annotations>/../images)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="Score this file instead of generating")
    parser.add_argument("--corpus-root", type=Path, help="Root for relative image paths (generation only)")
    parser.add_argument("--adapter-dir", type=Path, help="LoRA adapter or checkpoint dir; omit for zero-shot")
    parser.add_argument("--model", help="Base model; defaults to the adapter's base model")
    parser.add_argument("--max-pixels", type=int, default=501_760)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--min-iou", type=float, default=0.5, help="Box IoU needed to match a predicted room")
    parser.add_argument("--limit", type=int, help="Only the first N reference plans")
    parser.add_argument("--resume", action="store_true", help="Reuse an existing output dir and skip finished plans")
    args = parser.parse_args()
    if not 0 < args.min_iou <= 1:
        parser.error("--min-iou must be in (0, 1]")

    references = load_references(args.references.expanduser(), args.images_dir.expanduser() if args.images_dir else None)
    if args.limit:
        references = references[: args.limit]
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and not args.resume:
        parser.error(f"{output_dir} exists; pass --resume to continue it or choose a new directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.predictions:
        predictions = {row["plan_id"]: row for row in read_jsonl(args.predictions.expanduser())}
    else:
        corpus_root = (args.corpus_root or Path(".")).expanduser().resolve()
        adapter_dir = args.adapter_dir.expanduser().resolve() if args.adapter_dir else None
        if adapter_dir is None and args.model is None:
            args.model = "Qwen/Qwen3-VL-8B-Instruct"
        predictions_path = output_dir / "predictions.jsonl"
        predictions = {row["plan_id"]: row for row in read_jsonl(predictions_path)} if predictions_path.exists() else {}
        todo = [row for row in references if row["plan_id"] not in predictions]
        print(f"[eval] {len(references)} plans, {len(predictions)} already done, {len(todo)} to generate", flush=True)
        generate = Generator(args.model, adapter_dir, args.max_pixels, args.max_new_tokens)
        (output_dir / "eval_config.json").write_text(json.dumps({
            "references": str(args.references.expanduser().resolve()), "references_count": len(references), "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "model": generate.model_name, "max_pixels": args.max_pixels, "max_new_tokens": args.max_new_tokens,
            "min_iou": args.min_iou, "decoding": "greedy",
        }, indent=2) + "\n", encoding="utf-8")
        running: list[dict[str, Any]] = []
        with predictions_path.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(todo, start=1):
                started = time.time()
                raw_output, n_tokens = generate(prompt_messages(row, corpus_root))
                record = {"plan_id": row["plan_id"], "raw_output": raw_output, "new_tokens": n_tokens,
                          "hit_max_new_tokens": n_tokens >= args.max_new_tokens}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                predictions[row["plan_id"]] = record
                graph, _, _ = prediction_graph(record)
                plan = score_plan(graph, reference_graph(row), args.min_iou)
                running.append(plan)
                summary = aggregate(running)["micro"]
                print(f"[gen {index:>4}/{len(todo)}] {row['plan_id']:<28} room_f1 {plan['room_f1']:.3f} "
                      f"edge_f1 {plan['edge_f1']:.3f} | running room_f1 {summary['room']['f1']:.3f} "
                      f"edge_f1 {summary['edge']['f1']:.3f} | {n_tokens} tok {time.time() - started:.1f}s", flush=True)

    per_plan: list[dict[str, Any]] = []
    missing = 0
    for row in references:
        prediction = predictions.get(row["plan_id"])
        if prediction is None:
            missing += 1
            prediction = {"plan_id": row["plan_id"], "raw_output": ""}
        graph, problems, valid = prediction_graph(prediction)
        plan = score_plan(graph, reference_graph(row), args.min_iou)
        plan.update({"plan_id": row["plan_id"], "strict_valid": valid, "problems": problems[:20],
                     "hit_max_new_tokens": prediction.get("hit_max_new_tokens", False)})
        per_plan.append(plan)
    summary = aggregate(per_plan)
    summary.update({"min_iou": args.min_iou, "missing_predictions": missing,
                    "truncated_outputs": sum(plan["hit_max_new_tokens"] for plan in per_plan)})
    with (output_dir / "per_plan.jsonl").open("w", encoding="utf-8") as handle:
        for plan in per_plan:
            handle.write(json.dumps(plan) + "\n")
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    micro = summary["micro"]
    print(f"\n== {summary['plans']} plans | parse {summary['parse_rate']:.3f} | strict valid {summary['strict_valid_rate']:.3f}"
          f" | missing {missing} | truncated {summary['truncated_outputs']}")
    print(f"{'metric':<20}{'P':>8}{'R':>8}{'F1':>8}")
    for group, values in micro.items():
        print(f"{group:<20}{values['precision']:>8.3f}{values['recall']:>8.3f}{values['f1']:>8.3f}")
    print(f"room type accuracy (matched rooms): {summary['room_type_accuracy_on_matched']:.3f}")
    print(f"wrote {output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
