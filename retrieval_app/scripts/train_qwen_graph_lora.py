#!/usr/bin/env python3
"""LoRA SFT trainer for raster and graph-conditioned Qwen floor-plan tasks.

The graph and QA dataset builders both emit image-plus-chat records. Source SVG
and CubiGraph data may be labels only or explicit serialized prompt context,
depending on the dataset's input-condition provenance.

Preferred use is one TOML file per experiment (see configs/README.md):

    python -m retrieval_app.scripts.train_qwen_graph_lora \
        --config configs/graph_lora/2026-12-07_graph-lora-baseline.toml

Command-line flags override values in the file. ``--dry-run`` prints the
resolved settings and exits without importing torch, so it is safe on a login
node.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from retrieval_app.scripts.training_config import DEFAULTS, ConfigError, load_experiment_config


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: no SFT records")
    return rows


def resolve_image(record: dict[str, Any], corpus_root: Path) -> Path:
    value = record.get("image_path")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{record.get('plan_id')}: missing image_path")
    path = Path(value).expanduser()
    path = path if path.is_absolute() else corpus_root / path
    if not path.is_file():
        raise FileNotFoundError(f"{record.get('plan_id')}: missing image {path}")
    return path


def preprocess_logits_for_metrics(logits: Any, _labels: Any) -> Any:
    """Keep only token IDs so validation metrics do not gather vocabulary logits."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def token_accuracy(eval_prediction: Any) -> dict[str, float]:
    """Teacher-forced target-token accuracy, ignoring the image/prompt tokens."""
    import numpy as np

    predictions, labels = (np.asarray(value) for value in eval_prediction)
    # Causal-LM logits at position t predict the token at t + 1.
    predictions, labels = predictions[:, :-1], labels[:, 1:]
    mask = labels != -100
    if not np.any(mask):
        return {"token_accuracy": 0.0}
    return {"token_accuracy": float(np.mean(predictions[mask] == labels[mask]))}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def list_checkpoints(output_dir: Path) -> list[Path]:
    """``checkpoint-N`` directories that finished saving, oldest first."""
    if not output_dir.is_dir():
        return []
    found = [path for path in output_dir.glob("checkpoint-*")
             if path.is_dir() and checkpoint_step(path) >= 0 and (path / "trainer_state.json").is_file()]
    return sorted(found, key=checkpoint_step)


def resolve_resume(value: str, output_dir: Path) -> Path:
    """Turn ``latest`` or a path into a checkpoint directory the Trainer can resume."""
    if value == "latest":
        checkpoints = list_checkpoints(output_dir)
        if not checkpoints:
            raise FileNotFoundError(f"--resume-from latest: no complete checkpoint-* under {output_dir}")
        return checkpoints[-1]
    path = Path(value).expanduser().resolve()
    if not (path / "trainer_state.json").is_file():
        raise FileNotFoundError(
            f"--resume-from {path}: not a Trainer checkpoint (no trainer_state.json). "
            "Point at a checkpoint-N directory, not the final adapter/ (use [model].init_adapter for that).")
    return path


def run_logger(output_dir: Path, *, use_tensorboard: bool = True) -> Any:
    """Print one readable line per logging step and record checkpoints.

    Every line goes to stdout (the Slurm .out file) and to ``<run>/train.log``,
    so ``tail -f <run>/train.log`` works without knowing the job ID. Raw values
    go to ``train_log.jsonl``; every saved checkpoint to ``checkpoints.jsonl``.
    """
    from transformers import TrainerCallback

    writer = None
    if use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))
        except ImportError:
            writer = None
    log_file = (output_dir / "train.log").open("a", encoding="utf-8")

    def emit(line: str) -> None:
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    class RunLogger(TrainerCallback):
        last_train: dict[str, float] = {}
        last_eval: dict[str, float] = {}
        start_time = 0.0
        start_step = 0

        def on_train_begin(self, args, state, _control, **_kwargs):
            self.start_time, self.start_step = time.time(), state.global_step
            total_epochs = getattr(state, "num_train_epochs", None) or args.num_train_epochs
            emit(f"[start] {utc_now()} step {state.global_step}/{state.max_steps} "
                 f"({total_epochs:g} epochs) run dir {output_dir}")

        def on_log(self, _args, state, _control, logs=None, **_kwargs):
            numeric = {key: float(value) for key, value in (logs or {}).items()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)}
            if not numeric:
                return
            if writer is not None:
                for key, value in numeric.items():
                    writer.add_scalar(key, value, state.global_step)
            append_jsonl(output_dir / "train_log.jsonl", {"time": utc_now(), "step": state.global_step, **numeric})
            total_epochs = getattr(state, "num_train_epochs", None) or _args.num_train_epochs
            head = (f"step {state.global_step:>6}/{state.max_steps} | "
                    f"epoch {numeric.get('epoch', state.epoch or 0):.3f}/{total_epochs:g}")
            if "loss" in numeric:
                self.last_train = numeric
                done = state.global_step - self.start_step
                per_step = (time.time() - self.start_time) / done if done > 0 else 0.0
                eta = per_step * (state.max_steps - state.global_step)
                acc = numeric.get("train_token_accuracy")
                emit(f"[train] {head} | loss {numeric['loss']:.4f} | "
                     f"acc {'n/a' if acc is None else format(acc, '.4f')} | "
                     f"lr {numeric.get('learning_rate', 0):.2e} | grad_norm {numeric.get('grad_norm', float('nan')):.3f} | "
                     f"{per_step:.1f}s/step | eta {datetime.timedelta(seconds=int(eta))}")
            elif "eval_loss" in numeric:
                self.last_eval = numeric
                emit(f"[eval ] {head} | eval_loss {numeric['eval_loss']:.4f} | "
                     f"eval_acc {numeric.get('eval_token_accuracy', float('nan')):.4f}")
                append_jsonl(output_dir / "epoch_metrics.jsonl",
                             {"epoch": state.epoch, "step": state.global_step, **numeric})
            elif "train_runtime" in numeric:
                emit(f"[done ] {head} | train_loss {numeric.get('train_loss', float('nan')):.4f} | "
                     f"runtime {datetime.timedelta(seconds=int(numeric['train_runtime']))}")

        def on_save(self, args, state, _control, **_kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            record = {
                "time": utc_now(), "step": state.global_step, "epoch": state.epoch, "path": str(path),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "train_loss": self.last_train.get("loss"), "train_token_accuracy": self.last_train.get("train_token_accuracy"),
                "eval_loss": self.last_eval.get("eval_loss"), "eval_token_accuracy": self.last_eval.get("eval_token_accuracy"),
                "best_checkpoint_so_far": state.best_model_checkpoint,
            }
            append_jsonl(output_dir / "checkpoints.jsonl", record)
            emit(f"[save ] step {state.global_step} -> {path}  (best so far: {state.best_model_checkpoint})")

        def on_train_end(self, *_args, **_kwargs):
            if writer is not None:
                writer.flush()
                writer.close()
            log_file.flush()

    return RunLogger()


def make_training_arguments(cls: Any, **kwargs: Any) -> Any:
    """Build ``TrainingArguments`` on both transformers 4.x and 5.x.

    transformers 5 removed ``warmup_ratio``; its ``warmup_steps`` takes a float
    below 1 as a fraction of total steps instead. Any other argument the
    installed version does not accept fails here with a readable message rather
    than deep inside ``__init__``.
    """
    import inspect

    accepted = set(inspect.signature(cls.__init__).parameters)
    ratio = kwargs.pop("warmup_ratio", 0.0) or 0.0
    if ratio:
        if "warmup_ratio" in accepted:
            kwargs["warmup_ratio"] = ratio
        elif ratio < 1:
            kwargs["warmup_steps"] = float(ratio)
        else:
            raise ValueError(f"warmup_ratio must be below 1, got {ratio}")
    unknown = sorted(set(kwargs) - accepted)
    if unknown:
        import transformers
        raise TypeError(f"transformers {transformers.__version__} TrainingArguments does not accept {unknown}")
    return cls(**kwargs)


def accuracy_trainer_class() -> Any:
    """A Trainer that also reports teacher-forced token accuracy on training batches.

    Correct/total target tokens are summed over every micro-batch between two
    log lines, so the number matches the logged loss window.
    """
    import torch
    from transformers import Trainer

    class AccuracyTrainer(Trainer):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            self._correct = 0
            self._total = 0

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
            if model.training and "labels" in inputs and getattr(outputs, "logits", None) is not None:
                with torch.no_grad():
                    predictions = outputs.logits[:, :-1].argmax(dim=-1)
                    labels = inputs["labels"][:, 1:].to(predictions.device)
                    mask = labels != -100
                    self._correct += int((predictions[mask] == labels[mask]).sum())
                    self._total += int(mask.sum())
            return (loss, outputs) if return_outputs else loss

        def log(self, logs: dict[str, float], *args: Any, **kwargs: Any) -> None:
            if "loss" in logs and self._total:
                logs["train_token_accuracy"] = self._correct / self._total
                self._correct = self._total = 0
            super().log(logs, *args, **kwargs)

    return AccuracyTrainer

@dataclass
class RasterSftCollator:
    processor: Any
    corpus_root: Path
    # {transform name: albumentations.Compose}; rows carrying "augmentation"
    # get that transform applied to the image and the target graph.
    augmenters: dict[str, Any] | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate one or more image/chat records with right padding.

        Qwen vision tensors are variable length because input images have
        different aspect ratios. Token sequences are padded; vision patches are
        concatenated, while ``image_grid_thw`` retains each image boundary.
        """
        import torch
        from qwen_vl_utils import process_vision_info

        rows: list[dict[str, Any]] = []
        for record in features:
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) != 3 or messages[-1].get("role") != "assistant":
                raise ValueError(f"{record.get('plan_id')}: expected system/user/assistant messages")
            assistant = messages[-1].get("content")
            if not isinstance(assistant, str):
                raise ValueError(f"{record.get('plan_id')}: assistant target must be text")
            image_messages = [*messages[:-1]]
            user_content = list(image_messages[-1]["content"])
            image_indices = [index for index, item in enumerate(user_content) if item.get("type") == "image"]
            if image_indices:
                image_path = resolve_image(record, self.corpus_root)
                image_value: Any = str(image_path)
                name = record.get("augmentation")
                if name:
                    from PIL import Image
                    from retrieval_app.vlm_graph.augment import apply, target_text
                    if not self.augmenters or name not in self.augmenters:
                        raise ValueError(f"{record.get('sample_id')}: no augmenter configured for {name!r}")
                    with Image.open(image_path) as image:
                        image_value, graph = apply(self.augmenters[name], image, json.loads(assistant))
                    assistant = target_text(graph)
                for index in image_indices:
                    user_content[index] = {**user_content[index], "image": image_value}
            image_messages[-1] = {**image_messages[-1], "content": user_content}
            image_inputs, video_inputs = process_vision_info(image_messages)
            prompt_text = self.processor.apply_chat_template(image_messages, tokenize=False, add_generation_prompt=True)
            full_messages = [*image_messages, {"role": "assistant", "content": assistant}]
            full_text = self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
            prompt_inputs = self.processor(text=[prompt_text], images=image_inputs or None, videos=video_inputs or None, return_tensors="pt")
            full_inputs = self.processor(text=[full_text], images=image_inputs or None, videos=video_inputs or None, return_tensors="pt")
            labels = full_inputs.input_ids.clone()
            labels[:, :prompt_inputs.input_ids.shape[1]] = -100
            full_inputs["labels"] = labels
            rows.append(full_inputs)

        max_length = max(row["input_ids"].shape[1] for row in rows)
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.processor.tokenizer.eos_token_id
        batch: dict[str, Any] = {}
        # transformers 5.x processors also return mm_token_type_ids (image/text
        # token kinds); 4.57.x processors and models do not use it.
        token_keys = ["input_ids", "attention_mask", "labels"]
        if all("mm_token_type_ids" in row for row in rows):
            token_keys.insert(2, "mm_token_type_ids")
        for key in token_keys:
            padded = []
            for row in rows:
                value = row[key]
                pad_width = max_length - value.shape[1]
                if pad_width:
                    fill = -100 if key == "labels" else (0 if key in {"attention_mask", "mm_token_type_ids"} else pad_token_id)
                    value = torch.nn.functional.pad(value, (0, pad_width), value=fill)
                padded.append(value)
            batch[key] = torch.cat(padded, dim=0)
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            values = [row[key] for row in rows if key in row]
            if values:
                batch[key] = torch.cat(values, dim=0)
        return batch


def git_commit() -> str | None:
    try:
        repo = Path(__file__).resolve().parents[2]
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        return None


def build_parser() -> argparse.ArgumentParser:
    """Flags default to ``None``; values come from DEFAULTS, then the TOML, then the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--config", type=Path, help="Experiment TOML (configs/<family>/YYYY-MM-DD_name.toml); flags override it")
    add("--dry-run", action="store_true", help="Print resolved settings and exit without loading torch")
    add("--resume-from", metavar="CHECKPOINT|latest",
        help="Continue training from a checkpoint-N directory (optimizer, scheduler, step and RNG restored). "
             "'latest' picks the newest checkpoint in this run's output directory.")
    add("--dataset-dir", type=Path, help="Directory with train.jsonl and val.jsonl")
    add("--corpus-root", type=Path, help="Root resolving relative image_path values")
    add("--output-dir", type=Path, help="Defaults to [output].root/<config file stem> with --config")
    add("--init-adapter", type=Path, help="Start from an existing LoRA adapter's weights (fresh optimizer and step 0)")
    add("--model")
    add("--task-name", help="Auditable label for this SFT run")
    add("--max-pixels", type=int)
    add("--lora-r", type=int)
    add("--lora-alpha", type=int)
    add("--lora-dropout", type=float)
    add("--lora-target-modules", nargs="+")
    add("--epochs", type=float)
    add("--max-steps", type=int, help="Positive value caps the run; -1 uses --epochs")
    add("--learning-rate", type=float)
    add("--lr-scheduler-type")
    add("--warmup-ratio", type=float)
    add("--weight-decay", type=float)
    add("--max-grad-norm", type=float)
    add("--optim")
    add("--per-device-train-batch-size", type=int)
    add("--per-device-eval-batch-size", type=int)
    add("--gradient-accumulation-steps", type=int)
    add("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
        help="Recompute activations during backward pass to reduce GPU memory use")
    add("--dataloader-num-workers", type=int)
    add("--seed", type=int)
    add("--eval-strategy", choices=("steps", "epoch"))
    add("--save-strategy", choices=("steps", "epoch"))
    add("--eval-steps", type=int)
    add("--save-steps", type=int)
    add("--save-total-limit", type=int, help="Checkpoints kept on disk (the best one is always kept)")
    add("--logging-steps", type=int, help="Print a [train] line every N optimizer steps")
    return parser


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    config_path = pre.parse_known_args()[0].config

    parser = build_parser()
    parser.set_defaults(**DEFAULTS)
    experiment = None
    if config_path:
        try:
            experiment = load_experiment_config(config_path)
        except (ConfigError, OSError) as error:
            parser.error(str(error))
        parser.set_defaults(**experiment["defaults"])
    args = parser.parse_args()
    if args.output_dir is None and experiment and experiment["output_root"]:
        args.output_dir = experiment["output_root"] / experiment["run_name"]
    missing = [flag for flag, value in (("--dataset-dir / [data].dataset_dir", args.dataset_dir),
                                        ("--corpus-root / [data].corpus_root", args.corpus_root),
                                        ("--output-dir / [output].root", args.output_dir)) if value is None]
    if missing:
        parser.error("missing required settings: " + ", ".join(missing))
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be positive or -1")
    positive = ("epochs", "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
                "eval_steps", "save_steps", "save_total_limit", "logging_steps")
    if any(getattr(args, name) <= 0 for name in positive):
        parser.error("these must be positive: " + ", ".join("--" + name.replace("_", "-") for name in positive))

    output_dir = args.output_dir.expanduser().resolve()
    resume_checkpoint: Path | None = None
    if args.resume_from:
        try:
            resume_checkpoint = resolve_resume(args.resume_from, output_dir)
        except FileNotFoundError as error:
            parser.error(str(error))
    resuming_in_place = resume_checkpoint is not None and resume_checkpoint.parent == output_dir
    if config_path and resuming_in_place and (output_dir / "config.toml").is_file():
        if (output_dir / "config.toml").read_bytes() != Path(config_path).read_bytes():
            parser.error(f"{config_path} differs from {output_dir / 'config.toml'} used when this run started. "
                         "Resume with the original config, or make a new config that sets "
                         "[model].init_adapter to the checkpoint.")

    experiment_record = None
    if experiment:
        experiment_record = {
            **experiment["experiment"], "run_name": experiment["run_name"],
            "config_path": str(Path(config_path).resolve()), "git_commit": git_commit(), "argv": sys.argv[1:],
        }
    augmentation_spec = experiment.get("augmentation") if experiment else None
    if args.dry_run:
        resolved = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
        checks = {
            "train.jsonl exists": (args.dataset_dir.expanduser() / "train.jsonl").is_file(),
            "val.jsonl exists": (args.dataset_dir.expanduser() / "val.jsonl").is_file(),
            "corpus_root exists": args.corpus_root.expanduser().is_dir(),
        }
        if augmentation_spec:
            from retrieval_app.vlm_graph.augment import AugmentationError, build_transforms, expand_rows
            try:
                build_transforms(augmentation_spec)
                train_file = args.dataset_dir.expanduser() / "train.jsonl"
                plans = sum(1 for line in train_file.open() if line.strip()) if train_file.is_file() else 0
                checks["augmentation"] = expand_rows([{"plan_id": i} for i in range(plans)], augmentation_spec)[1]
            except (AugmentationError, ImportError) as error:
                checks["augmentation"] = f"ERROR: {error}"
        if resume_checkpoint is None:
            checks["output_dir is fresh"] = not output_dir.exists()
        else:
            checks["resume checkpoint"] = str(resume_checkpoint)
            checks["resuming in the same run dir"] = resuming_in_place
            if not resuming_in_place:
                checks["output_dir is fresh"] = not output_dir.exists()
        print(json.dumps({"experiment": experiment_record, "output_dir": str(output_dir),
                          "existing_checkpoints": [str(path) for path in list_checkpoints(output_dir)],
                          "resolved_args": resolved, "checks": checks}, indent=2))
        return

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import peft
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoProcessor, PrinterCallback, Qwen3VLForConditionalGeneration, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("Run LoRA training on an allocated CUDA GPU node, not a login node.")
    dataset_dir, corpus_root = args.dataset_dir.expanduser().resolve(), args.corpus_root.expanduser().resolve()
    train_rows = read_jsonl(dataset_dir / "train.jsonl")
    val_rows = read_jsonl(dataset_dir / "val.jsonl")
    for record in [*train_rows, *val_rows]:
        messages = record.get("messages", [])
        user_content = messages[1].get("content", []) if isinstance(messages, list) and len(messages) > 1 else []
        if any(isinstance(item, dict) and item.get("type") == "image" for item in user_content):
            resolve_image(record, corpus_root)
    augmenters, augmentation_summary = None, None
    if augmentation_spec:
        from retrieval_app.vlm_graph.augment import build_transforms, expand_rows
        augmenters = build_transforms(augmentation_spec)
        train_rows, augmentation_summary = expand_rows(train_rows, augmentation_spec)
    output_dir.mkdir(parents=True, exist_ok=resuming_in_place)
    if augmentation_summary:
        import albumentations
        (output_dir / "augmentation.json").write_text(json.dumps(
            {**augmentation_summary, "albumentations": albumentations.__version__, "spec": augmentation_spec},
            indent=2) + "\n", encoding="utf-8")
        print(f"== augmentation {augmentation_summary['plans']} plans -> {augmentation_summary['rows']} training rows "
              f"{augmentation_summary['per_transform']}", flush=True)
    init_adapter = args.init_adapter.expanduser().resolve() if args.init_adapter else None
    if not resuming_in_place:
        if config_path:
            shutil.copyfile(config_path, output_dir / "config.toml")
        (output_dir / "run_config.json").write_text(json.dumps({
            "experiment": experiment_record, "output_dir": str(output_dir),
            "dataset_dir": str(dataset_dir), "corpus_root": str(corpus_root),
            "train_records": len(train_rows), "val_records": len(val_rows),
            "augmentation": augmentation_summary,
            "resolved_args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
            "init_adapter": str(init_adapter) if init_adapter else None,
            "resumed_from_other_run": str(resume_checkpoint) if resume_checkpoint else None,
            "tensorboard_dir": str(output_dir / "tensorboard"),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
        }, indent=2) + "\n", encoding="utf-8")
    append_jsonl(output_dir / "jobs.jsonl", {
        "event": "start", "time": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "git_commit": git_commit(),
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "argv": sys.argv[1:], "resume_from": str(resume_checkpoint) if resume_checkpoint else None,
    })
    print(f"== run dir      {output_dir}\n"
          f"== live log     tail -f {output_dir / 'train.log'}\n"
          f"== checkpoints  {output_dir}/checkpoint-<step>  (listed in checkpoints.jsonl)\n"
          f"== resuming     {resume_checkpoint or 'no (fresh run)'}", flush=True)

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "right"
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    if init_adapter:
        if not (init_adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--init-adapter must contain adapter_config.json: {init_adapter}")
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, bias="none", target_modules=list(args.lora_target_modules),
        )
        model = get_peft_model(model, lora)
    if args.gradient_checkpointing:
        # LoRA leaves input embeddings frozen; checkpointed layers still need
        # their inputs to carry gradients for adapter updates.
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    training_args = make_training_arguments(
        TrainingArguments, output_dir=str(output_dir), per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type, warmup_ratio=args.warmup_ratio, weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm, optim=args.optim,
        num_train_epochs=args.epochs, max_steps=args.max_steps, bf16=True, fp16=False,
        logging_steps=args.logging_steps, logging_first_step=True, disable_tqdm=True,
        eval_strategy=args.eval_strategy, eval_steps=args.eval_steps,
        save_strategy=args.save_strategy, save_steps=args.save_steps,
        save_total_limit=args.save_total_limit, load_best_model_at_end=True,
        metric_for_best_model="eval_token_accuracy", greater_is_better=True,
        report_to="none", remove_unused_columns=False, seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    collator = RasterSftCollator(processor=processor, corpus_root=corpus_root, augmenters=augmenters)
    trainer = accuracy_trainer_class()(
        model=model, args=training_args, train_dataset=train_rows, eval_dataset=val_rows,
        data_collator=collator, compute_metrics=token_accuracy,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[run_logger(output_dir)],
    )
    trainer.remove_callback(PrinterCallback)  # our RunLogger prints instead of raw dicts
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    (output_dir / "model_selection.json").write_text(json.dumps({
        "selection_split": "validation",
        "selection_metric": "eval_token_accuracy",
        "greater_is_better": True,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_token_accuracy": trainer.state.best_metric,
        "epoch_metrics_file": "epoch_metrics.jsonl",
        "note": "Teacher-forced target-token accuracy; this is not a free-generation or Manual20 evaluation metric.",
    }, indent=2) + "\n", encoding="utf-8")
    trainer.save_model(str(output_dir / "adapter"))
    processor.save_pretrained(str(output_dir / "adapter"))
    metrics = trainer.evaluate()
    (output_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    append_jsonl(output_dir / "jobs.jsonl", {
        "event": "end", "time": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "global_step": trainer.state.global_step, "best_checkpoint": trainer.state.best_model_checkpoint,
        "adapter": str(output_dir / "adapter"),
    })
    print(f"== finished: best checkpoint {trainer.state.best_model_checkpoint}; best adapter saved to {output_dir / 'adapter'}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
