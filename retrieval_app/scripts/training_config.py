"""Load experiment TOML files for the Qwen LoRA trainer.

Each experiment lives in ``configs/<family>/<YYYY-MM-DD>_<experiment-name>.toml``.
The file stem is the run name, and it must match ``[experiment].date`` and
``[experiment].name`` so a config cannot be copied without being renamed.
Values in the file become argparse defaults; explicit command-line flags still
win, which keeps one-off overrides visible in the Slurm log.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - local Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

RUN_NAME_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<name>[a-z0-9][a-z0-9-]*)$")

# (section, key) -> argparse dest. Keys not listed here are rejected so a typo
# such as ``learning_rte`` fails loudly instead of silently using a default.
FIELD_MAP: dict[tuple[str, str], str] = {
    ("experiment", "task_name"): "task_name",
    ("data", "dataset_dir"): "dataset_dir",
    ("data", "corpus_root"): "corpus_root",
    ("model", "name"): "model",
    ("model", "max_pixels"): "max_pixels",
    ("model", "init_adapter"): "init_adapter",
    ("lora", "r"): "lora_r",
    ("lora", "alpha"): "lora_alpha",
    ("lora", "dropout"): "lora_dropout",
    ("lora", "target_modules"): "lora_target_modules",
    ("training", "epochs"): "epochs",
    ("training", "max_steps"): "max_steps",
    ("training", "learning_rate"): "learning_rate",
    ("training", "lr_scheduler_type"): "lr_scheduler_type",
    ("training", "warmup_ratio"): "warmup_ratio",
    ("training", "weight_decay"): "weight_decay",
    ("training", "max_grad_norm"): "max_grad_norm",
    ("training", "optim"): "optim",
    ("training", "per_device_train_batch_size"): "per_device_train_batch_size",
    ("training", "per_device_eval_batch_size"): "per_device_eval_batch_size",
    ("training", "gradient_accumulation_steps"): "gradient_accumulation_steps",
    ("training", "gradient_checkpointing"): "gradient_checkpointing",
    ("training", "dataloader_num_workers"): "dataloader_num_workers",
    ("training", "seed"): "seed",
    ("eval", "eval_strategy"): "eval_strategy",
    ("eval", "save_strategy"): "save_strategy",
    ("eval", "eval_steps"): "eval_steps",
    ("eval", "save_steps"): "save_steps",
    ("eval", "save_total_limit"): "save_total_limit",
    ("logging", "steps"): "logging_steps",
}
# The one place trainer defaults live. A config may omit any of these; older
# configs written before a key existed therefore keep their original behaviour.
DEFAULTS: dict[str, Any] = {
    "task_name": "graph_extraction",
    "model": "Qwen/Qwen3-VL-8B-Instruct",
    "max_pixels": 501_760,
    "init_adapter": None,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "epochs": 1.0,
    "max_steps": 20,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.0,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "gradient_checkpointing": False,
    "dataloader_num_workers": 0,
    "seed": 20261017,
    "eval_strategy": "steps",
    "save_strategy": "steps",
    "eval_steps": 5,
    "save_steps": 5,
    "save_total_limit": 2,
    "logging_steps": 1,
}
# Descriptive keys that are recorded but not passed to the trainer.
METADATA_KEYS = {("experiment", "name"), ("experiment", "date"), ("experiment", "description"),
                 ("experiment", "hypothesis"), ("experiment", "parent"), ("output", "root")}
PATH_DESTS = {"dataset_dir", "corpus_root", "init_adapter"}


class ConfigError(ValueError):
    pass


def expand_path(value: str) -> Path:
    """Expand ``~`` and ``$VARS`` so one config works on the laptop and the cluster."""
    import os
    return Path(os.path.expandvars(value)).expanduser()


def load_experiment_config(path: Path) -> dict[str, Any]:
    """Return ``{"run_name", "experiment", "output_root", "defaults", "raw"}`` for a config file."""
    path = Path(path)
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    match = RUN_NAME_RE.match(path.stem)
    if not match:
        raise ConfigError(f"Config file must be named YYYY-MM-DD_experiment-name.toml (lowercase, hyphens): {path.name}")

    experiment = raw.get("experiment", {})
    name, date = experiment.get("name"), experiment.get("date")
    if isinstance(date, dt.date):
        date = date.isoformat()
    if name != match["name"] or date != match["date"]:
        raise ConfigError(
            f"{path.name}: [experiment] date/name ({date!r}, {name!r}) must match the file name "
            f"({match['date']!r}, {match['name']!r})")
    if not experiment.get("description"):
        raise ConfigError(f"{path.name}: [experiment].description is required; say what this run tests")

    augmentation = raw.get("augmentation")
    if augmentation is not None:
        from retrieval_app.vlm_graph.augment import AugmentationError, validate_spec
        try:
            validate_spec(augmentation)
        except AugmentationError as error:
            raise ConfigError(f"{path.name}: {error}") from error

    defaults: dict[str, Any] = {}
    unknown: list[str] = []
    for section, values in raw.items():
        if section == "augmentation":
            continue
        if not isinstance(values, dict):
            unknown.append(section)
            continue
        for key, value in values.items():
            if (section, key) in METADATA_KEYS:
                continue
            dest = FIELD_MAP.get((section, key))
            if dest is None:
                unknown.append(f"{section}.{key}")
                continue
            if dest in PATH_DESTS:
                value = expand_path(value) if value else None
            defaults[dest] = value
    if unknown:
        allowed = sorted(f"{s}.{k}" for s, k in [*FIELD_MAP, *METADATA_KEYS]) + ["augmentation (table)"]
        raise ConfigError(f"{path.name}: unknown keys {unknown}. Allowed: {allowed}")

    output_root = raw.get("output", {}).get("root")
    return {
        "run_name": path.stem,
        "experiment": {**experiment, "date": date},
        "output_root": expand_path(output_root) if output_root else None,
        "defaults": defaults,
        "augmentation": augmentation,
        "raw": raw,
    }
