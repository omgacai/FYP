#!/usr/bin/env python3
"""Short entry point for the Qwen LoRA trainer.

    python train.py --config graph_lora/2026-12-07_graph-lora-baseline.toml
    python train.py --config graph_lora/2026-12-07_graph-lora-baseline.toml --resume-from latest
    python train.py --config graph_lora/2026-12-07_graph-lora-baseline.toml --dry-run

The config path may be given relative to ``configs/``. Every other flag is
passed to ``retrieval_app.scripts.train_qwen_graph_lora``; see ``--help``.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))


def resolve_config_arg(argv: list[str]) -> list[str]:
    """Rewrite ``--config X`` to ``configs/X`` when X is not a file but configs/X is."""
    argv = list(argv)
    for index, value in enumerate(argv):
        if value == "--config" and index + 1 < len(argv):
            position, path = index + 1, argv[index + 1]
        elif value.startswith("--config="):
            position, path = index, value.split("=", 1)[1]
        else:
            continue
        candidate = REPO_ROOT / "configs" / path
        if not Path(path).is_file() and candidate.is_file():
            argv[position] = str(candidate) if position == index + 1 else f"--config={candidate}"
    return argv


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *resolve_config_arg(sys.argv[1:])]
    from retrieval_app.scripts.train_qwen_graph_lora import main
    main()
