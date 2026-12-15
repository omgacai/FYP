#!/usr/bin/env python3
"""List training runs and where their checkpoints are (no torch; safe on xlogin).

    python -m retrieval_app.scripts.list_runs                       # all runs
    python -m retrieval_app.scripts.list_runs --run 2026-12-07_graph-lora-baseline

Reads only files the trainer writes into each run directory: ``jobs.jsonl``
(one line per launch/finish), ``train_log.jsonl``, ``checkpoints.jsonl`` and the
``checkpoint-N`` folders that are still on disk (older ones are rotated away by
``save_total_limit``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval_app.scripts.train_qwen_graph_lora import list_checkpoints


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line being written right now
    return rows


def run_summary(run_dir: Path) -> dict[str, Any]:
    jobs = read_jsonl(run_dir / "jobs.jsonl")
    train_log = [row for row in read_jsonl(run_dir / "train_log.jsonl") if "loss" in row]
    saved = read_jsonl(run_dir / "checkpoints.jsonl")
    on_disk = list_checkpoints(run_dir)
    last_event = jobs[-1] if jobs else {}
    status = {"end": "finished", "start": "running or stopped"}.get(last_event.get("event"), "no jobs.jsonl")
    best = saved[-1].get("best_checkpoint_so_far") if saved else None
    selection = run_dir / "model_selection.json"
    if selection.is_file():
        best = json.loads(selection.read_text()).get("best_checkpoint") or best
    return {
        "run": run_dir.name, "status": status, "launches": sum(1 for job in jobs if job.get("event") == "start"),
        "last_job": last_event.get("slurm_job_id"), "last_time": last_event.get("time"),
        "last_step": train_log[-1]["step"] if train_log else None,
        "last_epoch": train_log[-1].get("epoch") if train_log else None,
        "last_loss": train_log[-1].get("loss") if train_log else None,
        "last_acc": train_log[-1].get("train_token_accuracy") if train_log else None,
        "checkpoints_on_disk": [str(path) for path in on_disk],
        "latest_checkpoint": str(on_disk[-1]) if on_disk else None,
        "best_checkpoint": best,
        "adapter": str(run_dir / "adapter") if (run_dir / "adapter" / "adapter_config.json").is_file() else None,
    }


def fmt(value: Any, spec: str = "") -> str:
    return "-" if value is None else format(value, spec)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("~/outputs/qwen_graph_lora"), help="[output].root of the configs")
    parser.add_argument("--run", help="Show one run in detail (directory name = config file stem)")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = parser.parse_args()
    root = args.root.expanduser()
    if args.run:
        print(json.dumps(run_summary(root / args.run), indent=2))
        return
    runs = [run_summary(path) for path in sorted(root.iterdir()) if path.is_dir()] if root.is_dir() else []
    if args.json:
        print(json.dumps(runs, indent=2))
        return
    if not runs:
        print(f"no runs under {root}")
        return
    print(f"{'run':<40}{'status':<20}{'step':>7}{'epoch':>7}{'loss':>8}{'acc':>7}  latest checkpoint")
    for run in runs:
        latest = Path(run["latest_checkpoint"]).name if run["latest_checkpoint"] else "-"
        print(f"{run['run']:<40}{run['status']:<20}{fmt(run['last_step']):>7}{fmt(run['last_epoch'], '.2f'):>7}"
              f"{fmt(run['last_loss'], '.4f'):>8}{fmt(run['last_acc'], '.3f'):>7}  {latest}")
    print(f"\nruns live in {root}/<run>; details: --run <name>")


if __name__ == "__main__":
    main()
