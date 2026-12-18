#!/usr/bin/env python3
"""Plot training curves and graph-F1 scores from fetched cluster results (laptop).

    scripts/fetch_cluster_results.sh                 # copy logs from the cluster
    python -m retrieval_app.scripts.plot_runs        # write cluster_results/plots/

Writes, into ``--out``:

- ``<run>_curves.png`` for every training run: loss and token accuracy against
  optimizer step, train (every step, plus a smoothed line) and validation
  (each evaluation), with epoch boundaries marked.
- ``graph_f1.png`` and ``graph_f1.csv``: typed room F1 and edge F1 from every
  ``graph_eval/<model>-<set>/metrics.json``, grouped by model and coloured by
  evaluation set (manual20 = test, codexval, cubicasaval). The CSV holds every
  number shown, plus per-edge-type F1.

The test set (Manual20) is never evaluated during training, by design: it is
only scored afterwards with ``evaluate_graph_f1``, which is what ``graph_f1``
shows.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

# Reference categorical palette (validated: first three slots pass all-pairs CVD
# and normal-vision checks on white). Text never uses series colours.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
EVAL_SETS = {"manual20": "Manual20 (test)", "codexval": "Codex val", "cubicasaval": "CubiCasa val"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def ema(values: list[float]) -> list[float]:
    """Exponential smoothing that scales with run length, so short runs do not lag."""
    weight = min(0.9, max(0.0, 1 - 10 / max(len(values), 1)))
    out, current = [], None
    for value in values:
        current = value if current is None else weight * current + (1 - weight) * value
        out.append(current)
    return out


def style_axes(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def run_curves(run_dir: Path, out: Path) -> Path | None:
    import matplotlib.pyplot as plt

    logs = read_jsonl(run_dir / "train_log.jsonl")
    train = [row for row in logs if "loss" in row]
    evals = [row for row in logs if "eval_loss" in row] or read_jsonl(run_dir / "epoch_metrics.jsonl")
    if not train:
        return None
    # A resumed run logs the steps after the checkpoint again; keep the latest value per step.
    by_step = {row["step"]: row for row in train}
    train = [by_step[step] for step in sorted(by_step)]
    evals = [{row["step"]: row for row in evals}[step] for step in sorted({row["step"] for row in evals})]
    steps = [row["step"] for row in train]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE)
    panels = (("loss", "eval_loss", "Loss"), ("train_token_accuracy", "eval_token_accuracy", "Token accuracy"))
    for ax, (train_key, eval_key, title) in zip(axes, panels):
        style_axes(ax)
        values = [row.get(train_key) for row in train]
        points = [(s, v) for s, v in zip(steps, values) if isinstance(v, (int, float)) and math.isfinite(v)]
        if points:
            xs, ys = zip(*points)
            ax.plot(xs, ys, color=SERIES[0], linewidth=1, alpha=0.3, solid_capstyle="round")
            ax.plot(xs, ema(list(ys)), color=SERIES[0], linewidth=2, solid_capstyle="round", label="train (smoothed)")
        eval_points = [(row["step"], row[eval_key]) for row in evals if isinstance(row.get(eval_key), (int, float))]
        if eval_points:
            xs, ys = zip(*eval_points)
            ax.plot(xs, ys, color=SERIES[1], linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label="validation")
            ax.annotate(f"{ys[-1]:.4f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        epochs = [row for row in evals if isinstance(row.get("epoch"), (int, float)) and float(row["epoch"]).is_integer()]
        for row in epochs if len(epochs) <= 10 else []:
            ax.axvline(row["step"], color=GRID, linewidth=1, zorder=0)
            ax.text(row["step"], 1.0, f" epoch {int(row['epoch'])}", transform=ax.get_xaxis_transform(),
                    fontsize=8, color=INK_2, va="top")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("optimizer step", fontsize=9, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    fig.suptitle(run_dir.name, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / f"{run_dir.name}_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def graph_scores(eval_root: Path) -> list[dict[str, Any]]:
    rows = []
    for metrics_path in sorted(eval_root.glob("*/metrics.json")):
        name = metrics_path.parent.name
        model, _, eval_set = name.rpartition("-")
        if eval_set not in EVAL_SETS or not model:
            model, eval_set = name, "other"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        micro = metrics["micro"]
        rows.append({
            "model": model, "eval_set": eval_set, "plans": metrics["plans"],
            "room_f1": micro["room"]["f1"], "edge_f1": micro["edge"]["f1"], "topology_f1": micro["topology"]["f1"],
            "adjacent_to_f1": micro["adjacent_to"]["f1"], "connected_by_door_f1": micro["connected_by_door"]["f1"],
            "open_connected_f1": micro["open_connected"]["f1"], "parse_rate": metrics["parse_rate"],
            "truncated": metrics.get("truncated_outputs", 0),
        })
    return rows


def plot_graph_scores(rows: list[dict[str, Any]], out: Path) -> Path:
    import matplotlib.pyplot as plt

    with (out / "graph_f1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Zero-shot first (the floor), then runs in name order; drop the date prefix from labels.
    models = sorted(dict.fromkeys(row["model"] for row in rows), key=lambda m: ("zeroshot" not in m, m))
    labels = [m.split("_", 1)[1] if m[:4].isdigit() and "_" in m else m for m in models]
    sets = [key for key in EVAL_SETS if any(row["eval_set"] == key for row in rows)]
    lookup = {(row["model"], row["eval_set"]): row for row in rows}
    width = min(0.7 / max(len(sets), 1), 0.22)
    fig, axes = plt.subplots(1, 2, figsize=(max(8, 2.6 * len(models)), 4.2), facecolor=SURFACE, sharey=True)
    for ax, (key, title) in zip(axes, (("room_f1", "Room F1 (typed)"), ("edge_f1", "Edge F1 (typed)"))):
        style_axes(ax)
        for index, eval_set in enumerate(sets):
            xs, ys = [], []
            for position, model in enumerate(models):
                row = lookup.get((model, eval_set))
                if row:
                    xs.append(position + (index - (len(sets) - 1) / 2) * width)
                    ys.append(row[key])
            bars = ax.bar(xs, ys, width=width * 0.9, color=SERIES[index % len(SERIES)],
                          edgecolor=SURFACE, linewidth=2, label=EVAL_SETS[eval_set])
            for bar, value in zip(bars, ys):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(labels, fontsize=9, color=INK)
        ax.set_ylim(0, 1.08)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncol=len(sets), labelcolor=INK)
    fig.suptitle("Graph F1 by model and evaluation set", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out / "graph_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=repo / "cluster_results",
                        help="Folder holding qwen_graph_lora/ and graph_eval/ (from fetch_cluster_results.sh)")
    parser.add_argument("--runs", nargs="*", help="Only these run names (default: all)")
    parser.add_argument("--out", type=Path, help="Default: <root>/plots")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")

    root = args.root.expanduser()
    out = (args.out or root / "plots").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    run_root = root / "qwen_graph_lora"
    for run_dir in sorted(run_root.iterdir()) if run_root.is_dir() else []:
        if run_dir.is_dir() and (not args.runs or run_dir.name in args.runs):
            path = run_curves(run_dir, out)
            if path:
                written.append(path)
    rows = graph_scores(root / "graph_eval") if (root / "graph_eval").is_dir() else []
    if args.runs:
        rows = [row for row in rows if any(row["model"].startswith(run) or run.startswith(row["model"]) for run in args.runs)]
    if rows:
        written.append(plot_graph_scores(rows, out))
        written.append(out / "graph_f1.csv")
    if not written:
        print(f"nothing to plot under {root}; run scripts/fetch_cluster_results.sh first")
        return
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
