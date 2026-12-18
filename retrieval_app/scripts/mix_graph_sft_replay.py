#!/usr/bin/env python3
"""Stage-2 graph SFT set: Codex train rows plus a deterministic Stage-1 replay sample.

Replay keeps the CubiCasa skills from Stage 1 while the model adapts to Codex
labels. Validation stays Codex-only. Plans are matched by source identity
(``quality_folder/id``), because CubiCasa and Codex use different plan_id
schemes; any CubiCasa row whose plan is in the Codex sample is never replayed.

    python -m retrieval_app.scripts.mix_graph_sft_replay \
        --stage1 ~/data/qwen_graph_sft/cubicasa_round1 \
        --stage2 ~/data/qwen_graph_sft/codex_adjacency_v1 \
        --output ~/data/qwen_graph_sft/codex_adjacency_v1_replay25 --replay-fraction 0.25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def identity(row: dict[str, Any]) -> str:
    value = (row.get("provenance") or {}).get("source_identity")
    if not isinstance(value, str) or not value:
        raise ValueError(f"{row.get('plan_id')}: missing provenance.source_identity")
    return value.strip("/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage1", type=Path, required=True, help="Stage-1 (CubiCasa) graph SFT dataset dir")
    parser.add_argument("--stage2", type=Path, required=True, help="Stage-2 (Codex) graph SFT dataset dir")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-fraction", type=float, default=0.25, help="Share of final train rows from Stage 1")
    parser.add_argument("--extra-excluded-identities", type=Path,
                        help="Optional exclusion JSON (e.g. round-1 exclusions) also kept out of replay")
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    if not 0 <= args.replay_fraction < 0.5:
        parser.error("--replay-fraction must be in [0, 0.5)")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"{output} exists; choose a new directory")
    stage1, stage2 = args.stage1.expanduser().resolve(), args.stage2.expanduser().resolve()
    s1_train = read_jsonl(stage1 / "train.jsonl")
    s2_train, s2_val = read_jsonl(stage2 / "train.jsonl"), read_jsonl(stage2 / "val.jsonl")
    s2_train_ids, s2_val_ids = {identity(r) for r in s2_train}, {identity(r) for r in s2_val}
    if s2_train_ids & s2_val_ids:
        raise ValueError("Stage-2 train and validation share plans")
    blocked = s2_train_ids | s2_val_ids
    if args.extra_excluded_identities:
        from retrieval_app.scripts.build_qwen_graph_sft_dataset import load_exclusions
        blocked |= load_exclusions(args.extra_excluded_identities)
    candidates = sorted((row for row in s1_train if identity(row) not in blocked), key=lambda r: r["plan_id"])
    target = round(len(s2_train) * args.replay_fraction / (1 - args.replay_fraction))
    if len(candidates) < target:
        raise ValueError(f"only {len(candidates)} eligible Stage-1 rows; need {target}")
    replay = random.Random(args.seed).sample(candidates, target)
    mixed = [*s2_train, *replay]
    random.Random(args.seed + 1).shuffle(mixed)
    if {identity(r) for r in mixed} & s2_val_ids:
        raise AssertionError("training rows overlap Codex validation plans")
    output.mkdir(parents=True)
    write_jsonl(output / "train.jsonl", mixed)
    write_jsonl(output / "val.jsonl", s2_val)
    manifest = {
        "schema_version": "qwen-graph-stage2-replay/1",
        "stage1_dataset": str(stage1),
        "stage1_manifest_sha256": hashlib.sha256((stage1 / "dataset_manifest.json").read_bytes()).hexdigest(),
        "stage2_dataset": str(stage2),
        "stage2_manifest_sha256": hashlib.sha256((stage2 / "dataset_manifest.json").read_bytes()).hexdigest(),
        "replay_fraction": args.replay_fraction, "seed": args.seed,
        "records": {"train": len(mixed), "val": len(s2_val), "stage2_train": len(s2_train), "stage1_replay": len(replay)},
        "label_tiers": {"train": dict(Counter(r["provenance"].get("label_tier") for r in mixed)),
                        "val": dict(Counter(r["provenance"].get("label_tier") for r in s2_val))},
        "edge_types": {"train": dict(Counter(e["type"] for r in mixed for e in r["target_graph"]["edges"])),
                       "val": dict(Counter(e["type"] for r in s2_val for e in r["target_graph"]["edges"]))},
        "validation_policy": "Codex-only; no training row shares a source identity with a validation plan.",
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
