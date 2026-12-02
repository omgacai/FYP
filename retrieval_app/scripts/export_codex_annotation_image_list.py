#!/usr/bin/env python3
"""Export one assigned split from the frozen Codex topology manifest as one-line JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "internal_holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output.resolve()
    if output.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing list: {output}")
    manifest = json.loads(args.manifest.read_text())
    paths = [record["image_path"] for record in manifest["records"] if record["assigned_split"] == args.split]
    if not paths:
        raise ValueError(f"No records assigned to {args.split!r}.")
    if len(paths) != len(set(paths)):
        raise ValueError("Manifest has duplicate image paths.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(paths, separators=(",", ":")) + "\n")
    print(f"Wrote {len(paths)} {args.split} image paths to {output}")


if __name__ == "__main__":
    main()
