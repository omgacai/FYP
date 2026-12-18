#!/usr/bin/env bash
# Resumable CubiCasa source-SVG/CubiGraph silver-label build for Qwen SFT.
# Run on a verified x86 GPU node because the existing shared Python environment
# is x86-only. This script does not use the GPU for preprocessing.
#SBATCH --job-name=data-graph-sft
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME}"
REPO_DIR="${REPO_DIR:-$PROJECT_DIR/FYP}"
VENV_DIR="${VENV_DIR:-$HOME/envs/qwen-a100-cu121}"
CUBICASA_ROOT="${CUBICASA_ROOT:-$PROJECT_DIR/data/cubicasa5k}"
CUBIGRAPH_REPO="${CUBIGRAPH_REPO:-$REPO_DIR/third_party/CubiGraph5K}"
# This user-owned, gitignored file may contain portable IDs or the older
# absolute local CubiCasa paths; the builders normalise either form.
EXCLUSIONS="${EXCLUSIONS:-$PROJECT_DIR/data/cubicasa5k/manual20_exclusion_manifest.json}"
DERIVED_ROOT="${DERIVED_ROOT:-$PROJECT_DIR/data/cubicasa5k/derived_full_v2_gapaware}"
SFT_OUT="${SFT_OUT:-$PROJECT_DIR/data/qwen_graph_sft/full_v2_gapaware_filtered}"
SFT_MIN_ROOMS="${SFT_MIN_ROOMS:-1}"
SFT_MAX_OTHER_OUTDOOR_FRACTION="${SFT_MAX_OTHER_OUTDOOR_FRACTION:-1.0}"
# Drop plans with > 50% Other rooms or two near-duplicate same-storey boxes.
# Sliver rooms (box side < 5 on the 0-1000 canvas) are removed, not the plan.
SFT_MAX_OTHER_FRACTION="${SFT_MAX_OTHER_FRACTION:-0.5}"
SFT_MIN_BOX_SIDE="${SFT_MIN_BOX_SIDE:-5}"
SFT_MAX_BOX_IOU="${SFT_MAX_BOX_IOU:-0.95}"
# Optional: Codex selection manifest. Plans in the Codex sample follow its split
# (train -> train, validation -> val, internal_holdout -> kept out as test).
CODEX_MANIFEST="${CODEX_MANIFEST:-}"

SOURCE_MANIFEST="$DERIVED_ROOT/source_manifest.jsonl"
ENRICHED_MANIFEST="$DERIVED_ROOT/cubigraph_manifest.jsonl"
GRAPH_DIR="$DERIVED_ROOT/cubigraph"
CANONICAL_CORPUS="$DERIVED_ROOT/canonical.jsonl"

[[ "$(uname -m)" == "x86_64" ]] || { echo "Qwen environment requires x86_64" >&2; exit 2; }
[[ -f "$VENV_DIR/.ready" ]] || { echo "Missing ready marker: $VENV_DIR/.ready" >&2; exit 2; }
[[ -d "$CUBICASA_ROOT" ]] || { echo "Missing CubiCasa root: $CUBICASA_ROOT" >&2; exit 2; }
[[ -d "$CUBIGRAPH_REPO" ]] || { echo "Missing CubiGraph repository: $CUBIGRAPH_REPO" >&2; exit 2; }
[[ -f "$EXCLUSIONS" ]] || { echo "Missing Manual20 exclusions: $EXCLUSIONS" >&2; exit 2; }
[[ -z "$CODEX_MANIFEST" || -f "$CODEX_MANIFEST" ]] || { echo "Missing Codex manifest: $CODEX_MANIFEST" >&2; exit 2; }

mkdir -p "$REPO_DIR/slurm/logs" "$DERIVED_ROOT"
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"

if [[ ! -f "$SOURCE_MANIFEST" ]]; then
  python -m retrieval_app.scripts.build_cubicasa_manifest \
    --cubicasa-root "$CUBICASA_ROOT" --output "$SOURCE_MANIFEST"
fi

# The indexer resumes from cubigraph_manifest.jsonl.partial.jsonl if interrupted.
if [[ ! -f "$ENRICHED_MANIFEST" ]]; then
  python -m retrieval_app.scripts.index_cubicasa_graphs \
    --manifest "$SOURCE_MANIFEST" --corpus-root "$CUBICASA_ROOT" \
    --cubigraph-repo "$CUBIGRAPH_REPO" --graph-dir "$GRAPH_DIR" \
    --output "$ENRICHED_MANIFEST"
fi

if [[ ! -f "$CANONICAL_CORPUS" ]]; then
  python -m retrieval_app.scripts.build_cubicasa_egtr_corpus \
    --manifest "$ENRICHED_MANIFEST" --corpus-root "$CUBICASA_ROOT" \
    --cubigraph-repo "$CUBIGRAPH_REPO" --output "$CANONICAL_CORPUS" \
    --errors "$DERIVED_ROOT/canonical_errors.jsonl" \
    --exclude-identities "$EXCLUSIONS"
fi

if [[ -e "$SFT_OUT" && ! -f "$SFT_OUT/dataset_manifest.json" ]]; then
  echo "Incomplete SFT output exists: $SFT_OUT; inspect or choose another SFT_OUT" >&2
  exit 2
fi
if [[ ! -f "$SFT_OUT/dataset_manifest.json" ]]; then
  python -m retrieval_app.scripts.build_qwen_graph_sft_dataset \
    --canonical-corpus "$CANONICAL_CORPUS" --exclude-identities "$EXCLUSIONS" \
    --output-dir "$SFT_OUT" --min-rooms "$SFT_MIN_ROOMS" \
    --max-other-outdoor-fraction "$SFT_MAX_OTHER_OUTDOOR_FRACTION" \
    --max-other-fraction "$SFT_MAX_OTHER_FRACTION" --min-box-side "$SFT_MIN_BOX_SIDE" \
    --max-box-iou "$SFT_MAX_BOX_IOU" \
    ${CODEX_MANIFEST:+--codex-manifest "$CODEX_MANIFEST"}
fi

# Provenance: what code, inputs and settings produced this dataset. Written to
# both output folders so either can be traced back on its own.
PROVENANCE="$DERIVED_ROOT/PROVENANCE.json"
REPO_DIR="$REPO_DIR" CUBIGRAPH_REPO="$CUBIGRAPH_REPO" CUBICASA_ROOT="$CUBICASA_ROOT" \
EXCLUSIONS="$EXCLUSIONS" DERIVED_ROOT="$DERIVED_ROOT" SFT_OUT="$SFT_OUT" \
SFT_MIN_ROOMS="$SFT_MIN_ROOMS" SFT_MAX_OTHER_OUTDOOR_FRACTION="$SFT_MAX_OTHER_OUTDOOR_FRACTION" \
SFT_MAX_OTHER_FRACTION="$SFT_MAX_OTHER_FRACTION" SFT_MIN_BOX_SIDE="$SFT_MIN_BOX_SIDE" SFT_MAX_BOX_IOU="$SFT_MAX_BOX_IOU" \
python - "$PROVENANCE" <<'PY'
import datetime, hashlib, json, os, socket, subprocess, sys
from pathlib import Path

def git(repo, *args):
    try:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)

env = os.environ
derived, sft, root = Path(env["DERIVED_ROOT"]), Path(env["SFT_OUT"]), Path(env["CUBICASA_ROOT"])
from floorplan_app.pipeline.graph_extractor import RELATION_POLICY

source = {}
for subset in ("colorful", "high_quality", "high_quality_architectural"):
    dirs = [p.parent for p in root.rglob(f"{subset}/*/model.svg")]
    source[subset] = {"svg": len(dirs), "svg_with_F1_scaled": sum((d / "F1_scaled.png").is_file() for d in dirs)}

files = {
    "source_manifest": derived / "source_manifest.jsonl",
    "cubigraph_manifest": derived / "cubigraph_manifest.jsonl",
    "canonical": derived / "canonical.jsonl",
    "canonical_errors": derived / "canonical_errors.jsonl",
    "exclusions": Path(env["EXCLUSIONS"]),
    "sft_train": sft / "train.jsonl",
    "sft_val": sft / "val.jsonl",
    "sft_manifest": sft / "dataset_manifest.json",
    "sft_quality_excluded": sft / "quality_excluded.jsonl",
    "sft_sliver_rooms_removed": sft / "sliver_rooms_removed.jsonl",
}
record = {
    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    "host": socket.gethostname(),
    "slurm_job_id": env.get("SLURM_JOB_ID"),
    "repo": {"commit": git(env["REPO_DIR"], "rev-parse", "HEAD"),
             "dirty": bool(git(env["REPO_DIR"], "status", "--porcelain", "--untracked-files=no"))},
    "cubigraph_repo": {"path": env["CUBIGRAPH_REPO"], "commit": git(env["CUBIGRAPH_REPO"], "rev-parse", "HEAD")},
    "relation_policy": RELATION_POLICY,
    "cubicasa_root": str(root),
    "source_counts": source,
    "split": "hash of plan_id, 85% train / 15% val (CubiCasa train/val/test.txt not used); Manual20 excluded = test",
    "sft_filters": {"min_rooms": int(env["SFT_MIN_ROOMS"]),
                    "max_other_outdoor_fraction": float(env["SFT_MAX_OTHER_OUTDOOR_FRACTION"]),
                    "max_other_fraction": float(env["SFT_MAX_OTHER_FRACTION"]),
                    "min_box_side": float(env["SFT_MIN_BOX_SIDE"]),
                    "max_box_iou": float(env["SFT_MAX_BOX_IOU"])},
    "files": {k: {"path": str(p), "lines": lines(p) if p.suffix == ".jsonl" else None, "sha256": sha256(p)}
              for k, p in files.items() if p.is_file()},
}
text = json.dumps(record, indent=2) + "\n"
for target in (Path(sys.argv[1]), sft / "PROVENANCE.json"):
    target.write_text(text)
print(text)
PY

cat "$SFT_OUT/dataset_manifest.json"
