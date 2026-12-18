#!/usr/bin/env bash
# Train a Qwen3-VL LoRA from one experiment TOML file.
#
#   CFG=configs/graph_lora/2026-12-07_graph-lora-baseline.toml
#   sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
#
# The run name, output directory and log names all come from the config file
# name. Override the GPU or time limit on the sbatch line, e.g.
# `sbatch --gres=gpu:h100-96:1 --time=08:00:00 ...`. Extra arguments after the
# config path are passed to the trainer and override the file.
#
# Resume a run that stopped (time limit, crash) from its newest checkpoint, or
# from a specific one. Keep the same -J so the logs line up:
#   sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG" --resume-from latest
#   sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG" --resume-from ~/outputs/qwen_graph_lora/<run>/checkpoint-400
#
# Watch it live (one line per optimizer step):
#   tail -f ~/outputs/qwen_graph_lora/<run>/train.log
#SBATCH --job-name=train-lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80:1
# xgpj0 is an ARM node; the x86 env and PyTorch wheels cannot run there.
# xgpi0: three different CUDA failures there on 2026-12-18 (jobs 1356680,
# 1364665, 1364878); remove once SoC confirms the GPU is fixed.
#SBATCH --exclude=xgpj0,xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

CONFIG="${1:?Usage: sbatch -J <run-name> slurm/train_lora.sbatch configs/<family>/YYYY-MM-DD_name.toml [trainer flags]}"
shift

PROJECT_DIR="${PROJECT_DIR:-$HOME}"
REPO_DIR="${REPO_DIR:-$PROJECT_DIR/FYP}"
VENV_DIR="${VENV_DIR:-$HOME/envs/qwen-a100-cu121}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/models}"

[[ "$(uname -m)" == "x86_64" ]] || { echo "Qwen environment requires x86_64" >&2; exit 2; }
[[ -f "$VENV_DIR/.ready" ]] || { echo "Missing ready marker: $VENV_DIR/.ready" >&2; exit 2; }

mkdir -p "$REPO_DIR/slurm/logs" "$CACHE_ROOT/huggingface"
export HF_HOME="$CACHE_ROOT/huggingface" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"
[[ -f "$CONFIG" ]] || { echo "Missing config: $CONFIG (path is relative to $REPO_DIR)" >&2; exit 2; }

echo "== config: $CONFIG (commit $(git rev-parse --short HEAD))"
cat "$CONFIG"
echo "== resolved"
python -m retrieval_app.scripts.train_qwen_graph_lora --config "$CONFIG" --dry-run "$@"

echo "== node $(hostname) partition ${SLURM_JOB_PARTITION:-?} gpus ${SLURM_JOB_GPUS:-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "nvidia-smi failed: no GPU allocated to this job?" >&2

python - <<'PY'
import torch, transformers, peft
assert torch.cuda.is_available(), "CUDA is not visible"
print("torch:", torch.__version__, "GPU:", torch.cuda.get_device_name(0), "transformers:", transformers.__version__, "peft:", peft.__version__)
PY

python -m retrieval_app.scripts.train_qwen_graph_lora --config "$CONFIG" "$@"
