#!/usr/bin/env bash
# Free-generation graph evaluation: the model writes each graph, which is scored
# against the reference with room / edge precision, recall and F1.
#
#   GRAPH_REFERENCES=~/data/qwen_graph_sft/full_v1/val.jsonl \
#   GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/<run>/adapter \
#   GRAPH_EVAL_OUT=~/outputs/graph_eval/<run>-val \
#   sbatch slurm/eval_graph_f1.sbatch [--limit 200]
#
# Manual20: GRAPH_REFERENCES=~/data/manual20_graph_gold/annotations (images in ../images).
# Leave GRAPH_ADAPTER_DIR unset for the zero-shot base model. A checkpoint-N
# directory works as GRAPH_ADAPTER_DIR too. If the job stops, resubmit the same
# command with --resume: finished plans in predictions.jsonl are skipped.
# Watch it live: tail -f slurm/logs/eval-graph-f1-<jobid>.out
#SBATCH --job-name=eval-graph-f1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-80:1
# xgpj0 is an ARM node; the x86 env and PyTorch wheels cannot run there.
# xgpi0: three different CUDA failures there on 2026-12-18 (jobs 1356680,
# 1364665, 1364878); remove once SoC confirms the GPU is fixed.
#SBATCH --exclude=xgpj0,xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME}"
REPO_DIR="${REPO_DIR:-$PROJECT_DIR/FYP}"
VENV_DIR="${VENV_DIR:-$HOME/envs/qwen-a100-cu121}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/models}"
CUBICASA_ROOT="${CUBICASA_ROOT:-$HOME/data/cubicasa5k}"
GRAPH_REFERENCES="${GRAPH_REFERENCES:?Set GRAPH_REFERENCES to an SFT val.jsonl, canonical JSONL or Manual20 annotations/ dir}"
GRAPH_EVAL_OUT="${GRAPH_EVAL_OUT:?Set GRAPH_EVAL_OUT to a fresh output directory}"
GRAPH_ADAPTER_DIR="${GRAPH_ADAPTER_DIR:-}"

[[ "$(uname -m)" == "x86_64" ]] || { echo "Qwen environment requires x86_64" >&2; exit 2; }
[[ -f "$VENV_DIR/.ready" ]] || { echo "Missing ready marker: $VENV_DIR/.ready" >&2; exit 2; }
[[ -e "$GRAPH_REFERENCES" ]] || { echo "Missing references: $GRAPH_REFERENCES" >&2; exit 2; }

mkdir -p "$REPO_DIR/slurm/logs" "$CACHE_ROOT/huggingface"
export HF_HOME="$CACHE_ROOT/huggingface" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"

ARGS=(--references "$GRAPH_REFERENCES" --corpus-root "$CUBICASA_ROOT" --output-dir "$GRAPH_EVAL_OUT")
if [[ -n "$GRAPH_ADAPTER_DIR" ]]; then
  ARGS+=(--adapter-dir "$GRAPH_ADAPTER_DIR")
fi
echo "== node $(hostname) commit $(git rev-parse --short HEAD) adapter ${GRAPH_ADAPTER_DIR:-<zero-shot>}"
python -m retrieval_app.scripts.evaluate_graph_f1 "${ARGS[@]}" "$@"
