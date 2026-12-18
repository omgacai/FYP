#!/usr/bin/env bash
# Sharded Manual20 QA input-condition evaluation for a trained Qwen LoRA adapter.
#SBATCH --job-name=eval-qa-manual20-lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
# xgpj0 is an ARM node; the x86 env and PyTorch wheels cannot run there.
# xgpi0: three different CUDA failures there on 2026-12-18 (jobs 1356680,
# 1364665, 1364878); remove once SoC confirms the GPU is fixed.
#SBATCH --exclude=xgpj0,xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%A_%a.out
#SBATCH --error=slurm/logs/%x-%A_%a.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME}"
REPO_DIR="${REPO_DIR:-$PROJECT_DIR/FYP}"
VENV_DIR="${VENV_DIR:-$HOME/envs/qwen-a100-cu121}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/models}"
: "${QA_QUESTIONS:?Set QA_QUESTIONS to the frozen Manual20 question CSV}"
: "${QA_IMAGES_DIR:?Set QA_IMAGES_DIR to Manual20 images}"
: "${QA_ADAPTER:?Set QA_ADAPTER to the trained adapter directory}"
: "${QA_OUTPUT_DIR:?Set QA_OUTPUT_DIR to a new evaluation folder}"
QA_CONDITION="${QA_CONDITION:-image_only}"
QA_GRAPH_DIR="${QA_GRAPH_DIR:-$HOME/data/manual20/annotations}"
QA_GRAPH_SOURCE="${QA_GRAPH_SOURCE:-gold_manual}"
QA_NUM_SHARDS="${QA_NUM_SHARDS:-4}"
QA_SHARD_INDEX="${QA_SHARD_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
QA_MAX_PIXELS="${QA_MAX_PIXELS:-1048576}"

[[ "$QA_CONDITION" == "image_only" || "$QA_CONDITION" == "graph_only" || "$QA_CONDITION" == "image_graph" ]] || {
  echo "QA_CONDITION must be image_only, graph_only, or image_graph" >&2; exit 2;
}

[[ "$(uname -m)" == "x86_64" ]] || { echo "Qwen environment requires x86_64" >&2; exit 2; }
[[ -f "$VENV_DIR/.ready" ]] || { echo "Missing ready marker: $VENV_DIR/.ready" >&2; exit 2; }
mkdir -p "$REPO_DIR/slurm/logs" "$QA_OUTPUT_DIR" "$CACHE_ROOT/huggingface"
export HF_HOME="$CACHE_ROOT/huggingface" TOKENIZERS_PARALLELISM=false
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"
if [[ "$QA_CONDITION" == "image_only" ]]; then
  OUTPUT_STEM="image_only_lora"
else
  OUTPUT_STEM="${QA_CONDITION}_${QA_GRAPH_SOURCE}_lora"
fi
OUTPUT_PATH="$QA_OUTPUT_DIR/${OUTPUT_STEM}.shard${QA_SHARD_INDEX}.jsonl"
args=(--questions "$QA_QUESTIONS" --images-dir "$QA_IMAGES_DIR" --adapter "$QA_ADAPTER" \
  --output "$OUTPUT_PATH" --condition "$QA_CONDITION" --num-shards "$QA_NUM_SHARDS" \
  --shard-index "$QA_SHARD_INDEX" --max-pixels "$QA_MAX_PIXELS" --max-new-tokens 512)
if [[ "$QA_CONDITION" != "image_only" ]]; then
  args+=(--graph-dir "$QA_GRAPH_DIR" --graph-source "$QA_GRAPH_SOURCE")
fi
python -m retrieval_app.scripts.run_qwen_qa_lora "${args[@]}"
