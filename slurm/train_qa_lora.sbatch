#!/usr/bin/env bash
# Qwen QA LoRA launch. Input modality is read from the SFT dataset manifest.
#SBATCH --job-name=train-qa-lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
# xgpj0 is an ARM node; the x86 env and PyTorch wheels cannot run there.
# xgpi0: three different CUDA failures there on 2026-12-18 (jobs 1356680,
# 1364665, 1364878); remove once SoC confirms the GPU is fixed.
#SBATCH --exclude=xgpj0,xgpi0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$HOME}"
REPO_DIR="${REPO_DIR:-$PROJECT_DIR/FYP}"
VENV_DIR="${VENV_DIR:-$HOME/envs/qwen-a100-cu121}"
CACHE_ROOT="${CACHE_ROOT:-$HOME/models}"
CUBICASA_ROOT="${CUBICASA_ROOT:?Set CUBICASA_ROOT to the CubiCasa corpus root}"
QA_SFT_DATASET_DIR="${QA_SFT_DATASET_DIR:?Set QA_SFT_DATASET_DIR to the generated QA SFT directory}"
QA_RUN_NAME="${QA_RUN_NAME:?Set QA_RUN_NAME to a fresh descriptive name}"
QA_OUTPUT_DIR="${QA_OUTPUT_DIR:-$PROJECT_DIR/outputs/qwen_qa_lora/$QA_RUN_NAME}"
QA_EPOCHS="${QA_EPOCHS:-3}"
QA_MAX_STEPS="${QA_MAX_STEPS:--1}"
QA_PER_DEVICE_TRAIN_BATCH_SIZE="${QA_PER_DEVICE_TRAIN_BATCH_SIZE:-16}"
QA_GRADIENT_ACCUMULATION_STEPS="${QA_GRADIENT_ACCUMULATION_STEPS:-1}"
QA_INPUT_CONDITION="${QA_INPUT_CONDITION:-image_only}"
QA_LEARNING_RATE="${QA_LEARNING_RATE:-2e-4}"
QA_INIT_ADAPTER="${QA_INIT_ADAPTER:-}"
QA_MAX_PIXELS="${QA_MAX_PIXELS:-501760}"
QA_GRADIENT_CHECKPOINTING="${QA_GRADIENT_CHECKPOINTING:-0}"

[[ "$(uname -m)" == "x86_64" ]] || { echo "Qwen environment requires x86_64" >&2; exit 2; }
[[ -f "$VENV_DIR/.ready" ]] || { echo "Missing ready marker: $VENV_DIR/.ready" >&2; exit 2; }
[[ -f "$QA_SFT_DATASET_DIR/train.jsonl" && -f "$QA_SFT_DATASET_DIR/val.jsonl" ]] || { echo "Missing QA SFT train/val JSONL" >&2; exit 2; }
[[ ! -e "$QA_OUTPUT_DIR" ]] || { echo "Output already exists: $QA_OUTPUT_DIR; choose a new QA_RUN_NAME" >&2; exit 2; }

mkdir -p "$REPO_DIR/slurm/logs" "$CACHE_ROOT/huggingface"
export HF_HOME="$CACHE_ROOT/huggingface" TOKENIZERS_PARALLELISM=false
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"

TRAIN_ARGS=(
  --dataset-dir "$QA_SFT_DATASET_DIR"
  --corpus-root "$CUBICASA_ROOT"
  --output-dir "$QA_OUTPUT_DIR"
  --task-name "qa_${QA_INPUT_CONDITION}_cubigraph_v1"
  --epochs "$QA_EPOCHS"
  --max-steps "$QA_MAX_STEPS"
  --learning-rate "$QA_LEARNING_RATE"
  --lora-r 16
  --lora-alpha 32
  --per-device-train-batch-size "$QA_PER_DEVICE_TRAIN_BATCH_SIZE"
  --gradient-accumulation-steps "$QA_GRADIENT_ACCUMULATION_STEPS"
  --eval-strategy epoch
  --save-strategy epoch
  --eval-steps 1
  --save-steps 1
  --max-pixels "$QA_MAX_PIXELS"
)
if [[ -n "$QA_INIT_ADAPTER" ]]; then
  TRAIN_ARGS+=(--init-adapter "$QA_INIT_ADAPTER")
fi
if [[ "$QA_GRADIENT_CHECKPOINTING" == "1" ]]; then
  TRAIN_ARGS+=(--gradient-checkpointing)
fi

python -m retrieval_app.scripts.train_qwen_graph_lora "${TRAIN_ARGS[@]}"
