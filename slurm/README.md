# Slurm launchers

Names follow `<stage>_<task>[_<detail>].sbatch`, where the stage is one of
`setup`, `data`, `train` or `eval`. Each job's name is the file name with
hyphens, and logs go to `slurm/logs/<job-name>-<jobid>.{out,err}`
(`-<arrayid>_<task>` for arrays). Submit from `~/FYP`.

| Launcher | GPU | What it does | Required env vars |
|---|---|---|---|
| `setup_qwen_env.sbatch` | a100-80 (any x86 GPU) | Builds `~/envs/qwen-a100-cu121` | none |
| `data_graph_sft.sbatch` | pass `--gres` | CubiCasa → CubiGraph silver labels → graph SFT `train/val.jsonl` | none (defaults in file) |
| `data_qa_sft.sbatch` | pass `--gres` | Canonical corpus → QA SFT pairs | none (defaults in file) |
| `train_lora.sbatch` | a100-80 | **Main trainer.** LoRA from one `configs/**/*.toml` file | config path as argument |
| `train_qa_lora.sbatch` | h100-96 | QA LoRA from env vars (older flow, not config-based yet) | `CUBICASA_ROOT`, `QA_SFT_DATASET_DIR`, `QA_RUN_NAME` |
| `eval_graph_f1.sbatch` | a100-80 | **Graph F1.** Generates graphs and scores rooms/edges (P/R/F1); zero-shot if no adapter | `GRAPH_REFERENCES`, `GRAPH_EVAL_OUT`; optional `GRAPH_ADAPTER_DIR` |
| `eval_graph_val.sbatch` | a100-80 | Teacher-forced token accuracy of a graph adapter on the CubiCasa validation split | `CUBICASA_ROOT`, `SFT_DATASET_DIR`, `SFT_ADAPTER_DIR`, `SFT_EVAL_OUTPUT_DIR` |
| `eval_graph_manual20.sbatch` (array) | a100-80 | Graph prediction on Manual20; zero-shot, or set `VLM_ADAPTER_DIR` | `VLM_MANIFEST`, `VLM_MANUAL_ROOT`, `VLM_OUTPUT_DIR` |
| `eval_qa_val_by_category.sbatch` | h100-96 | QA adapter, per-category on the QA validation split | `CUBICASA_ROOT`, `QA_SFT_DATASET_DIR`, `QA_ADAPTER_DIR`, `QA_VAL_CATEGORY_EVAL_OUT` |
| `eval_qa_manual20_zeroshot.sbatch` (array) | a100-80 | Base Qwen answers Manual20 questions | `QA_QUESTIONS`, `QA_ANNOTATIONS_DIR`, `QA_IMAGES_DIR`, `QA_OUTPUT_DIR`, `QA_CONDITION` |
| `eval_qa_manual20_lora.sbatch` (array) | h100-96 | QA adapter answers Manual20 questions | `QA_QUESTIONS`, `QA_IMAGES_DIR`, `QA_ADAPTER`, `QA_OUTPUT_DIR` |
| `eval_qa_manual20_score.sbatch` | h100-96 | Scores a finished Manual20 QA run (after all array tasks succeed) | `QA_QUESTIONS`, `QA_OUTPUT_DIR` |

Never run on `xgpj0` (ARM). GPU launchers exclude it; for the `data_*`
launchers add `--exclude=xgpj0` yourself.

## Graph workflow

```bash
sbatch --gres=gpu:1 --exclude=xgpj0 slurm/data_graph_sft.sbatch
```

```bash
CFG=configs/graph_lora/2026-12-07_graph-lora-baseline.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

Watch it with `tail -f ~/outputs/qwen_graph_lora/<config name>/train.log`.
If it stops, resubmit the same line with `--resume-from latest` at the end.
Then evaluate the adapter in `~/outputs/qwen_graph_lora/<config name>/adapter`
with `eval_graph_f1.sbatch` (and `eval_graph_manual20.sbatch`).
See `configs/README.md` for how to write a config.
