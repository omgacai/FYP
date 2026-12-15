# Quick start: train and evaluate the image → graph LoRA

The shortest path from a fresh login to a trained, scored adapter. Details live
in [configs/README.md](configs/README.md) (configs, logs, checkpoints, resume)
and [slurm/README.md](slurm/README.md) (every launcher).

Everything below runs on the SoC cluster from `~/FYP`. The login node has no
GPU: only `--dry-run` and `list_runs` run there; training and generation go
through `sbatch` (or an interactive `srun` shell).

## 0. Log in and update

```bash
ssh -J <you>@stujump.comp.nus.edu.sg <you>@xlogin.comp.nus.edu.sg
```

```bash
cd ~/FYP && git pull && source ~/envs/qwen-a100-cu121/bin/activate
```

The environment is ready if `test -f ~/envs/qwen-a100-cu121/.ready && echo ready`
prints `ready`. If not, build it once:
`sbatch --gres=gpu:1 slurm/setup_qwen_env.sbatch`.

## 1. Build the training data (once per dataset version)

```bash
sbatch --gres=gpu:1 --exclude=xgpj0 slurm/data_graph_sft.sbatch
```

This writes `train.jsonl` and `val.jsonl` to `~/data/qwen_graph_sft/<name>/`
(the name is `SFT_OUT` in the launcher). Manual20 plans are always excluded.
Point `[data].dataset_dir` in your config at that folder.

## 2. Make a config

Copy the template, give it today's date and a short name, and change only what
the experiment tests:

```bash
cp configs/graph_lora/TEMPLATE.toml configs/graph_lora/2026-12-15_graph-lora-r32.toml
```

Inside, `[experiment] name` and `date` must match the file name, and
`description` is required. Set `parent` to the config you started from.
Commit and push new configs from the laptop so the cluster copy matches.

## 3. Check it (safe on the login node)

```bash
python train.py --config graph_lora/2026-12-07_graph-lora-smoke.toml --dry-run
```

All `checks` should be `true`. Run the smoke config before any long run.

## 4. Train

```bash
CFG=configs/graph_lora/2026-12-07_graph-lora-smoke.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

Pick a different GPU or time limit on the `sbatch` line, e.g.
`--gres=gpu:h100-96:1 --time=08:00:00`. To watch output directly in your
terminal instead, open a GPU shell and run `train.py` there:

```bash
srun --exclude=xgpj0 --gres=gpu:a100-80:1 --time=04:00:00 --pty bash
```

```bash
cd ~/FYP && source ~/envs/qwen-a100-cu121/bin/activate && export HF_HOME=~/models/huggingface && python train.py --config graph_lora/2026-12-07_graph-lora-smoke.toml
```

## 5. Watch it

```bash
tail -f ~/outputs/qwen_graph_lora/2026-12-07_graph-lora-smoke/train.log
```

```
[train] step     12/300 | epoch 0.040/3 | loss 1.2345 | acc 0.8123 | lr 1.98e-04 | grad_norm 0.532 | 41.2s/step | eta 3:17:00
[eval ] step     50/300 | epoch 0.167/3 | eval_loss 0.9876 | eval_acc 0.8456
[save ] step 50 -> ~/outputs/qwen_graph_lora/<run>/checkpoint-50  (best so far: ...)
```

Queue and failures:

```bash
squeue -u "$USER" --start
```

```bash
tail -30 ~/FYP/slurm/logs/<run>-<jobid>.err
```

A job that vanishes from `squeue` within seconds has failed: read its `.err`.

## 6. Find runs and checkpoints

```bash
python -m retrieval_app.scripts.list_runs
```

```bash
python -m retrieval_app.scripts.list_runs --run 2026-12-07_graph-lora-smoke
```

A run lives in `~/outputs/qwen_graph_lora/<config file name>/`:
`checkpoint-<step>/` (resumable), `adapter/` (final, best by validation token
accuracy), `checkpoints.jsonl` (every save), `jobs.jsonl` (every launch),
`train.log`.

## 7. Resume a stopped run

Same command as step 4, with `--resume-from` at the end:

```bash
CFG=configs/graph_lora/2026-12-07_graph-lora-smoke.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG" --resume-from latest
```

Or name a checkpoint: `--resume-from ~/outputs/qwen_graph_lora/<run>/checkpoint-400`.
To start a *new* experiment from an old run's weights (e.g. Codex after
CubiCasa), make a new config with `[model].init_adapter` set to that run's
`adapter/` instead.

## 8. Score the graphs it writes

Token accuracy is teacher-forced; graph F1 is the real result. The model
writes each validation graph and it is scored against the reference:

```bash
GRAPH_REFERENCES=~/data/qwen_graph_sft/<dataset>/val.jsonl GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/<run>/adapter GRAPH_EVAL_OUT=~/outputs/graph_eval/<run>-val sbatch slurm/eval_graph_f1.sbatch --limit 200
```

- Leave out `GRAPH_ADAPTER_DIR` for the zero-shot Qwen baseline.
- If the job stops, resubmit with `--resume` added; finished plans are skipped.
- Results: `~/outputs/graph_eval/<run>-val/metrics.json` (room and edge
  precision/recall/F1, per edge type, parse rate) and `per_plan.jsonl`.

Saved predictions can also be scored on a laptop, no GPU:

```bash
python -m retrieval_app.scripts.evaluate_graph_f1 --references val.jsonl --predictions predictions.jsonl --output-dir graph_eval_out
```

## Rules that save trouble

- Never edit a config after its run started; make a new dated file.
- Never use the `xgpj0` node (ARM); the launchers exclude it.
- Never import torch or train on xlogin.
- Manual20 is for evaluation only; never put it in training data.
- Use a fresh output directory for every evaluation.
