# Experiment configs

One TOML file per training run. The file is the record of what was trained.

```
configs/
  graph_lora/                      # image -> graph LoRA runs
    TEMPLATE.toml                  # every key with its default; copy it
    2026-12-07_graph-lora-smoke.toml
    2026-12-07_graph-lora-baseline.toml
```

## Naming

`YYYY-MM-DD_experiment-name.toml`: the date you create the experiment, then a
short lowercase name with hyphens (`2026-12-10_graph-lora-r32`,
`2026-12-12_graph-lora-lr1e-4`). The trainer refuses a file whose
`[experiment] date` and `name` do not match its file name, so copying a config
forces you to rename it.

The file name is also the run name: the adapter goes to
`<[output].root>/<file name>`, e.g. `~/outputs/qwen_graph_lora/2026-12-07_graph-lora-baseline/`,
and the Slurm logs to `slurm/logs/<file name>-<jobid>.{out,err}`.

## Rules

- Never edit a config after its run has started. Make a new file instead.
- Change one thing per experiment and set `parent` to the config it starts from:
  ```toml
  [experiment]
  name = "graph-lora-r32"
  date = 2026-12-10
  parent = "2026-12-07_graph-lora-baseline"
  description = "LoRA rank 32 instead of 16."
  hypothesis = "Higher rank improves edge F1 on Manual20."
  ```
- `description` is required. Unknown keys are rejected, so typos fail early.
- Paths may use `~` and `$HOME`; the same file works on the cluster.
- Manual20 is evaluation-only: never point `dataset_dir` at data containing it.

## Running

```bash
python train.py --config graph_lora/2026-12-07_graph-lora-smoke.toml --dry-run
```

`--dry-run` prints the resolved settings without loading torch, so it is safe
on xlogin. Without it, `python train.py --config ...` trains, but it needs a
GPU: on the cluster use an interactive GPU shell (output appears in your
terminal) or `sbatch` (output goes to a log).

```bash
srun --exclude=xgpj0 --gres=gpu:a100-80:1 --time=04:00:00 --pty bash
```

```bash
cd ~/FYP && source ~/envs/qwen-a100-cu121/bin/activate && export HF_HOME=~/models/huggingface && python train.py --config graph_lora/2026-12-07_graph-lora-smoke.toml
```

```bash
CFG=configs/graph_lora/2026-12-07_graph-lora-smoke.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

Command-line flags override the file (`python train.py --config ... --learning-rate 1e-4`),
but the copy saved with the run is what counts: prefer a new config.

### Watching a run

The trainer prints one line per optimizer step (`[logging] steps`), plus a line
per evaluation and per saved checkpoint:

```
[train] step     12/300 | epoch 0.040/3 | loss 1.2345 | acc 0.8123 | lr 1.98e-04 | grad_norm 0.532 | 41.2s/step | eta 3:17:00
[eval ] step     50/300 | epoch 0.167/3 | eval_loss 0.9876 | eval_acc 0.8456
[save ] step 50 -> ~/outputs/qwen_graph_lora/<run>/checkpoint-50  (best so far: ...checkpoint-50)
```

`acc` is teacher-forced next-token accuracy on the target JSON, summed over the
batches since the previous line. The same lines go to `<run>/train.log`, so
this works from xlogin without knowing the job ID:

```bash
tail -f ~/outputs/qwen_graph_lora/2026-12-07_graph-lora-smoke/train.log
```

### Where things are saved

Everything for a run is in `<[output].root>/<config file stem>/`:

| File | Holds |
|---|---|
| `config.toml`, `run_config.json` | The config as run, resolved settings, git commit |
| `train.log` | The live lines above |
| `train_log.jsonl`, `epoch_metrics.jsonl` | Every logged value; every evaluation |
| `checkpoint-<step>/` | Resumable checkpoints (adapter + optimizer + scheduler). Only `save_total_limit` are kept, always including the best |
| `checkpoints.jsonl` | One line per save: step, epoch, path, loss/accuracy, Slurm job, best so far |
| `jobs.jsonl` | One `start` line per launch (and resume), one `end` line when it finishes |
| `adapter/` | Final adapter = best checkpoint by `eval_token_accuracy` |
| `model_selection.json`, `eval_metrics.json` | Which checkpoint won, and its validation metrics |

List all runs, their latest step and latest checkpoint (no torch):

```bash
python -m retrieval_app.scripts.list_runs
```

```bash
python -m retrieval_app.scripts.list_runs --run 2026-12-07_graph-lora-baseline
```

### Resuming

If a job stops (time limit, crash, preemption), continue it with the same
config. Step, optimizer, LR schedule and data order carry on:

```bash
python train.py --config graph_lora/2026-12-07_graph-lora-baseline.toml --resume-from latest
```

```bash
python train.py --config graph_lora/2026-12-07_graph-lora-baseline.toml --resume-from ~/outputs/qwen_graph_lora/2026-12-07_graph-lora-baseline/checkpoint-400
```

The trainer refuses to resume if the config file differs from the run's saved
`config.toml`. To start a *new* experiment from an old run's weights (e.g. a
Codex stage after a CubiCasa stage), make a new config and set
`[model].init_adapter` to that run's `adapter/` or a `checkpoint-<step>/`; that
starts at step 0 with a fresh optimizer.

### Graph F1 (free generation)

`eval_token_accuracy` is teacher-forced. To score what the model actually
writes, with rooms matched by box IoU and edge P/R/F1:

```bash
GRAPH_REFERENCES=~/data/qwen_graph_sft/full_v1/val.jsonl GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/<run>/adapter GRAPH_EVAL_OUT=~/outputs/graph_eval/<run>-val sbatch slurm/eval_graph_f1.sbatch --limit 200
```

Leave `GRAPH_ADAPTER_DIR` unset for zero-shot Qwen. `metrics.json` reports
room detection, typed room, typed edge, untyped topology and per-predicate
scores (micro and per-plan macro), plus parse and truncation rates.

## Keys

All keys are optional except `[experiment]` name/date/description and the
data paths; defaults are in `TEMPLATE.toml` (and `DEFAULTS` in
`retrieval_app/scripts/training_config.py`).

| Section | Keys |
|---|---|
| `[experiment]` | `name`, `date`, `description` (required); `hypothesis`, `parent`, `task_name` |
| `[data]` | `dataset_dir`, `corpus_root` |
| `[model]` | `name`, `max_pixels`, `init_adapter` (`""` = fresh LoRA) |
| `[lora]` | `r`, `alpha`, `dropout`, `target_modules` |
| `[training]` | `epochs`, `max_steps` (`-1` = use epochs), `learning_rate`, `lr_scheduler_type`, `warmup_ratio`, `weight_decay`, `max_grad_norm`, `optim`, `per_device_train_batch_size`, `per_device_eval_batch_size`, `gradient_accumulation_steps`, `gradient_checkpointing`, `dataloader_num_workers`, `seed` |
| `[eval]` | `eval_strategy`, `save_strategy` (`steps`/`epoch`, keep them equal), `eval_steps`, `save_steps`, `save_total_limit` |
| `[logging]` | `steps` |
| `[output]` | `root` |
| `[augmentation]` | optional: `repeats` or `target_rows`, `seed`, and `[[augmentation.transforms]]` entries with `name`, `percent`, `params` (see below) |

### Augmentation

`[augmentation]` grows the training set with Albumentations transforms;
validation is never augmented. Set the size with `repeats` (4 = every plan once
unchanged + 3 augmented copies) or `target_rows` (total training rows). Each
augmented copy gets exactly one transform; `percent` is each transform's share
of the copies and the percents must add up to 100. `params` are the
Albumentations arguments (leave out `p`). Room boxes and the R1..Rn numbering
are updated to match the transformed image.

Allowed: any pixel-only transform (`RandomBrightnessContrast`, `ToGray`,
`ImageCompression`, `GaussianBlur`, `GaussNoise`, ...) and the exact geometric
ones `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Transpose`,
`D4`/`SquareSymmetry`. Crops, `Rotate`, `Affine` and the like are rejected:
axis-aligned room boxes cannot follow them. A misspelled transform or
parameter fails the dry run. The run writes the row counts per transform to
`augmentation.json`. Example: `graph_lora/2026-12-18_r2-s2-codex-replay-aug.toml`;
every option is in `TEMPLATE.toml`.

Augmented rows lengthen each epoch (`repeats = 4` makes it 4x longer), so
lower `epochs` to keep the step count comparable.

GPU type and time limit are Slurm settings, not config keys: pass them on the
`sbatch` line (`--gres=gpu:h100-96:1 --time=08:00:00`).
