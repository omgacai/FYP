# Experiment configs

One TOML file per training run. The file is the record of what was trained.

```
configs/
  graph_lora/                      # image -> graph LoRA runs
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

## Running on the SoC cluster

Check the config first (no torch, safe on xlogin):

```bash
cd ~/FYP && git pull && ~/envs/qwen-a100-cu121/bin/python -m retrieval_app.scripts.train_qwen_graph_lora --config configs/graph_lora/2026-12-07_graph-lora-smoke.toml --dry-run
```

Submit:

```bash
CFG=configs/graph_lora/2026-12-07_graph-lora-smoke.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

Each run directory gets a copy of the TOML (`config.toml`) and
`run_config.json` with the git commit, so results can be traced back.

## Keys

| Section | Keys |
|---|---|
| `[experiment]` | `name`, `date`, `description` (required); `hypothesis`, `parent`, `task_name` |
| `[data]` | `dataset_dir`, `corpus_root` |
| `[model]` | `name`, `max_pixels`, `init_adapter` (`""` = fresh LoRA) |
| `[lora]` | `r`, `alpha`, `dropout` |
| `[training]` | `epochs`, `max_steps` (`-1` = use epochs), `learning_rate`, `per_device_train_batch_size`, `gradient_accumulation_steps`, `gradient_checkpointing`, `seed` |
| `[eval]` | `eval_strategy`, `save_strategy` (`steps`/`epoch`), `eval_steps`, `save_steps` |
| `[output]` | `root` |

GPU type and time limit are Slurm settings, not config keys: pass them on the
`sbatch` line (`--gres=gpu:h100-96:1 --time=08:00:00`).
