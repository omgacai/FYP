# Round 1: CubiCasa first, then Codex

Goal: find out whether training on CubiCasa silver labels, then on the more
accurate Codex labels (door/open edges plus the exhaustive `adjacent_to`
pass), gives better room graphs than either alone, judged on the Manual20
gold graphs.

Commands assume `~/FYP` on xlogin, updated with `git pull`. How to watch
jobs, find logs and resume: [QUICKSTART.md](QUICKSTART.md).

## Experiments

| ID | Config | Starts from | Train data | Question it answers |
|---|---|---|---|---|
| E0 | none (zero-shot) | base Qwen3-VL-8B | none | Floor to beat |
| E1 | `2026-12-18_r1-s1-cubicasa` | base | CubiCasa silver, 3 epochs | Does CubiCasa training help at all? |
| E2 | `2026-12-18_r1-s2-codex-replay` | E1 adapter | Codex train (75) + 25% CubiCasa replay, 5 epochs, half LR | Does the Codex stage add to E1? **Main result** |
| E3 | `2026-12-18_r1-codex-only` | base | Codex train (75), 5 epochs | Is stage 1 needed, or is Codex alone enough? |

E0 and E3 do not depend on E1, so start them while E1 trains.

Every model is scored with `evaluate_graph_f1` on three sets:

| Set | Plans | Labels | Use |
|---|---|---|---|
| **Manual20** | 20 | Manual gold | Final test. Report this; never tune on it |
| Codex val | 15 | Codex silver | Compare stage-2 variants |
| CubiCasa val | first 300 | CubiGraph silver | Check stage 2 did not forget stage 1 |

Headline numbers: typed **edge F1** and typed **room F1**, micro, from
`metrics.json`. Also look at per-edge-type F1 (`adjacent_to`,
`connected_by_door`, `open_connected`), parse rate and truncation count.

## Already fixed for this round

- **Leak between stages.** The Codex sample was drawn from the same CubiCasa
  plans, and CubiCasa's own split put 12 of the 15 Codex validation plans and
  8 of the 10 holdout plans in its *training* set. Stage 1 would have trained
  on the exact images stage 2 is judged on. The stage-1 corpus now follows the
  Codex split for those 100 plans (`--codex-manifest`): Codex train → train,
  Codex validation → val, Codex holdout → left out as test. Manual20 stays
  excluded as before.
- **Replay matched the wrong IDs.** The QA mixer matched plans by `plan_id`,
  which differs between CubiCasa (`cubicasa-<hash>`) and Codex
  (`10004_high_quality`). `mix_graph_sft_replay` matches by source folder.
- **No Manual20 graph score.** `evaluate_graph_f1` now reads the Manual20
  `annotations/` folder directly.
- **Faulty node.** Launchers exclude `xgpi0` (three unrelated CUDA failures).
- **Memory.** All round-1 configs use gradient checkpointing; the smoke run
  ran out of memory on an a100-80 without it.

## Step 1: upload the Codex and Manual20 data (laptop, once)

These files are gitignored, so `git pull` does not bring them. From the
laptop's `FYP` folder, one stream (two password prompts):

```bash
COPYFILE_DISABLE=1 tar -czf - -C dataset -s '#^codex_train_annotations/images#cubicasa5k/codex_topology_100/images#' -s '#^codex_train_annotations/qwen_graph_sft_adjacency_v1#qwen_graph_sft/codex_adjacency_v1#' -s '#^codex_train_annotations/codex_topology_100_manifest.json#codex_topology_100/codex_topology_100_manifest.json#' -s '#^manually_labelled/annotations#manual20_graph_gold/annotations#' -s '#^manually_labelled/images#manual20_graph_gold/images#' codex_train_annotations/images codex_train_annotations/qwen_graph_sft_adjacency_v1 codex_train_annotations/codex_topology_100_manifest.json manually_labelled/annotations manually_labelled/images | ssh soc-nus 'tar -xzf - -C ~/data'
```

On the cluster this creates:

| Path | Holds |
|---|---|
| `~/data/cubicasa5k/codex_topology_100/images/` | 100 Codex images (the SFT `image_path`s point here) |
| `~/data/qwen_graph_sft/codex_adjacency_v1/` | Codex SFT set: 75 train / 15 val |
| `~/data/codex_topology_100/codex_topology_100_manifest.json` | Codex split assignments |
| `~/data/manual20_graph_gold/{annotations,images}/` | Manual20 gold graphs and images |

Check on xlogin:

```bash
ls ~/data/cubicasa5k/codex_topology_100/images | wc -l && wc -l ~/data/qwen_graph_sft/codex_adjacency_v1/{train,val}.jsonl && ls ~/data/manual20_graph_gold/annotations | wc -l
```

Expect `100`, `75` and `15` lines, and `20`.

## Step 2: build the stage-1 corpus with the Codex split

Only the last step reruns; the derived CubiGraph files are reused:

```bash
CODEX_MANIFEST=~/data/codex_topology_100/codex_topology_100_manifest.json SFT_OUT=~/data/qwen_graph_sft/cubicasa_round1 sbatch --gres=gpu:a100-80:1 --exclude=xgpj0,xgpi0 slurm/data_graph_sft.sbatch
```

When it finishes, check the counts and the split changes. Expect 10 plans
under `codex_internal_holdout -> excluded` (fewer if some were already
filtered out for quality), and the Codex validation plans moved to `val`:

```bash
python -c "import json; m=json.load(open('$HOME/data/qwen_graph_sft/cubicasa_round1/dataset_manifest.json')); print(m['records']); print(json.dumps(m['codex_split_alignment']['changes'], indent=1))"
```

## Step 3: E0, zero-shot baseline (start now)

```bash
GRAPH_REFERENCES=~/data/manual20_graph_gold/annotations GRAPH_EVAL_OUT=~/outputs/graph_eval/r1-e0-zeroshot-manual20 sbatch slurm/eval_graph_f1.sbatch
```

```bash
GRAPH_REFERENCES=~/data/qwen_graph_sft/codex_adjacency_v1/val.jsonl GRAPH_EVAL_OUT=~/outputs/graph_eval/r1-e0-zeroshot-codexval sbatch slurm/eval_graph_f1.sbatch
```

## Step 4: E1, stage 1 on CubiCasa

```bash
python train.py --config graph_lora/2026-12-18_r1-s1-cubicasa.toml --dry-run
```

```bash
CFG=configs/graph_lora/2026-12-18_r1-s1-cubicasa.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

Roughly 1.5 s per training image on an a100-80 (from the smoke run), so about
1.5 h per 1,000 training plans per epoch, 3 epochs. It saves and validates once per epoch. If it stops mid-epoch,
resubmit with `--resume-from latest` to restart from the last finished epoch,
or just rerun it from scratch.

**Meanwhile, E3** (independent of E1):

```bash
CFG=configs/graph_lora/2026-12-18_r1-codex-only.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

## Step 5: E2, stage 2 on Codex with replay (after E1 finishes)

Build the mixed set (no GPU needed, safe on xlogin):

```bash
python -m retrieval_app.scripts.mix_graph_sft_replay --stage1 ~/data/qwen_graph_sft/cubicasa_round1 --stage2 ~/data/qwen_graph_sft/codex_adjacency_v1 --output ~/data/qwen_graph_sft/codex_adjacency_v1_replay25 --replay-fraction 0.25
```

Expect 100 train rows (75 Codex + 25 CubiCasa) and 15 val. Then:

```bash
CFG=configs/graph_lora/2026-12-18_r1-s2-codex-replay.toml; sbatch -J "$(basename "$CFG" .toml)" slurm/train_lora.sbatch "$CFG"
```

## Step 6: score every model

For each finished run `<run>` (E1, E2, E3), three evaluations:

```bash
RUN=2026-12-18_r1-s1-cubicasa; GRAPH_REFERENCES=~/data/manual20_graph_gold/annotations GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/$RUN/adapter GRAPH_EVAL_OUT=~/outputs/graph_eval/$RUN-manual20 sbatch slurm/eval_graph_f1.sbatch
```

```bash
RUN=2026-12-18_r1-s1-cubicasa; GRAPH_REFERENCES=~/data/qwen_graph_sft/codex_adjacency_v1/val.jsonl GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/$RUN/adapter GRAPH_EVAL_OUT=~/outputs/graph_eval/$RUN-codexval sbatch slurm/eval_graph_f1.sbatch
```

```bash
RUN=2026-12-18_r1-s1-cubicasa; GRAPH_REFERENCES=~/data/qwen_graph_sft/cubicasa_round1/val.jsonl GRAPH_ADAPTER_DIR=~/outputs/qwen_graph_lora/$RUN/adapter GRAPH_EVAL_OUT=~/outputs/graph_eval/$RUN-cubicasaval sbatch slurm/eval_graph_f1.sbatch --limit 300
```

Change `RUN=` for each model. Or submit all three at once (skips sets already
scored, resumes stopped ones):

```bash
scripts/submit_graph_evals.sh 2026-12-18_r1-s1-cubicasa
```

## Step 7: look at the results on the laptop

TensorBoard is awkward on the cluster, so copy the logs and scores (not the
model weights) to the laptop and plot them there:

```bash
scripts/fetch_cluster_results.sh
```

```bash
python -m retrieval_app.scripts.plot_runs
```

This writes to `cluster_results/plots/` (gitignored):

- `<run>_curves.png`: train loss and token accuracy at every step (raw and
  smoothed) with validation at each epoch, for every run.
- `graph_f1.png`: room and edge F1 for every model on Manual20 (test), Codex
  val and CubiCasa val, side by side.
- `graph_f1.csv`: the same numbers plus per-edge-type F1, parse rate and
  truncation, for tables in the report.

Manual20 is never evaluated *during* training: it is the test set, so it is
scored only once a model is finished. The fetched folder also holds the
TensorBoard event files, so `tensorboard --logdir cluster_results/qwen_graph_lora`
works locally if you install it.

## Reading the results

| If | Then |
|---|---|
| E1 ≈ E0 on Manual20 | Stage 1 is not learning the task: check parse rate and truncation first, then a few raw outputs, before tuning |
| E2 > E1 on Manual20 edge F1 | The Codex stage helps; round 2 tunes it (epochs, LR, replay share) |
| E2 ≤ E1 | Look at per-edge-type F1: a gain in `adjacent_to` with a loss in doors suggests the Codex labels shift a definition; check the 75 Codex plans |
| E3 ≥ E2 | Stage 1 adds little; CubiCasa silver may be too noisy, and filtering it becomes round 2 |
| E2 CubiCasa-val far below E1 | Stage 2 forgot stage 1: raise the replay share |

With 20 and 15 plans, a difference of a few F1 points can be noise. Compare
per-plan results (`per_plan.jsonl`) and count how many plans improve, not only
the pooled score.

## After round 1: augmentation (round 2)

`configs/graph_lora/2026-12-18_r2-s2-codex-replay-aug.toml` is E2 plus
training-time augmentation and nothing else: the training set is 4x (each
plan once unchanged plus three copies), and each copy gets one of horizontal
flip, vertical flip, 90° rotation (20% each), brightness/contrast (15%),
JPEG compression (15%) or grayscale (10%). Flips and rotations keep icons,
door swings and layout valid while making the Finnish room names unreliable,
which pushes the model towards the icons. Compare it with E2 on Manual20.

It needs Albumentations in the cluster env once (pure Python plus OpenCV, safe
on xlogin; it does not touch torch):

```bash
~/envs/qwen-a100-cu121/bin/pip install "albumentations==2.0.8"
```

Then dry-run the config: the `augmentation` check shows the row counts per
transform, or the error if a name or parameter is wrong.

## Known limits

- **Silver labels.** Codex labels are unreviewed; door and open edges omit
  uncertain pairs, so a missing door edge is not proof of no door.
- **Different images.** CubiCasa training uses `F1_scaled.png`, while Codex
  and Manual20 use `F1_original.png` (different resolution and styling). Part
  of any stage-2 gain may come from that, not from the labels.
- **Selection metric.** The checkpoint kept is the best by teacher-forced
  validation token accuracy, which is not graph F1.
- **The Codex holdout (10 plans)** is not used in round 1. Keep it untouched
  as a second test set.
- **Each set has its own labels.** CubiCasa val is scored against CubiGraph
  rules, Codex val against Codex, Manual20 against your manual gold. Scores are
  comparable *across models on the same set*, not across sets. Codex labels
  agree well with the gold (edge F1 79%, `adjacent_to` 81% on Manual20,
  `manual20_comparison.md`); how well the source-SVG CubiGraph labels agree is
  not yet measured.
