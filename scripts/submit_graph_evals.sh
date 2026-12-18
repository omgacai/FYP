#!/usr/bin/env bash
# Submit the graph-F1 evaluations for one finished run (run on xlogin, in ~/FYP).
#
#   scripts/submit_graph_evals.sh 2026-12-18_r1-s1-cubicasa            # all three sets
#   scripts/submit_graph_evals.sh 2026-12-18_r1-s1-cubicasa manual20   # just one
#   scripts/submit_graph_evals.sh r1-e0-zeroshot manual20 codexval     # base Qwen, no adapter
#
# Sets: manual20 (test, your gold), codexval (15 Codex val plans),
# cubicasaval (first 300 CubiCasa val plans). Results go to
# ~/outputs/graph_eval/<run>-<set>/, the names plot_runs.py expects.
# A run whose name contains "zeroshot" is evaluated without an adapter.
set -euo pipefail

RUN="${1:?usage: scripts/submit_graph_evals.sh <run name> [manual20 codexval cubicasaval]}"
shift
SETS=("$@")
[[ ${#SETS[@]} -gt 0 ]] || SETS=(manual20 codexval cubicasaval)

DATA="${DATA:-$HOME/data}"
OUTPUTS="${OUTPUTS:-$HOME/outputs}"
ADAPTER=""
if [[ "$RUN" != *zeroshot* ]]; then
  ADAPTER="$OUTPUTS/qwen_graph_lora/$RUN/adapter"
  [[ -f "$ADAPTER/adapter_config.json" ]] || { echo "No finished adapter at $ADAPTER (still training, or wrong name?)" >&2; exit 2; }
fi

for SET in "${SETS[@]}"; do
  EXTRA=()
  case "$SET" in
    manual20)    REFS="$DATA/manual20_graph_gold/annotations" ;;
    codexval)    REFS="$DATA/qwen_graph_sft/codex_adjacency_v1/val.jsonl" ;;
    cubicasaval) REFS="$DATA/qwen_graph_sft/cubicasa_round1/val.jsonl"; EXTRA=(--limit 300) ;;
    *) echo "unknown set $SET (use manual20, codexval, cubicasaval)" >&2; exit 2 ;;
  esac
  OUT="$OUTPUTS/graph_eval/$RUN-$SET"
  RESUME=()
  if [[ -f "$OUT/metrics.json" ]]; then echo "skip $RUN-$SET: already scored ($OUT/metrics.json)"; continue; fi
  [[ -d "$OUT" ]] && RESUME=(--resume)   # an earlier job stopped part-way: carry on
  [[ -e "$REFS" ]] || { echo "missing references for $SET: $REFS" >&2; exit 2; }
  GRAPH_REFERENCES="$REFS" GRAPH_ADAPTER_DIR="$ADAPTER" GRAPH_EVAL_OUT="$OUT" \
    sbatch -J "eval-$RUN-$SET" slurm/eval_graph_f1.sbatch ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"}
done
