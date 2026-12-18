#!/usr/bin/env bash
# Copy training logs and graph-F1 results from the SoC cluster to the laptop.
#
#   scripts/fetch_cluster_results.sh            # uses the ssh alias soc-nus
#   scripts/fetch_cluster_results.sh myalias
#
# Copies ~/outputs/qwen_graph_lora/<run>/ and ~/outputs/graph_eval/<name>/
# into cluster_results/ (gitignored), WITHOUT checkpoint-* folders or the
# adapter/ weights, so it stays small. One ssh connection, so the two password
# prompts come only once. Re-running refreshes everything.
# Then: python -m retrieval_app.scripts.plot_runs
set -euo pipefail

HOST="${1:-soc-nus}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO_DIR/cluster_results"
mkdir -p "$DEST"

# shellcheck disable=SC2029  # the remote command is meant to be expanded remotely
ssh "$HOST" 'cd ~/outputs && dirs=$(ls -d qwen_graph_lora graph_eval 2>/dev/null) && [ -n "$dirs" ] && tar -czf - --exclude="checkpoint-*" --exclude="adapter" --exclude="*.safetensors" $dirs' \
  | tar -xzf - -C "$DEST"

echo "fetched into $DEST:"
for dir in qwen_graph_lora graph_eval; do
  [[ -d "$DEST/$dir" ]] && echo "  $dir: $(find "$DEST/$dir" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ') folders"
done
echo "plot with: python -m retrieval_app.scripts.plot_runs"
