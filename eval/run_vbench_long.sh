#!/usr/bin/env bash
# VBench-Long on our own videos: the six dimensions TempoKV reports
# (their "Visual Quality" = mean of the six). Run inside the vbench venv.
# Usage: bash eval/run_vbench_long.sh results/<tag>     -> results/<tag>/vbench/
set -euo pipefail
TAG_DIR=$(cd "$1" && pwd)
VB=${VBENCH_DIR:-$(dirname "$VIRTUAL_ENV")/VBench}
OUT=$TAG_DIR/vbench
mkdir -p "$OUT"
cd "$VB"
for D in subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality; do
  [ -f "$OUT/${D}_done" ] && continue
  python vbench2_beta_long/eval_long.py --videos_path "$TAG_DIR/videos" --dimension $D \
      --mode long_custom_input --dev_flag --output_path "$OUT/$D" && touch "$OUT/${D}_done"
done
cd - >/dev/null
python "$(dirname "$0")/vbench_summary.py" "$TAG_DIR"
