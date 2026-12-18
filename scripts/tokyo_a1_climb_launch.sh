#!/usr/bin/env bash
# Tokyo Acc@1 climb wave: pack ≤3 SURD/GPU on GPUs 0–3 (no idle wait).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_ROOT="${OUT_ROOT:-results/tokyo_a1_climb}"
mkdir -p "$OUT_ROOT/logs" results/tokyo

SETTINGS=(
  tokyo-a1-fuse-202501
  tokyo-a1-fuse-202505
  tokyo-a1-fuse-202025
  tokyo-a1-fuse-legacy
  tokyo-a1-fuse-202501-lr002
  tokyo-a1-fuse-202501-lr004
  tokyo-a1-fuse-202501-bs64
  tokyo-a1-fuse-202501-bs128
  tokyo-a1-fuse-202501-lam005
  tokyo-a1-fuse-202501-lam02
  tokyo-a1-fuse-202501-neg96
  tokyo-a1-fuse-202501-heads4
)

SRC_PREP="results/tokyo/tokyo-t625-timed/prepared"
if [[ ! -f "$SRC_PREP/city_branch/meta.json" ]]; then
  echo "missing city_branch under $SRC_PREP; fit first" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 python3 -u scripts/tune_fusion.py \
  --city tokyo \
  --data "$SRC_PREP" \
  --grid configs/fusion/tokyo_a1_grid.yaml \
  --out "$OUT_ROOT/fusion_a1_select" \
  --cache-dir results/fusion_tune/cache \
  --include-test \
  --valid-positions \
  --select-metric recall@1 \
  --device cuda:0 \
  >"$OUT_ROOT/logs/fusion_a1_select.log" 2>&1 &
echo "LAUNCHED fusion_a1_select pid=$! gpu=0"

idx=0
for setting in "${SETTINGS[@]}"; do
  gpu=$((idx % 4))
  dest="results/tokyo/$setting"
  mkdir -p "$dest"
  if [[ ! -f "$dest/prepared/vocab.json" ]]; then
    mkdir -p "$dest/prepared"
    rsync -a --delete --exclude checkpoints "$SRC_PREP/" "$dest/prepared/"
  fi
  if [[ ! -f "$dest/prepared/city_branch/meta.json" ]]; then
    rsync -a "$SRC_PREP/city_branch/" "$dest/prepared/city_branch/"
  fi
  CUDA_VISIBLE_DEVICES=$gpu \
    python3 -u scripts/run_all.py \
      --cities tokyo \
      --setting "$setting" \
      --gpus "$gpu" \
      --resume \
      >"$OUT_ROOT/logs/${setting}.log" 2>&1 &
  echo "LAUNCHED $setting pid=$! gpu=$gpu"
  idx=$((idx + 1))
  sleep 0.3
done

echo "WAVE_LAUNCHED n=${#SETTINGS[@]} (+fusion Acc@1 select)"
