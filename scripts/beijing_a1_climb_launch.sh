#!/usr/bin/env bash
# Beijing Acc@1 climb wave: pack ≤3 SURD/GPU on GPUs 0–3 (no idle wait).
# Copies beijing-t625-timed prepared/ (excl. checkpoints) so city_branch FV2 is reused
# without clobbering the donor checkpoint. Seed=0 in yamls.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_ROOT="${OUT_ROOT:-results/beijing_a1_climb}"
mkdir -p "$OUT_ROOT/logs" results/beijing

SETTINGS=(
  beijing-a1-fuse-11051
  beijing-a1-fuse-legacy
  beijing-a1-fuse-12051
  beijing-a1-fuse-1211
  beijing-a1-fuse-11051-lr002
  beijing-a1-fuse-11051-lr004
  beijing-a1-fuse-11051-bs64
  beijing-a1-fuse-11051-bs128
  beijing-a1-fuse-11051-lam005
  beijing-a1-fuse-11051-lam02
  beijing-a1-fuse-11051-neg96
  beijing-a1-fuse-11051-heads4
)

SRC_PREP="results/beijing/beijing-t625-timed/prepared"
if [[ ! -f "$SRC_PREP/city_branch/meta.json" ]]; then
  echo "missing city_branch under $SRC_PREP; fit first" >&2
  exit 1
fi

# Acc@1-select denser fusion grid on cached scores (reuses fusion_tune cache).
CUDA_VISIBLE_DEVICES=0 python3 -u scripts/tune_fusion.py \
  --city beijing \
  --data "$SRC_PREP" \
  --grid configs/fusion/beijing_a1_grid.yaml \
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
  dest="results/beijing/$setting"
  mkdir -p "$dest"
  if [[ ! -f "$dest/prepared/vocab.json" ]]; then
    mkdir -p "$dest/prepared"
    # Exclude donor checkpoints so this setting trains its own best.pt.
    rsync -a --delete --exclude checkpoints "$SRC_PREP/" "$dest/prepared/"
  fi
  if [[ ! -f "$dest/prepared/city_branch/meta.json" ]]; then
    rsync -a "$SRC_PREP/city_branch/" "$dest/prepared/city_branch/"
  fi
  CUDA_VISIBLE_DEVICES=$gpu \
    python3 -u scripts/run_all.py \
      --cities beijing \
      --setting "$setting" \
      --gpus "$gpu" \
      --resume \
      >"$OUT_ROOT/logs/${setting}.log" 2>&1 &
  echo "LAUNCHED $setting pid=$! gpu=$gpu"
  idx=$((idx + 1))
  # tiny stagger so seat files do not race on the same GPU
  sleep 0.3
done

echo "WAVE_LAUNCHED n=${#SETTINGS[@]} (+fusion Acc@1 select)"
