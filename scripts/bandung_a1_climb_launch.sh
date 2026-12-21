#!/usr/bin/env bash
# Bandung Acc@1 climb wave: pack ≤3 SURD/GPU on GPUs 0–3 (no idle wait).
# Donor: bandung-t599-timed prepared + FV2 city_branch (--all). Seed=0.
# STHGCN Bandung refs: Acc@1/5/NDCG@5 = 0.219 / 0.375 / 0.302.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT_ROOT="${OUT_ROOT:-results/bandung_a1_climb}"
mkdir -p "$OUT_ROOT/logs" results/bandung

# Exactly 12 jobs → 3/GPU on GPUs 0–3 (≤3 SURD/GPU). Fusion select is optional
# and only starts when a GPU has a free SURD slot after packing trains.
SETTINGS=(
  bandung-a1-fuse-1211
  bandung-a1-fuse-202501
  bandung-a1-fuse-202505
  bandung-a1-fuse-legacy
  bandung-a1-fuse-1211-lr002
  bandung-a1-fuse-1211-lr004
  bandung-a1-fuse-1211-bs64
  bandung-a1-fuse-1211-bs128
  bandung-a1-fuse-1211-lam005
  bandung-a1-fuse-1211-lam02
  bandung-a1-fuse-1211-neg96
  bandung-a1-fuse-1211-heads4
)

SRC_PREP="results/bandung/bandung-t599-timed/prepared"
if [[ ! -f "$SRC_PREP/vocab.json" ]]; then
  echo "missing donor prepared under $SRC_PREP; run bandung-t599-timed prepare first" >&2
  exit 1
fi

# Old prepared directories can have meta.json but still hold static tables.
# Refresh only Depart/Pref when the expensive fitted Tree is already present.
ensure_bandung_branches() {
  local data="$1" log="$2" branch="$1/city_branch"
  local flags=(--all)
  if [[ -s "$branch/meta.json" && -s "$branch/tree.txt" && -s "$branch/evidence.npz" ]]; then
    if [[ -s "$branch/depart.npz" && -s "$branch/preference.npz" ]] && \
       python3 - "$branch/meta.json" <<'PYMETA'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    meta = json.load(f)
sys.exit(0 if all(meta.get(k, {}).get("time_policy") == "train_as_of_v1"
                  for k in ("depart_fit", "pref_fit")) else 1)
PYMETA
    then
      return 0
    fi
    flags=(--depart --pref)
  fi
  echo "fitting Bandung city_branch under $branch (${flags[*]}) ..."
  python3 -u scripts/fit_city_branch.py \
    --data "$data" \
    --city bandung \
    "${flags[@]}" \
    --seed 0 \
    --max-trails "${CITY_BRANCH_MAX_TRAILS:-20000}" \
    --config configs/bandung/bandung-t599-timed.yaml \
    >"$log" 2>&1
}

ensure_bandung_branches "$SRC_PREP" "$OUT_ROOT/logs/fit_city_branch.log"

idx=0
for setting in "${SETTINGS[@]}"; do
  gpu=$((idx % 4))
  dest="results/bandung/$setting"
  mkdir -p "$dest"
  if [[ ! -f "$dest/prepared/vocab.json" ]]; then
    mkdir -p "$dest/prepared"
    rsync -a --delete --exclude checkpoints --exclude preference.npy "$SRC_PREP/" "$dest/prepared/"
  fi
  if [[ ! -f "$dest/prepared/city_branch/meta.json" ]] &&
     cmp -s "$SRC_PREP/vocab.json" "$dest/prepared/vocab.json" &&
     cmp -s "$SRC_PREP/examples.pt" "$dest/prepared/examples.pt"; then
    rsync -a --exclude preference.npy "$SRC_PREP/city_branch/" "$dest/prepared/city_branch/"
  fi
  ensure_bandung_branches "$dest/prepared" "$OUT_ROOT/logs/fit_${setting}.log"
  CUDA_VISIBLE_DEVICES=$gpu \
    python3 -u scripts/run_all.py \
      --cities bandung \
      --setting "$setting" \
      --gpus "$gpu" \
      --resume \
      >"$OUT_ROOT/logs/${setting}.log" 2>&1 &
  echo "LAUNCHED $setting pid=$! gpu=$gpu"
  idx=$((idx + 1))
  sleep 0.3
done

# Post-hoc Acc@1 fusion select on first GPU with <3 SURD jobs (trains already packed
# at 3/GPU, so this only runs if packing left a free slot — normally skipped).
if [[ -f configs/fusion/bandung_a1_grid.yaml ]]; then
  fuse_gpu=""
  for g in 0 1 2 3; do
    n=$(pgrep -af "scripts/run_all.py .*--gpus ${g}" | grep -c . || true)
    if [[ "${n:-0}" -lt 3 ]]; then
      fuse_gpu=$g
      break
    fi
  done
  if [[ -n "$fuse_gpu" ]]; then
    CUDA_VISIBLE_DEVICES=$fuse_gpu python3 -u scripts/tune_fusion.py \
      --city bandung \
      --data "$SRC_PREP" \
      --grid configs/fusion/bandung_a1_grid.yaml \
      --out "$OUT_ROOT/fusion_a1_select" \
      --cache-dir results/fusion_tune/cache \
      --include-test \
      --valid-positions \
      --select-metric recall@1 \
      --device "cuda:0" \
      >"$OUT_ROOT/logs/fusion_a1_select.log" 2>&1 &
    echo "LAUNCHED fusion_a1_select pid=$! gpu=$fuse_gpu"
  else
    echo "SKIP fusion_a1_select (all GPUs at 3 SURD slots); run later when a slot frees"
  fi
fi

echo "WAVE_LAUNCHED n=${#SETTINGS[@]}"