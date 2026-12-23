#!/usr/bin/env bash
# Isolated Linux environment, independent of a potentially CPU-only system torch.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-cuda}" in
  cuda) wheel=cu126 ;;
  cpu) wheel=cpu ;;
  *) echo 'Usage: bash scripts/setup_replay.sh [cuda|cpu] [replay|ppt|ppt17]' >&2; exit 2 ;;
esac
profile="${2:-replay}"
case "$profile" in
  replay|ppt|ppt17) ;;
  *) echo 'Select replay, ppt or ppt17.' >&2; exit 2 ;;
esac
python_bin="${PYTHON_BIN:-python3.12}"
if ! command -v "$python_bin" >/dev/null; then
  echo 'Python 3.12 is required for the pinned environment. Set PYTHON_BIN to its path.' >&2
  exit 1
fi
if [[ "$profile" == replay ]] && ! command -v "${CXX:-c++}" >/dev/null; then
  echo 'Install a C++17 compiler first (e.g. build-essential on Ubuntu).' >&2
  exit 1
fi
envdir=".venv-$profile-$wheel"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
"$python_bin" -m venv "$envdir"
py="$envdir/bin/python"
"$py" -m pip install --upgrade pip
"$py" -m pip install "torch==2.14.1+$wheel" --index-url "https://download.pytorch.org/whl/$wheel"
"$py" -m pip install -r "requirements-$profile.txt"
"$py" -m pip check
if [[ "$profile" == ppt || "$profile" == ppt17 ]]; then
  "$py" scripts/train.py --check --offline --cities beijing --device "${1:-cuda}"
else
  # Check the runtime even in a checkout without packaged data/models.
  args=()
  if [[ -d replay_data && -d SURD_POI_GlobalHistory ]]; then
    args=(--config configs/global/replay.yaml --cities beijing)
  fi
  "$py" scripts/global_history.py --check --device "${1:-cuda}" "${args[@]}"
fi
echo "Environment ready. Use $py or source $envdir/bin/activate"
