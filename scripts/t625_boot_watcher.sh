#!/bin/bash
set -euo pipefail
cd /home/shiyintan/Code/SURD_POI
source /home/shiyintan/miniconda3/etc/profile.d/conda.sh
conda activate tsmoe
mkdir -p results/scheduler/t625 logs
cp -f scripts/t625_queue.jsonl results/scheduler/t625/queue.jsonl
rm -f results/scheduler/t625/STOP
pkill -f 'scripts/t606_refill_watch.sh' || true
# stop prior watcher only
pkill -f 'scripts/t625_queue_watch.py' || true
sleep 1

# Launch watcher detached (it fills seats itself)
nohup python scripts/t625_queue_watch.py >> logs/t625-queue-watch.log 2>&1 < /dev/null &
echo "watcher_pid=$!"
disown || true
sleep 12

echo "===SEATS==="
echo -n "gpu0="; ls /tmp/surd_poi_gpu_slots/gpu0 2>/dev/null | wc -l
echo -n "gpu3="; ls /tmp/surd_poi_gpu_slots/gpu3 2>/dev/null | wc -l
echo "===WATCHER==="
pgrep -af t625_queue_watch || echo none
echo "===RUNNING==="
pgrep -af 'run_all.py' | grep -E 't625|--worker' || true
echo "===LOG==="
tail -n 40 logs/t625-queue-watch.log || true
echo "===BOARD==="
cat results/scheduler/t625/board.md 2>/dev/null || true
