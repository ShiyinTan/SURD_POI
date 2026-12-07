#!/usr/bin/env python3
"""Keep every GPU at MAX_SURD_JOBS_PER_GPU Beijing SURD jobs from a persistent queue.

Tokyo-informed overnight climb: lead = tokyo-transfer (Tokyo p14-l02d10-batch160 stack),
then short lever sweeps unlock after the lead is protocol=sthgcn ok.

Shares the global /tmp/surd_poi_gpu_slots cap with the Tokyo scheduler (≤3/GPU, 12 total).
Does not kill other-city jobs. Stop with: touch results/beijing/QUEUE_STOP
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import MAX_SURD_JOBS_PER_GPU, append_city_launch_log  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "beijing"
LOGS = ROOT / "logs"
STOP = RESULTS / "QUEUE_STOP"
STATE = RESULTS / "queue_scheduler_state.json"
PID_FILE = RESULTS / "queue_scheduler.pid"
HEARTBEAT = RESULTS / "queue_scheduler.heartbeat"
CLIMB_HISTORY = RESULTS / "climb_history.csv"
PYTHON = sys.executable
CITY = "beijing"
GPUS = (0, 1, 2, 3)
POLL_SEC = 15
_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None

LEAD = "tokyo-transfer"

# Ordered after lead clears. Prioritized by Tokyo observed gains (batch / λ / distance / lr),
# then secondary session, then seeds. Skip Tokyo flats/hurts (catcat, embed, mh-norm, testctx,
# wd, dropout) — those yamls are intentionally not in this queue.
SWEEPS = [
    # Wave1 (Tokyo-informed)
    "tt-batch128",
    "tt-batch192",
    "tt-lambda-0.15",
    "tt-lambda-0.25",
    "tt-distance-5",
    "tt-distance-15",
    "tt-lr-0.0025",
    "tt-lr-0.0035",
    "tt-session",
    "tt-seed1",
    "tt-seed2",
    # Wave2 combos
    "tt-l015-batch128",
    "tt-l015-distance5",
    "tt-l015-batch128-d5",
    # Wave3 seeds on λ0.15
    "tt-l015-seed1",
    "tt-l015-seed2",
    # Wave4 — Beijing-specific, prioritized by expected gain
    # 4a lower lambda
    "tt-lambda-0.05",
    "tt-lambda-0.08",
    "tt-lambda-0.1",
    "tt-lambda-0.12",
    # 4b λ × batch128 / d5
    "tt-l005-b128",
    "tt-l005-d5",
    "tt-l005-b128-d5",
    "tt-l008-b128",
    "tt-l008-d5",
    "tt-l008-b128-d5",
    "tt-l01-b128",
    "tt-l01-d5",
    "tt-l01-b128-d5",
    "tt-l012-b128",
    "tt-l012-d5",
    "tt-l012-b128-d5",
    # 4c regularization (small-data hypothesis)
    "tt-l015-drop-0.1",
    "tt-l015-drop-0.2",
    "tt-l015-wd-1e-5",
    "tt-l015-drop01-wd",
    # 4d lr / patience
    "tt-l015-lr-0.002",
    "tt-l015-lr-0.005",
    "tt-l015-pat50",
    "tt-l015-ep150-pat50",
    # 4e model size
    "tt-l015-layers2",
    "tt-l015-layers3",
    "tt-l015-layers6",
    "tt-l015-ffn128",
    "tt-l015-ffn512",
    "tt-l015-user16",
    "tt-l015-user64",
    # 4f signal ablations
    "tt-l015-nomh",
    "tt-l015-nout",
    "tt-l015-norec",
    "tt-l015-nomh-nout",
    # Wave5 — overfit follow-up: small + low-signal combos / core-only / seeds
    "tt-l015-l2-nomh-nout",
    "tt-l015-l2-b128",
    "tt-l015-nomhnout-b128",
    "tt-l015-l2-drop01",
    "tt-l015-core",
    "tt-l015-core-l2",
    "tt-l015-l2-nomhnout-b128",
    "tt-l015-nomhnout-seed1",
    "tt-l015-nomhnout-seed2",
    "tt-l015-l2-seed1",
    "tt-l015-l2-seed2",
]