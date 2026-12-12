#!/usr/bin/env python3
"""One-shot / idempotent: project xattn rows into climb_history_xattn.csv (keep main)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import sync_xattn_climb_history_from_main  # noqa: E402


def main() -> int:
    city = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "beijing"
    info = sync_xattn_climb_history_from_main(city)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
