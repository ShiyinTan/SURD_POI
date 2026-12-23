"""Fetch the pinned public Massive-STEPS files. Never replace a local file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISIONS = json.loads((ROOT / "configs/global_revisions.json").read_text())
HASHES = json.loads((ROOT / "configs/global/parquet_sha256.json").read_text())


def fetch(item):
    folder, city, split = item
    path = folder / f"tab_{city}_{split}.parquet"
    if path.is_file():
        print(f"Using local {path.name}", flush=True)
        return
    repo = "CRUISEResearchGroup/Massive-STEPS-" + city.title()
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[city]}/tabular/{split}-00000-of-00001.parquet"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "2",
                "--max-time",
                "180",
                "-fsSL",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if hashlib.sha256(part.read_bytes()).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        try:
            path.hardlink_to(part)
        except FileExistsError:
            if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
                raise
    print(f"Downloaded and verified {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", nargs="+", choices=sorted(REVISIONS))
    parser.add_argument("--raw", type=Path, default=ROOT / "replay_data")
    args = parser.parse_args()
    fetch_missing(args.raw, args.cities or REVISIONS)


def fetch_missing(raw, cities):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [
        (raw, c, s)
        for c in sorted(set(cities))
        for s in ("train", "validation", "test")
        if not (raw / f"tab_{c}_{s}.parquet").is_file()
    ]
    if jobs:
        print(f"Fetching {len(jobs)} missing files in {raw}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, jobs))
    print(f"Ready: {len(set(cities))*3} files in {raw}")


if __name__ == "__main__":
    main()
