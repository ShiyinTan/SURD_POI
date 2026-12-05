"""Build a train-only user–user GNN snapshot for `user_mode: gnn`.

Uses train check-ins only (no val/test). Writes `*.npz` files that
`src.model.users.load_snapshot_dir` can read.

    python3 scripts/build_user_gnn_snapshot.py \\
        --config configs/tokyo/all-early-user-gnn.yaml \\
        --out results/tokyo/all-early-user-gnn/prepared/user_gnn_snapshots

    python3 scripts/build_user_gnn_snapshot.py --config ... --synthetic --out /tmp/snaps
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, set_seed
from src.data.massive_steps import fit_city_vocab, load_city_tabular, load_vocab
from src.data.synthetic import make_synthetic_splits
from src.data.user_gnn import snapshot_ready, write_train_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build train-only user–user GNN snapshots")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True, help="snapshot directory (load_snapshot_dir target)")
    parser.add_argument("--prepared", default="", help="optional prepared dir for an existing vocab.json")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--force", action="store_true", help="rebuild even if *.npz already exist")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(int(cfg.get("user_gnn_seed", cfg["seed"])))
    if args.synthetic:
        splits = make_synthetic_splits(cfg["seed"])
    else:
        splits = load_city_tabular(
            cfg["dataset_id"], cfg["dataset_config"], cfg.get("revision"), cfg["category_field"]
        )
    train_rows = splits["train"]
    if args.prepared:
        vocab = load_vocab(Path(args.prepared) / "vocab.json")
    else:
        vocab = fit_city_vocab(train_rows, cfg)

    out = Path(args.out)
    if snapshot_ready(out) and not args.force:
        report = {"path": str(out), "skipped": True, "reason": "npz already present; pass --force to rebuild"}
        print(json.dumps(report, indent=2))
        return

    path, snapshot = write_train_snapshot(train_rows, vocab, cfg, out)
    report = {
        "path": str(path),
        "city": snapshot.city,
        "snapshot_id": snapshot.snapshot_id,
        "version": snapshot.version,
        "dim": int(snapshot.vectors.shape[1]),
        "n_users": int(snapshot.vectors.shape[0]),
        "data_cutoff": snapshot.data_cutoff,
        "param_cutoff": snapshot.param_cutoff,
        "available_time": snapshot.available_time,
        "train_rows": len(train_rows),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
