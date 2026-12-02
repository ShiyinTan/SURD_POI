"""User block providers. All three return e [B, user_dim] and m [B, 1] in {0, 1}.

lookup: trainable table, row 0 is the unknown user and stays zero.
none: zeros. Same 17-block model, user query is zero.
gnn: frozen snapshot vectors, trainable bias-free map into user_dim.

A snapshot is usable for as_of only when data_cutoff, param_cutoff, and available_time
are all <= as_of. Among those, the greatest data_cutoff wins, then param_cutoff, then
available_time. A missing row or a zero vector is missing.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.model.blocks import EPS


class LookupUserProvider(nn.Module):
    def __init__(self, n_users, user_dim):
        super().__init__()
        self.table = nn.Embedding(n_users, user_dim, padding_idx=0)

    def forward(self, batch):
        embedding = self.table(batch.uid)
        mask = (batch.uid != 0).to(embedding.dtype).unsqueeze(-1)
        return embedding * mask, mask


class NullUserProvider(nn.Module):
    def __init__(self, user_dim):
        super().__init__()
        self.user_dim = user_dim

    def forward(self, batch):
        rows = batch.poi.shape[0]
        embedding = torch.zeros(rows, self.user_dim, device=batch.poi.device)
        mask = torch.zeros(rows, 1, device=batch.poi.device)
        return embedding, mask


def _user_key(value):
    if isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


class Snapshot:
    def __init__(self, snapshot_id, city, vectors, user_to_row, data_cutoff, param_cutoff, available_time, version):
        self.snapshot_id = str(snapshot_id)
        self.city = str(city)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.user_to_row = {_user_key(key): int(row) for key, row in user_to_row.items()}
        self.data_cutoff = int(data_cutoff)
        self.param_cutoff = int(param_cutoff)
        self.available_time = int(available_time)
        self.version = str(version)
        if self.vectors.ndim != 2:
            raise ValueError("snapshot vectors must be [users, dim]")

    def usable(self, city, as_of):
        return (
            self.city == city
            and self.data_cutoff <= as_of
            and self.param_cutoff <= as_of
            and self.available_time <= as_of
        )


class SnapshotStore:
    def __init__(self, snapshots):
        self.snapshots = list(snapshots)
        ids = [snap.snapshot_id for snap in self.snapshots]
        if len(ids) != len(set(ids)):
            raise ValueError(f"snapshot ids must be unique, got {ids}")
        dims = {snap.vectors.shape[1] for snap in self.snapshots}
        if len(dims) > 1:
            raise ValueError(f"snapshot dims differ: {sorted(dims)}")
        self.dim = None if not dims else next(iter(dims))

    def latest(self, city, as_of):
        usable = [snap for snap in self.snapshots if snap.usable(city, int(as_of))]
        if not usable:
            return None
        # Most recent graph that is already published. A later publish of an older
        # graph does not beat a snapshot whose data cutoff is more recent.
        usable.sort(key=lambda snap: (snap.data_cutoff, snap.param_cutoff, snap.available_time, snap.snapshot_id))
        return usable[-1]

    def gather(self, city, as_of, raw_user_keys):
        if self.dim is None:
            raise ValueError("snapshot store is empty")
        rows = len(raw_user_keys)
        out = np.zeros((rows, self.dim), np.float32)
        valid = np.zeros(rows, np.bool_)
        groups = {}
        times = as_of.detach().cpu().tolist()
        for i, (stamp, key) in enumerate(zip(times, raw_user_keys)):
            snap = self.latest(city, stamp)
            if snap is None:
                continue
            groups.setdefault(snap.snapshot_id, (snap, []) )[1].append(i)
        for snap, indices in groups.values():
            for i in indices:
                row = snap.user_to_row.get(_user_key(raw_user_keys[i]))
                if row is None:
                    continue
                vec = snap.vectors[row]
                if float(np.linalg.norm(vec)) <= EPS:
                    continue
                out[i] = vec
                valid[i] = True
        return out, valid


class SnapshotUserProvider(nn.Module):
    def __init__(self, store, user_dim):
        super().__init__()
        if store.dim is None:
            raise ValueError("gnn mode needs at least one snapshot")
        self.store = store
        self.adapter = nn.Linear(store.dim, user_dim, bias=False)

    def forward(self, batch):
        raw, valid = self.store.gather(batch.city, batch.as_of, batch.raw_user_key)
        raw_t = torch.from_numpy(np.array(raw, copy=True)).to(batch.poi.device)
        embedding = self.adapter(raw_t.detach())
        mask = torch.from_numpy(np.array(valid, copy=True)).to(device=batch.poi.device, dtype=embedding.dtype)
        mask = mask.unsqueeze(-1)
        return embedding * mask, mask


def save_snapshot(path, snapshot):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = np.array(list(snapshot.user_to_row.keys()))
    rows = np.array([snapshot.user_to_row[key] for key in keys], dtype=np.int64)
    # Keys are ints in this dataset. Cast so the file round-trips without pickle.
    np.savez(
        path,
        vectors=snapshot.vectors,
        user_keys=np.asarray(keys),
        user_rows=rows,
        city=np.array(snapshot.city),
        snapshot_id=np.array(snapshot.snapshot_id),
        data_cutoff=np.int64(snapshot.data_cutoff),
        param_cutoff=np.int64(snapshot.param_cutoff),
        available_time=np.int64(snapshot.available_time),
        version=np.array(snapshot.version),
    )


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as blob:
        keys = blob["user_keys"].tolist()
        rows = blob["user_rows"].tolist()
        mapping = {}
        for key, row in zip(keys, rows):
            if isinstance(key, np.generic):
                key = key.item()
            mapping[key] = int(row)
        return Snapshot(
            snapshot_id=str(blob["snapshot_id"]),
            city=str(blob["city"]),
            vectors=blob["vectors"],
            user_to_row=mapping,
            data_cutoff=int(blob["data_cutoff"]),
            param_cutoff=int(blob["param_cutoff"]),
            available_time=int(blob["available_time"]),
            version=str(blob["version"]),
        )


def load_snapshot_dir(directory):
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no snapshots in {directory}")
    return SnapshotStore([load_snapshot(path) for path in paths])


def snapshot_manifest(store):
    return [
        {
            "snapshot_id": snap.snapshot_id,
            "city": snap.city,
            "version": snap.version,
            "dim": int(snap.vectors.shape[1]),
            "n_users": int(snap.vectors.shape[0]),
            "data_cutoff": snap.data_cutoff,
            "param_cutoff": snap.param_cutoff,
            "available_time": snap.available_time,
        }
        for snap in store.snapshots
    ]


def dumps_manifest(store):
    return json.dumps(snapshot_manifest(store), sort_keys=True)
