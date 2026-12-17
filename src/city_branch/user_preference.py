"""Beijing user→destination preference table M ∈ R^{U×V}.

Independent of the 32-d user embedding inside PPT. Fit with per-user SGD on
full-vocab softmax CE over arrival + trail-first events (doc §4.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PrefEvent:
    uid: int
    y: int


class UserPreference:
    def __init__(
        self,
        n_user: int,
        n_poi: int,
        *,
        epochs: int = 9,
        eta0: float = 1.1,
        eta_decay: float = 0.08,
        l2: float = 0.003,
    ):
        self.n_user = int(n_user)
        self.n_poi = int(n_poi)
        self.epochs = int(epochs)
        self.eta0 = float(eta0)
        self.eta_decay = float(eta_decay)
        self.l2 = float(l2)
        self.M = np.zeros((self.n_user, self.n_poi), dtype=np.float32)

    def scores(self, uids: np.ndarray) -> np.ndarray:
        uids = np.asarray(uids, dtype=np.int64)
        out = np.zeros((uids.shape[0], self.n_poi), dtype=np.float32)
        for i, uid in enumerate(uids):
            u = int(uid)
            if 0 < u < self.n_user:  # row 0 stays zero (unknown)
                out[i] = self.M[u]
        return out

    def fit(self, events: list[PrefEvent]) -> dict:
        n = len(events)
        mean_loss = 0.0
        for epoch in range(self.epochs):
            eta = self.eta0 / (1.0 + self.eta_decay * epoch)
            loss_sum = 0.0
            for ev in events:
                u = int(ev.uid)
                y = int(ev.y)
                if u <= 0 or u >= self.n_user or y < 0 or y >= self.n_poi:
                    continue
                row = self.M[u]
                m = float(row.max())
                ex = np.exp(row - m)
                p = ex / ex.sum()
                loss_sum += -float(np.log(max(p[y], 1e-12)))
                g = p.astype(np.float32)
                g[y] -= 1.0
                g = g + self.l2 * row
                self.M[u] = row - eta * g
            mean_loss = loss_sum / max(1, n)
        # keep unknown user row at 0
        self.M[0] = 0.0
        return {"events": n, "epochs": self.epochs, "last_mean_nll": mean_loss}

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.M)

    @classmethod
    def load(cls, path: Path) -> "UserPreference":
        M = np.load(Path(path))
        obj = cls(n_user=int(M.shape[0]), n_poi=int(M.shape[1]))
        obj.M = M.astype(np.float32)
        return obj
