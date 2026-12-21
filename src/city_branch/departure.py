"""Tokyo Depart classifier D_j(x).

Tables: global bias, user→dest, last-POI→dest, last-category→dest, hour-bin→dest,
plus a chord-length distance penalty. Fit with weighted full-vocab CE + AdaGrad.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.city_branch.distances import chord_rows, row_norm

EARTH_RADIUS_KM = 6371.0


def tokyo_hour_bin(as_of_unix: int, utc_offset_hours: float = 9.0) -> int:
    """Local 3-hour bin in [0, 7] from Unix as_of."""
    local_hour = int((int(as_of_unix) // 3600 + int(utc_offset_hours)) % 24)
    return int(local_hour // 3)


def _chord_km(xyz_a: np.ndarray, xyz_b: np.ndarray) -> float:
    """xyz on unit sphere → approx great-circle km via chord length."""
    if xyz_a is None or xyz_b is None:
        return 5.0
    if not np.isfinite(xyz_a).all() or not np.isfinite(xyz_b).all():
        return 5.0
    if float(np.linalg.norm(xyz_a)) < 1e-8 or float(np.linalg.norm(xyz_b)) < 1e-8:
        return 5.0
    return float(EARTH_RADIUS_KM * np.linalg.norm(xyz_a - xyz_b))


@dataclass
class DepartEvent:
    uid: int
    y: int
    weight: float
    last_poi: int  # output id, or -1
    last_cat: int  # category *input* id (keeps PAD/UNK)
    hour_bin: int
    last_xyz: np.ndarray | None  # (3,) or None
    has_prev: bool


class DepartModel:
    """Five lookup tables + distance term → D ∈ R^{V}."""

    def __init__(
        self,
        n_poi: int,
        n_user: int,
        n_cat_in: int,
        *,
        bias_coef: float = 0.28,
        poi_coef: float = 0.65,
        cat_coef: float = 0.36,
        hour_coef: float = 0.25,
        dist_scale_km: float = 0.5,
        l2: float = 0.002,
        epochs: int = 9,
        eta0: float = 1.1,
        eta_decay: float = 0.08,
        utc_offset_hours: float = 9.0,
    ):
        self.n_poi = int(n_poi)
        self.n_user = int(n_user)
        self.n_cat_in = int(n_cat_in)
        self.bias_coef = float(bias_coef)
        self.poi_coef = float(poi_coef)
        self.cat_coef = float(cat_coef)
        self.hour_coef = float(hour_coef)
        self.dist_scale_km = float(dist_scale_km)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.eta0 = float(eta0)
        self.eta_decay = float(eta_decay)
        self.utc_offset_hours = float(utc_offset_hours)

        self.b = np.zeros((1, self.n_poi), dtype=np.float32)
        self.U = np.zeros((self.n_user, self.n_poi), dtype=np.float32)
        self.P = np.zeros((self.n_poi, self.n_poi), dtype=np.float32)
        self.C = np.zeros((self.n_cat_in, self.n_poi), dtype=np.float32)
        self.H = np.zeros((8, self.n_poi), dtype=np.float32)
        self.poi_xyz = np.zeros((self.n_poi, 3), dtype=np.float32)
        self.poi_xyz_valid = np.zeros((self.n_poi,), dtype=np.bool_)

    def set_poi_coords(self, xyz: np.ndarray, valid: np.ndarray) -> None:
        xyz = np.asarray(xyz, dtype=np.float32)
        valid = np.asarray(valid, dtype=np.bool_)
        if xyz.shape != (self.n_poi, 3) or valid.shape != (self.n_poi,):
            raise ValueError("poi xyz/valid shape mismatch")
        self.poi_xyz = xyz.copy()
        self.poi_xyz_valid = valid.copy()

    def _logits_one(self, ev: DepartEvent) -> np.ndarray:
        d = self.bias_coef * self.b[0].copy()
        uid = int(ev.uid)
        if 0 <= uid < self.n_user:
            d = d + self.U[uid]
        if ev.has_prev and ev.last_poi >= 0:
            d = d + self.poi_coef * self.P[int(ev.last_poi)]
            cat = int(ev.last_cat)
            if 0 <= cat < self.n_cat_in:
                d = d + self.cat_coef * self.C[cat]
            hb = int(ev.hour_bin) % 8
            d = d + self.hour_coef * self.H[hb]
            # distance penalty
            if ev.last_xyz is not None and np.isfinite(ev.last_xyz).all() and float(np.linalg.norm(ev.last_xyz)) > 1e-8:
                ok = self.poi_xyz_valid & np.isfinite(self.poi_xyz).all(axis=1)
                ok &= row_norm(self.poi_xyz) >= 1e-8
                dist = np.full(self.n_poi, 5.0, dtype=np.float64)
                dist[ok] = chord_rows(ev.last_xyz, self.poi_xyz[ok], EARTH_RADIUS_KM)
                dist[int(ev.last_poi)] = 0.0
                # The old scalar np.log1p and subtraction used float64.
                d = d - np.log1p(dist / self.dist_scale_km)
        return d.astype(np.float32, copy=False)

    def predict_queries(
        self,
        uids: np.ndarray,
        last_poi: np.ndarray,
        last_cat: np.ndarray,
        as_of: np.ndarray,
        last_xyz: np.ndarray,
        last_xyz_valid: np.ndarray,
    ) -> np.ndarray:
        """Batch predict D ∈ R^{B×V} from last-step fields."""
        bsz = int(uids.shape[0])
        out = np.zeros((bsz, self.n_poi), dtype=np.float32)
        for i in range(bsz):
            lp = int(last_poi[i])
            xyz = last_xyz[i] if bool(last_xyz_valid[i]) else None
            ev = DepartEvent(
                uid=int(uids[i]),
                y=0,
                weight=1.0,
                last_poi=lp,
                last_cat=int(last_cat[i]),
                hour_bin=tokyo_hour_bin(int(as_of[i]), self.utc_offset_hours),
                last_xyz=None if xyz is None else np.asarray(xyz, dtype=np.float32),
                has_prev=lp >= 0,
            )
            out[i] = self._logits_one(ev)
        return out

    def fit(self, events: list[DepartEvent], rng: np.random.Generator | None = None) -> dict:
        """AdaGrad on full-vocab CE for 9 epochs (doc §3.2)."""
        del rng  # deterministic given event order
        acc = self.new_accumulators()
        mean_loss = 0.0
        for epoch in range(self.epochs):
            eta = self.eta0 / (1.0 + self.eta_decay * epoch)
            loss = sum(self.update_event(ev, acc, eta) for ev in events)
            mean_loss = loss / max(1, len(events))
        return {"events": len(events), "epochs": self.epochs, "last_mean_nll": mean_loss}

    def new_accumulators(self):
        # Only updated rows need AdaGrad history. Eagerly filling P's accumulator
        # would allocate another V x V float matrix in each Bandung worker.
        width = self.n_poi

        def initial_row():
            return np.full(width, 0.25, dtype=np.float32)

        return tuple(defaultdict(initial_row) for _ in range(5))

    def update_event(self, ev: DepartEvent, acc, eta: float) -> float:
        """One full-vocabulary AdaGrad update, shared by offline fit and causal replay."""
        a_b, a_U, a_P, a_C, a_H = acc

        def _adagrad(theta, acc, grad, eta):
            acc += grad * grad
            theta -= eta * grad / np.sqrt(acc)

        logits = self._logits_one(ev)
        # stable softmax
        m = float(logits.max())
        ex = np.exp(logits - m)
        p = ex / ex.sum()
        y = int(ev.y)
        loss = -float(ev.weight) * float(np.log(max(p[y], 1e-12)))
        g = p.astype(np.float32)
        g[y] -= 1.0
        g *= float(ev.weight)

        # bias row
        gb = self.bias_coef * g + self.l2 * self.b[0]
        _adagrad(self.b[0], a_b[0], gb, eta)

        uid = int(ev.uid)
        if 0 <= uid < self.n_user:
            gu = g + self.l2 * self.U[uid]
            _adagrad(self.U[uid], a_U[uid], gu, eta)

        if ev.has_prev and ev.last_poi >= 0:
            gp = self.poi_coef * g + self.l2 * self.P[int(ev.last_poi)]
            _adagrad(self.P[int(ev.last_poi)], a_P[int(ev.last_poi)], gp, eta)
            cat = int(ev.last_cat)
            if 0 <= cat < self.n_cat_in:
                gc = self.cat_coef * g + self.l2 * self.C[cat]
                _adagrad(self.C[cat], a_C[cat], gc, eta)
            hb = int(ev.hour_bin) % 8
            gh = self.hour_coef * g + self.l2 * self.H[hb]
            _adagrad(self.H[hb], a_H[hb], gh, eta)
        # distance term is non-parametric
        return loss

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            b=self.b,
            U=self.U,
            P=self.P,
            C=self.C,
            H=self.H,
            poi_xyz=self.poi_xyz,
            poi_xyz_valid=self.poi_xyz_valid,
            meta=np.array(
                [
                    self.n_poi,
                    self.n_user,
                    self.n_cat_in,
                    self.bias_coef,
                    self.poi_coef,
                    self.cat_coef,
                    self.hour_coef,
                    self.dist_scale_km,
                    self.utc_offset_hours,
                ],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "DepartModel":
        blob = np.load(Path(path), allow_pickle=False)
        meta = blob["meta"]
        model = cls(
            n_poi=int(meta[0]),
            n_user=int(meta[1]),
            n_cat_in=int(meta[2]),
            bias_coef=float(meta[3]),
            poi_coef=float(meta[4]),
            cat_coef=float(meta[5]),
            hour_coef=float(meta[6]),
            dist_scale_km=float(meta[7]),
            utc_offset_hours=float(meta[8]),
        )
        model.b = blob["b"].astype(np.float32)
        model.U = blob["U"].astype(np.float32)
        model.P = blob["P"].astype(np.float32)
        model.C = blob["C"].astype(np.float32)
        model.H = blob["H"].astype(np.float32)
        model.poi_xyz = blob["poi_xyz"].astype(np.float32)
        model.poi_xyz_valid = blob["poi_xyz_valid"].astype(np.bool_)
        return model
