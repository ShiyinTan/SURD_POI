"""Stage-specific observation tapes and sparse features for full-dictionary PPT-17."""

from collections import defaultdict
from array import array
import numpy as np
import torch

from src.data.ppt_full import FullRows, build_city, read_events
from src.model.full_tree import Links, SHIFT

DENSE = (
    "popularity",
    "user_popularity",
    "user_category",
    "repeat",
    "distance",
    "knn",
    "cat_cat_transition",
    "same_cat",
)
SPARSE = ("same", "age", "user_hour", "user_share", "user_direct", "direct", "direct_share", "back")
NAMES = DENSE + SPARSE


class SparseSignals:
    """CSR of the nonzero personal and transition statistics. No shortlist."""

    def __init__(self, events, outputs, queries, device):
        links = Links(events, outputs)
        starts = np.zeros(len(queries), np.int64)
        widths = np.empty_like(starts)
        indices = array("i")
        values = array("q")
        for r in np.argsort(events["t"][queries], kind="stable"):
            row = defaultdict(int)
            links.add([row], [queries[r]])
            starts[r] = len(indices)
            indices.extend(row.keys())
            values.extend(row.values())
            widths[r] = len(row)
        self.widths = widths
        self.starts = torch.as_tensor(starts, device=device)
        self.counts = torch.as_tensor(widths, device=device)
        self.col = torch.as_tensor(np.r_[np.asarray(indices), 0], device=device)
        self.bits = torch.as_tensor(np.r_[np.asarray(values), 0], device=device)
        self.shift = torch.tensor([SHIFT[k] for k in SPARSE], device=device)
        self.mask = torch.tensor([1] + [15] * 7, device=device)

    def gather(self, ix, width):
        offset = torch.arange(width, device=ix.device)
        pos = (self.starts[ix, None] + offset).masked_fill(offset >= self.counts[ix, None], -1)
        return self.col[pos].long(), self.bits[pos]

    def decode(self, packed):
        raw = ((packed[..., None] >> self.shift) & self.mask).float()
        # Never seen maps to zero. Age codes increase with elapsed time.
        x = raw.log1p()
        x[..., 0] = raw[..., 0]
        x[..., 1] = -raw[..., 1] / 4
        return x


class StageRows(FullRows):
    def __init__(self, path, city, device, max_history, phase):
        super().__init__(path, city, device, max_history, phase=phase)
        self.path = path
        self.phase = phase
        a = read_events(path)
        self.rows = (self.train, self.val, self.test)[phase]
        # A category in Val/Test must not change the Train vocabulary size, IDs or seed.
        train_categories = np.unique(a["c"][a["part"] == 0])
        remap = np.ones(len(a["raw_cat"]), np.int64)
        remap[train_categories] = np.arange(len(train_categories)) + 2
        self.cat = torch.as_tensor(remap[a["c"]], device=device)
        self.sizes["n_category_in"] = len(train_categories) + 2
        self.last_category = torch.as_tensor(a["c"][self.q_np - 1], device=device)
        self.true_length = torch.as_tensor(a["slot"][self.q_np], device=device)
        self.sparse = None

    def prepare_sparse(self):
        if self.sparse is None:
            self.sparse = SparseSignals(
                read_events(self.path),
                self.output_ids.cpu().numpy(),
                self.q_np[self.rows],
                self.device,
            )

    def batches(self, rows, size, training=False):
        if not np.array_equal(rows, self.rows):
            raise ValueError("wrong phase for this observation tape")
        for local, ix, b, sid, width in super().batches(rows, size, training):
            b.raw_last_category = self.last_category[ix, None]
            if self.sparse is not None:
                b.sparse_width = int(self.sparse.widths[local].max())
                b.sparse_row = torch.as_tensor(local, device=self.device)
            yield local, ix, b, sid, width


def stage(city, cfg, profile, phase):
    through = phase if cfg["history"] == "train_isolated" else 2
    path = build_city(city, cfg["raw"], cfg["cache"], through)
    return StageRows(path, city, cfg["device"], profile["max_history"], phase)
