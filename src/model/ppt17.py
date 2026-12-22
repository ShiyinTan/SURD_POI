"""Full softmax with sixteen query-dependent POI feature weights and a singleton flag."""

import torch
from torch import nn
from src.data.ppt17 import DENSE, NAMES
from src.model.ppt_full import FullPPT
from src.model.logit_fuse import normalize_scores


class PPT17(FullPPT):
    def __init__(self, cfg, sizes, *, dynamic):
        super().__init__(cfg, sizes)
        self.net.logit_fuse.requires_grad_(False)
        self.net.candidate_signals.requires_grad_(False)
        self.base = nn.Parameter(torch.tensor(cfg["stat_init"], dtype=torch.float32))
        if self.base.shape != (len(NAMES),):
            raise ValueError("expected 16 POI-dependent weights")
        self.log_gain = nn.Parameter(torch.tensor(float(cfg["neural_gain"])).log())
        self.stat_set = str(cfg.get("stat_set", "all") or "all").lower()
        if self.stat_set not in {"all", "first7", "new"}:
            raise ValueError("stat_set must be all, first7, or new")
        mask = torch.ones(len(NAMES))
        if self.stat_set == "first7":
            mask[7:] = 0
        elif self.stat_set == "new":
            mask[:7] = 0
        self.register_buffer("stat_mask", mask)
        self.controller = None
        if dynamic:
            hidden = cfg["controller_hidden"]
            self.controller = nn.Sequential(
                nn.Linear(self.net.history_dim + self.net.user_dim + 2, hidden),
                nn.SiLU(),
                nn.Linear(hidden, len(NAMES)),
            )
            # Start at exactly the static model.
            nn.init.zeros_(self.controller[-1].weight)
            nn.init.zeros_(self.controller[-1].bias)

    def coefficients(self, query, length):
        if self.controller is None:
            return (self.base * self.stat_mask).expand(len(length), -1)
        # query = 256 SURD-gated block coordinates plus 32 gated user coordinates.
        meta = torch.stack([length.float().log1p(), (length == 1).float()], 1)
        return (self.base + self.controller(torch.cat([query, meta], 1))) * self.stat_mask

    def forward(self, batch, data, ix, sid, width, *, drop_cross=False, features=None):
        a, q = self.neural_logits(batch, data, sid, drop_cross)
        w = self.coefficients(q, data.true_length[ix])
        if not self.training:
            batch.stat_weights = w.detach()
        z = self.log_gain.exp() * normalize_scores(a, "zscore")
        if features is None:
            features = data.signals.features(ix, batch, width, self.net.candidate_signals)
        for name, x in features:
            j = DENSE.index(name)
            z = z + w[:, j : j + 1] * x
        s = data.signals
        same = (s.category == batch.raw_last_category) & (s.category_time < s.time[ix, None])
        z = z + w[:, 7:8] * same
        if batch.sparse_width:
            cols, bits = data.sparse.gather(batch.sparse_row, batch.sparse_width)
            x = data.sparse.decode(bits)
            extra = torch.bmm(x, w[:, len(DENSE) :, None]).squeeze(2)
            z = z.scatter_add(1, cols, extra)
        return z
