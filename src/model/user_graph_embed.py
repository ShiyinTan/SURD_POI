"""One LightGCN-style hop over as_of-causal user–user neighbors into lookup embeds.

Final user vector = own + learnable_scale * gamma * weighted_mean(neighbor embeds).
Cold users (no neighbors) fall back to own embedding unchanged. Requires
`user_mode: lookup` and an attached SignalIndex.
"""

import numpy as np
import torch
import torch.nn as nn


class UserGraphEmbed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.top_k = int(cfg.get("user_graph_embed_topk", 8))
        self.min_shared = int(cfg.get("user_graph_embed_min_shared", 2))
        self.gamma = float(cfg.get("user_graph_embed_gamma", 1.0))
        self.use_soft_user_graph = bool(cfg.get("use_soft_user_graph", False))
        self.soft_user_graph_temp = float(cfg.get("soft_user_graph_temp", 1.0) or 1.0)
        # Init 0 → identity at start (own embedding only).
        self.scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, batch, own_embedding, lookup_table, index):
        """Mix neighbor lookup rows into `own_embedding` [B, user_dim]."""
        device = own_embedding.device
        dtype = own_embedding.dtype
        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        uid = batch.uid.detach().cpu().numpy().astype(np.int64)
        neighbor_sum = torch.zeros_like(own_embedding)
        for i, (stamp, user) in enumerate(zip(as_of.tolist(), uid.tolist())):
            ids, weights = index.user_cf_neighbors(
                int(user),
                int(stamp),
                top_k=self.top_k,
                min_shared=self.min_shared,
                soft=self.use_soft_user_graph,
                soft_temp=self.soft_user_graph_temp,
            )
            if ids.size == 0:
                continue
            id_t = torch.as_tensor(ids, device=device, dtype=torch.long)
            w_t = torch.as_tensor(weights, device=device, dtype=dtype).unsqueeze(-1)
            neigh = lookup_table(id_t)
            neighbor_sum[i] = (neigh * w_t).sum(dim=0)
        # Cold users keep neighbor_sum=0 → identity (own embedding only).
        return own_embedding + self.scale * self.gamma * neighbor_sum
