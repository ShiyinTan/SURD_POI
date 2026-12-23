"""Full-vocabulary S_PPT with query residuals and a single LightGBM branch."""

import torch
from torch import nn

from src.model.full_tree import FullTree, Links, pack


class SURDPPTLightGBM(nn.Module):
    """Inference after fitting each branch. Use a new stream for each chronological pass."""

    def __init__(self, neural, tree_string, beta):
        super().__init__()
        if not neural.net.blocks.seq_xattn.query_residual:
            raise ValueError("This model requires gated query residuals")
        self.neural = neural
        self.tree = FullTree(tree_string)
        self.beta = float(beta)

    @staticmethod
    def stream(events, data):
        if getattr(data, "sparse", None) is not None:
            return None
        return Links(events, data.output_ids.cpu().numpy())

    @staticmethod
    def fuse(ppt, tree, beta):
        return ppt + beta * tree

    @torch.inference_mode()
    def forward(
        self, batch, data, ix, sid, width, links, queries, *, drop_cross=False, return_parts=False
    ):
        if self.training:
            raise ValueError("fit the two branches first, then use eval()")
        signals = self.neural.net.candidate_signals
        features = list(data.signals.features(ix, batch, width, signals))
        ppt = self.neural(batch, data, ix, sid, width, drop_cross=drop_cross, features=features)
        keys = pack(features, data, ix, batch, links, queries)
        tree = torch.as_tensor(self.tree.predict(keys), device=ppt.device)
        if return_parts:
            return ppt, tree
        return self.fuse(ppt, tree, self.beta)
