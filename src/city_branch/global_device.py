"""Device selection and raw-score inference for the numerical route trees."""

import os
import numpy as np
import torch


def resolve_device(spec):
    if spec == "auto":
        spec = "cuda:0" if torch.cuda.is_available() else "cpu"
    if spec == "cpu":
        return "cpu"
    if spec == "cuda":
        spec = "cuda:0"
    if not isinstance(spec, str) or not spec.startswith("cuda:") or not spec[5:].isdigit():
        raise ValueError("device must be cpu, auto, cuda or cuda:N")
    index = int(spec[5:])
    detail = (
        f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
    )
    if torch.version.cuda is None:
        raise RuntimeError(
            f"CPU-only PyTorch ({detail}). Run bash scripts/setup_replay.sh cuda ppt "
            "and use .venv-ppt-cu126/bin/python for full PPT, or use the replay environment."
        )
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(
            f"{spec} unavailable ({detail}, visible={torch.cuda.device_count()}). "
            "Check nvidia-smi inside this environment. After masking one GPU use cuda:0."
        )
    # Check execution as well as driver visibility, including CUDA architecture support.
    if (torch.ones(1, device=spec, dtype=torch.float64) + 1).item() != 2:
        raise RuntimeError(f"CUDA arithmetic failed on {spec}")
    print(f"{spec} {torch.cuda.get_device_name(index)} ({detail})", flush=True)
    return spec


def probe_cuda_training(device):
    """The native LightGBM CUDA learner is separate from torch scoring."""
    import lightgbm as lgb

    from src.city_branch.global_history import fit, NAMES

    x = np.random.default_rng(0).normal(size=(256, len(NAMES))).astype("f")
    groups = np.full(64, 4, dtype=int)
    y = np.tile([1.0, 0.0, 0.0, 0.0], 64).astype("f")
    try:
        fit(x, groups, y, trees=2, train_device=device)
    except lgb.basic.LightGBMError as exc:
        raise RuntimeError(
            "Native LightGBM CUDA training failed. Use --train-device cpu "
            "to reproduce the reference or build LightGBM with USE_CUDA=ON. "
            f"Original error: {exc}"
        ) from exc


class TorchForest:
    """Evaluate a scalar LightGBM forest on a device, traversing rows and trees in parallel.

    Only numeric splits with the missing modes found in these models are supported.
    Self-loops keep short paths at the correct leaf until the deepest path finishes.
    """

    def __init__(self, booster, device, chunk_rows=8192):
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        self.device = device
        self.chunk_rows = chunk_rows
        self.reference = booster
        self.checked = False
        dump = booster.dump_model()
        if dump["num_tree_per_iteration"] != 1 or dump["average_output"]:
            raise ValueError("expected scalar additive trees")
        nodes = []
        self.depth = 0

        def visit(node, level):
            i = len(nodes)
            nodes.append(None)
            if "leaf_value" in node:
                if node.get("leaf_coeff"):
                    raise ValueError("linear leaves unsupported")
                self.depth = max(self.depth, level)
                nodes[i] = (0, 0.0, False, False, i, i, node["leaf_value"])
            else:
                if node["decision_type"] != "<=" or node["missing_type"] not in ("None", "NaN"):
                    raise ValueError("unsupported split, run with --device cpu")
                left = visit(node["left_child"], level + 1)
                right = visit(node["right_child"], level + 1)
                nodes[i] = (
                    node["split_feature"],
                    node["threshold"],
                    node["missing_type"] == "NaN",
                    node["default_left"],
                    left,
                    right,
                    0.0,
                )
            return i

        roots = [visit(tree["tree_structure"], 0) for tree in dump["tree_info"]]
        self.roots = torch.tensor(roots, dtype=torch.long, device=device)
        self.table = tuple(torch.as_tensor(np.asarray(v), device=device) for v in zip(*nodes))

    @torch.inference_mode()
    def predict(self, x):
        if x.ndim != 2 or x.shape[1] != self.reference.num_feature():
            raise ValueError("feature shape mismatch")
        feature, threshold, missing, default_left, left, right, value = self.table
        scores = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), self.chunk_rows):
            block = x[start : start + self.chunk_rows]
            data = torch.as_tensor(block, dtype=torch.float64, device=self.device)
            pos = self.roots.expand(len(block), -1)
            for _ in range(self.depth):
                v = data.gather(1, feature[pos])
                # LightGBM treats a NaN on a 'None' split as numerical zero.
                nan = torch.isnan(v)
                go_left = torch.where(
                    nan & missing[pos],
                    default_left[pos],
                    torch.where(nan, 0.0, v) <= threshold[pos],
                )
                pos = torch.where(go_left, left[pos], right[pos])
            # Preserve the CPU tree addition order, including close ties at top-k.
            leaves = value[pos].cpu().numpy()
            z = np.cumsum(leaves, axis=1, dtype=np.float64)[:, -1]
            if not self.checked:
                ref = self.reference.predict(block, raw_score=True, num_threads=1)
                np.testing.assert_allclose(
                    z, ref, rtol=0, atol=1e-12, err_msg="tensor and LightGBM raw scores differ"
                )
                self.checked = True
                print(f"{self.device} raw-score parity OK ({len(block)} rows)", flush=True)
            scores[start : start + len(block)] = z
        return scores
