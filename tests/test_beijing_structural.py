"""Structural climb helpers and autogen on top bases."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from src.data.features import Batch
from src.model.structural import (
    ModelEMA,
    ModelSWA,
    augment_trajectory,
    hard_negative_loss,
    info_nce,
    multitask_aux_loss,
)


def _toy_batch(n=4, length=5):
    poi = torch.randint(1, 8, (n, length))
    cat = torch.randint(1, 5, (n, length))
    time = torch.randn(n, length, 6)
    loc = torch.randn(n, length, 8)
    valid = torch.ones(n, length, dtype=torch.bool)
    valid[:, -1] = False
    uid = torch.arange(n)
    as_of = torch.ones(n, dtype=torch.long) * 3600 * 10
    y = torch.randint(0, 8, (n,))
    origin = torch.zeros(n, length, dtype=torch.long)
    return Batch(poi, cat, time, loc, valid, uid, [str(i) for i in range(n)], as_of, y, "beijing", origin=origin)


class StructuralHelpersTests(unittest.TestCase):
    def test_traj_aug_modes_preserve_batch_shape(self) -> None:
        batch = _toy_batch()
        for mode in ("mask", "crop", "reorder", "dropout"):
            out = augment_trajectory(batch, mode, p=0.2)
            self.assertEqual(out.poi.shape, batch.poi.shape)
            self.assertTrue(out.valid.any())

    def test_info_nce_finite(self) -> None:
        a = torch.randn(8, 16)
        p = a + 0.01 * torch.randn(8, 16)
        loss = info_nce(a, p, temperature=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_ema_update_moves_shadow(self) -> None:
        model = torch.nn.Linear(4, 2)
        ema = ModelEMA(model, decay=0.5)
        before = {k: v.clone() for k, v in ema.shadow.items()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update(model)
        changed = False
        for k, v in ema.shadow.items():
            if not torch.allclose(v, before[k]):
                changed = True
        self.assertTrue(changed)

    def test_swa_averages(self) -> None:
        model = torch.nn.Linear(4, 2)
        swa = ModelSWA(model)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(2.0)
        swa.update(model)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(4.0)
        swa.update(model)
        for v in swa.shadow.values():
            self.assertTrue(torch.allclose(v, torch.full_like(v, 3.0)))

    def test_hard_neg_off_by_default(self) -> None:
        logits = torch.randn(4, 10)
        labels = torch.tensor([1, 2, 3, 0])
        self.assertEqual(float(hard_negative_loss(logits, labels, weight=0.0)), 0.0)
        loss = hard_negative_loss(logits, labels, k=3, weight=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_multitask_aux_default_zero(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.aux_cat_weight = 0.0
                self.aux_loc_weight = 0.0
                self.aux_time_weight = 0.0
                self.aux_cat_head = None
                self.aux_loc_head = None
                self.aux_time_head = None

        batch = _toy_batch()
        query = torch.randn(batch.poi.shape[0], 8)
        loss = multitask_aux_loss(M(), query, batch)
        self.assertEqual(float(loss), 0.0)

    def test_multitask_aux_time_head(self) -> None:
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.aux_cat_weight = 0.0
                self.aux_loc_weight = 0.0
                self.aux_time_weight = 0.2
                self.aux_cat_head = None
                self.aux_loc_head = None
                self.aux_time_head = torch.nn.Linear(8, 24)

        batch = _toy_batch()
        query = torch.randn(batch.poi.shape[0], 8)
        loss = multitask_aux_loss(M(), query, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)


class StructuralAutogenTests(unittest.TestCase):
    def test_structural_batch_on_top_bases_seed0_hyper_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "configs" / "beijing"
            results = root / "results" / "beijing"
            cfg.mkdir(parents=True)
            results.mkdir(parents=True)
            (cfg / "bjt-knn-distancekm-7p0.yaml").write_text(
                "seed: 0\nlr: 0.0028\nuse_knn: true\ndistance_km: 7.0\n",
                encoding="utf-8",
            )
            (cfg / "bjt-1p0em5-lr-0p0028.yaml").write_text(
                "seed: 0\nlr: 0.0028\nweight_decay: 1.0e-5\n",
                encoding="utf-8",
            )
            (results / "climb_history.csv").write_text(
                "timestamp,setting,status,protocol,test_acc@1,test_acc@5,test_ndcg@5\n"
                "t,bjt-knn-distancekm-7p0,ok,sthgcn,0.4545,0.5455,0.4994\n"
                "t,bjt-1p0em5-lr-0p0028,ok,sthgcn,0.4545,0.54,0.49\n",
                encoding="utf-8",
            )
            sys.modules.pop("scripts.beijing_climb_autogen", None)
            import scripts.beijing_climb_autogen as ag

            importlib.reload(ag)
            with (
                mock.patch.object(ag, "ROOT", root),
                mock.patch.object(ag, "CFG", cfg),
                mock.patch.object(ag, "RESULTS", results),
                mock.patch.object(ag, "CLIMB", results / "climb_history.csv"),
            ):
                bases = ag.pick_top_bases("train", n=10)
                created = ag.generate_never_dry("train", max_new=40)
                from collections import Counter

                counts = Counter()
                for name in created:
                    hit = None
                    for fam, recipes in ag.STRUCTURAL_FAMILIES.items():
                        if any(name.endswith(tag) or f"-{tag}" in name for tag, _ in recipes):
                            hit = fam
                            break
                    counts[hit or "其他"] += 1
            self.assertGreaterEqual(len(bases), 2)
            self.assertTrue(created)
            hyper = [n for n in created if n.startswith("bjt-h-")]
            self.assertLessEqual(len(hyper) / max(len(created), 1), 0.15)
            for needed in ("对比学习", "数据增强", "蒸馏/EMA/SWA", "标签平滑/采样", "多任务辅助头"):
                self.assertGreater(counts.get(needed, 0), 0, msg=f"missing {needed} in {dict(counts)}")
            pri = sum(counts.get(f, 0) for f in ag.PRIORITY_FAMILIES)
            self.assertGreaterEqual(pri, len(created) // 3, msg=f"priority share too low: {dict(counts)}")
            for name in created:
                text = (cfg / f"{name}.yaml").read_text(encoding="utf-8")
                self.assertIn("seed: 0", text)


if __name__ == "__main__":
    unittest.main()
