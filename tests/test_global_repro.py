"""Reference checks that can also run on a machine without a GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

lgb = pytest.importorskip("lightgbm")
pytest.importorskip("pybind11")
pytest.importorskip("pandas")
from scripts.global_history import build, parse_args
from scripts.global_repro import report, validate

build()
from src.city_branch.global_device import TorchForest, resolve_device
from src.city_branch.global_history import NAMES, TRAIN_DEFAULTS, fit, training_queries
from src.city_branch.global_blend import Ballot, blend
from src.data.global_replay import ROOT, REVISIONS, PARTS


def config(name):
    return ["--config", str(ROOT / "configs/global" / f"{name}.yaml")]


def test_defaults_and_overrides():
    a = parse_args(
        config("replay") + ["--cities", "beijing", "--device", "cpu", "--chunk-rows", "33"]
    )
    assert a.device == "cpu" and a.chunk_rows == 33 and a.cities == ["beijing"]
    assert a.models == Path("SURD_POI_GlobalHistory/models") and a.modes == ["all_target"]
    assert not a.tune_test
    assert set(json.loads((ROOT / a.frozen).read_text())) == set(REVISIONS)
    b = parse_args(config("train"))
    assert b.training == TRAIN_DEFAULTS and b.models is None and b.train_device == "cpu"
    c = parse_args(["--out", "experiment"])
    assert c.device == "cpu" and len(c.modes) == 4


def test_reject_typo(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("deivce: cpu\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(p)])


def test_frozen_or_tuned():
    a = parse_args(config("replay") + ["--tune-test"])
    with pytest.raises(ValueError, match="frozen"):
        validate(a, ["beijing"], PARTS)


def test_explicit_cuda_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError):
        resolve_device("cuda:0")
    with pytest.raises(ValueError):
        resolve_device("cuda:-1")


def test_duplicate_output_guard(tmp_path):
    a = parse_args(config("train") + ["--out", str(tmp_path)])
    with pytest.raises(FileExistsError):
        validate(a, ["beijing"], PARTS)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_torch_matches_raw_lightgbm(device):
    x = np.random.default_rng(42).normal(size=(384, len(NAMES))).astype("f")
    x[::7, ::3] = np.nan
    g = np.full(96, 4)
    y = np.tile([1, 0, 0, 0], 96).astype("f")
    model = fit(x, g, y, trees=6, num_leaves=5, min_data_in_leaf=3)
    assert model.num_trees() == 6
    x[::11] = np.nan
    x[1::11] = 0.0
    ref = model.predict(x, raw_score=True, num_threads=1)
    test = TorchForest(model, device, chunk_rows=27)
    assert str(test.roots.device) == device
    np.testing.assert_array_equal(test.predict(x), ref)


def test_train_sample_reproducible():
    a = {"q": np.arange(60), "part": np.arange(60) % 3}
    q = training_queries(a, 6)
    assert len(q) == 6 and np.all(a["part"][q] == 0)
    np.testing.assert_array_equal(q, training_queries(a, 6, 0))
    assert not np.array_equal(q, training_queries(a, 6, 1))


def test_frozen_never_fits_test(tmp_path, monkeypatch):
    def fail(*args):
        pytest.fail("unexpected selection")

    monkeypatch.setattr(Ballot, "fit", fail)
    prior = np.array([[5, 6, 7, 8, 9]])
    for split in ("validation", "test"):
        np.savez(
            tmp_path / f"all_target_{split}.npz",
            key_hash=split,
            y=np.array([1]),
            top=np.array([[1, 2, 3, 4, 5]]),
            scores=np.array([[5.0, 4.0, 3.0, 2.0, 1.0]]),
        )
    np.savez(tmp_path / "old.npz", test_hash="test", test_test=prior, test_val=prior)
    p = {s: dict(first=[w, 1.0], rest=[w, 1.0]) for s, w in (("val", 0.0), ("test", 1.0))}
    result = blend(tmp_path, tmp_path / "old.npz", frozen=p)
    assert result["val"]["blend"]["hits1"] == 0
    assert result["test"]["blend"]["hits1"] == 1


def test_reference_drift_is_an_error(tmp_path):
    f = tmp_path / "ref.csv"
    f.write_text("city,split,history,model,hits1\nx,test,all_target,all_target,5\n")
    with pytest.raises(ValueError, match="hits1"):
        report([dict(city="x", split="test", history="all_target", model="all_target", hits1=6)], f)
