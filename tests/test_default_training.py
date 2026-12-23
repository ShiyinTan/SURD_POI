"""End-to-end checks of the optional joint model on one device with one LightGBM scorer."""

import csv
import json

import numpy as np
import pytest
import yaml

pytest.importorskip("pybind11")
pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
from scripts.run_all import default_job
from scripts import train_route_attention as runner

runner.build()
from src.data.global_replay import REVISIONS
from src.model.route_attention import RouteAttention


def test_default_profile_and_legacy_dispatch():
    assert default_job([]) == []
    assert default_job(["--setting", "base"]) is None
    assert default_job(["--synthetic", "--cities", "beijing"]) is None
    assert default_job(["--worker"]) is None
    assert default_job(["--setting", "popularity"]) is None
    assert default_job(["--setting", "joint", "--cities", "beijing"]) == [
        "--cities",
        "beijing",
        "--config",
        str(runner.DEFAULT_CONFIG),
    ]
    assert default_job(["--config", str(runner.ROOT / "configs/beijing/base.yaml")]) is None
    _, cfg, cities = runner.parse_options([])
    assert cities == sorted(REVISIONS) and len(cities) == 15
    assert cfg["model"] == "surd_xattn_lightgbm" and cfg["history"] == "all_target"
    assert cfg["train_limit"] == 0 and cfg["fast_xattn"] and cfg["candidates"] == 32
    assert cfg["device"] == "auto" and cfg["remove_unseen_user_poi"]
    assert cfg["tree"].endswith("/all_target.txt") and "lightgbm_controls" not in cfg
    for city in cities:
        c = runner.resolved_profile(city, cfg)
        assert c["fast_xattn"] and c["epochs"] == 8 and c["lr"] == 0.002
        assert c["select_by"] == "val" and c["test_context"] == "causal_all"
        model = RouteAttention(c, dict(n_users=4, n_poi=10, n_poi_in=12, n_category_in=8))
        assert model.net.blocks.packed_xattn and model.net.surd_moe is not None


def test_single_device_and_serial_cities():
    _, cfg, cities = runner.parse_options(
        ["--cities", "beijing,tokyo", "bandung", "--gpu", "2", "--train-limit", "8192"]
    )
    assert cities == ["beijing", "tokyo", "bandung"]
    assert cfg["device"] == "cuda:2" and cfg["train_limit"] == 8192
    with pytest.raises(SystemExit):
        runner.parse_options(["--gpus", "0,1,2,3"])
    with pytest.raises(SystemExit):
        runner.parse_options([], evaluation=True)


@pytest.mark.parametrize(
    "bad",
    [
        {"lightgbm_controls": ["all_target"]},
        {"history": "train_target"},
        {"remove_unseen_user_poi": False},
        {"fast_xattn": "true"},
        {"scales": [0]},
    ],
)
def test_reject_invalid_joint_settings(tmp_path, bad):
    custom = tmp_path / "bad.yaml"
    custom.write_text(yaml.safe_dump(bad))
    with pytest.raises(SystemExit):
        runner.parse_options(["--config", str(custom)])


def test_joint_single_tree_resume_and_reload(tmp_path, monkeypatch):
    out = tmp_path / "run"
    args = [
        "--cities",
        "beijing",
        "--device",
        "cpu",
        "--raw",
        str(runner.ROOT / "replay_data"),
        "--epochs",
        "1",
        "--cache",
        str(tmp_path / "cache"),
        "--out",
        str(out),
    ]
    runner.main(args)
    report = json.loads((out / "beijing/report.json").read_text())
    assert report["fast_xattn"] and report["train_drawn"] == 400 and report["train_used"] == 219
    assert report["tree"]["n"] == report["joint"]["n"] == 75
    assert len(report["training"]) == 1 and report["scale"] > 0
    table = list(csv.DictReader((out / "metrics.csv").open()))
    assert {x["mode"] for x in table} == {"tree", "joint"}
    assert all(x["history"] == "all_target" for x in table)
    assert report["retrieval"] == dict(max_candidates=32, covered=59, missed=16, n=75)
    with np.load(out / "beijing/predictions.npz") as data:
        assert data["ids"].shape == (75, 32)
        assert int((data["ids"] == data["y"][:, None]).any(1).sum()) == 59
        scores = data["tree"] + float(data["scale"]) * data["residual"]
        expected = np.take_along_axis(
            data["ids"], np.argsort(-scores, axis=1, kind="stable")[:, :5], axis=1
        )
        np.testing.assert_array_equal(expected, data["top"])
    with pytest.raises(ValueError, match="different run"):
        runner.main(args + ["--resume", "--train-limit", "10"])

    def fail(*args, **kwargs):
        pytest.fail("cache or checkpoint was not reused")

    monkeypatch.setattr(runner, "fit_epoch", fail)
    monkeypatch.setattr("src.data.attention_cache.retrieve", fail)
    runner.main(args + ["--resume"])
    replay = tmp_path / "reload"
    runner.main(
        ["--checkpoint", str(out), "--device", "cpu", "--out", str(replay)], evaluation=True
    )
    assert (out / "metrics.csv").read_bytes() == (replay / "metrics.csv").read_bytes()
    monkeypatch.setattr(runner, "run_city", fail)
    runner.main(args + ["--resume"])


def test_replaying_old_run_does_not_restore_extra_controls(tmp_path):
    (tmp_path / "beijing").mkdir()
    (tmp_path / "beijing" / "best.pt").touch()
    meta = dict(
        cities=["beijing"],
        config={"lightgbm_controls": ["train_prefix", "train_target", "all_prefix"]},
    )
    (tmp_path / "run.json").write_text(json.dumps(meta))
    _, cfg, cities = runner.parse_options(["--checkpoint", str(tmp_path)], evaluation=True)
    assert cities == ["beijing"]
    assert "lightgbm_controls" not in cfg and cfg["history"] == "all_target"
