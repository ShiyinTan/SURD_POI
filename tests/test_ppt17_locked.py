"""Small guards for the locked neural run, without an external model or data download."""

import json
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.global_history import build
from scripts.ppt17_locked import CONFIG, REF, digest, load_spec, mix, validate_data, ROOT
from scripts.train_route_attention import DYNAMIC_CONFIG, parse_options
from scripts.train_ppt17 import profile_for
from src.model.ppt17_field import compress, Field, objective
from src.model.ppt_full import route_name


def test_loss_and_gradient_match_full_softmax():
    # Row 0 has an off-support label, row 1 no support at all, row 2 no background.
    rng = np.random.default_rng(8)
    torch.manual_seed(0)
    field = Field()
    mass = rng.uniform(0.03, 2.0, (3, 9)).astype("f")
    row = np.array([0, 0] + [2] * 9)
    col = np.array([2, 6] + list(range(9)))
    feat = rng.integers(-16, 32, (len(row), 136), dtype=np.int8)
    y = np.array([7, 6, 1])
    args = compress(mass.copy(), row, col, feat, y)
    fast = objective(field, args)
    expected = torch.from_numpy(mass).log()
    expected[row, col] += field(torch.from_numpy(feat))
    dense = F.cross_entropy(expected, torch.from_numpy(y))
    torch.testing.assert_close(fast, dense)
    for a, b in zip(
        torch.autograd.grad(fast, field.parameters()),
        torch.autograd.grad(dense, field.parameters()),
        strict=True,
    ):
        torch.testing.assert_close(a, b)


def test_unspecialized_poi_can_win():
    p = torch.zeros(1, 20)
    p[0, 19] = 40.0
    z = mix(
        p,
        torch.zeros_like(p),
        [0],
        [1],
        torch.tensor([2.0]),
        torch.tensor([True]),
        [0.2, 1.0, 0.25],
    )
    assert z.shape == p.shape and z.argmax() == 19 and float(z[0, 1]) == 2.25


def test_history_support_has_no_budget_and_ties_are_invisible():
    pytest.importorskip("pybind11")
    build()
    from src.city_branch._global_stream import Stream

    def emit(changed):
        # More than 100 distinct historical POIs, no GPS proximity, no edges.
        n = 150
        tape = np.zeros((n, 7), dtype=np.int64)
        tape[:, 0] = 1000 + np.arange(n)
        tape[:, 2] = np.arange(n)
        tape[:, 4] = np.arange(n)
        tape[148:, 2] = changed
        stream = Stream(tape, np.full((n, 3), np.nan), np.arange(n), n)
        return stream.field_batch(np.array([147]), np.array([1148]), np.arange(n))

    a, b = emit(0), emit(1)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_equal(x, y)
    np.testing.assert_array_equal(a[0], np.arange(148))
    assert a[3][0] == 148 and a[4].shape == (1, 150) and (a[4] > 0).all()


def test_route_off_and_ignored_settings(tmp_path):
    path = tmp_path / "switch.yaml"

    def parse(text):
        path.write_text(text)
        return parse_options(["--config", str(path)], default_config=DYNAMIC_CONFIG)[1]

    cfg = parse("surd_route: off\nlambda_surd: 0\n")
    assert cfg["surd_route"] == route_name(False) == "off"
    for variant in ("original", "gated", "static", "dynamic"):
        assert profile_for("beijing", cfg, variant)["surd_route"] == "off"
    for invalid in (
        "surd_route: on",
        "surd_route: null",
        "stat_set: false",
        "model: ppt17_original\nstat_set: new",
        "model: ppt17_warm\njoint_controller_lr: 0.01",
    ):
        with pytest.raises(SystemExit):
            parse(invalid)


def test_reference_manifest_is_consistent():
    spec = load_spec()
    ref = json.loads(REF.read_text())
    assert ref["config_sha256"] == digest(CONFIG)
    assert len(spec["cities"]) == 8 and spec["cities"].keys() == ref["cities"].keys()
    validate_data(spec, ["beijing"], ROOT / "replay_data")
    for city, info in spec["cities"].items():
        score = ref["cities"][city]["test"]["test_tuned"]
        chosen = ref["cities"][city]["test"]["validation"]
        assert info["test_tuned"] == score["params"]
        assert info["validation"] == chosen["params"]
        assert info["selected"] == ref["cities"][city]["epochs"]
        assert all(score["beats"])
        assert score["n"] == ref["cities"][city]["test"]["ppt17"]["n"]
        assert (ROOT / "configs" / city / "ppt17.yaml").is_file()
