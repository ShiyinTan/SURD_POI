"""Strict replay and from-scratch training of the eight-city PPT-17 neural experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from scripts import train_ppt17 as exp
from scripts.global_history import build
from scripts.train_ppt import full_ranking
from scripts.train_route_attention import save_json
from src.city_branch.global_device import resolve_device
from src.city_branch.global_history import metrics
from src.data.global_replay import PARTS
from src.data.ppt_full import build_city
from src.model.ppt17_field import COLUMNS, Field, backbone, compress, fields, fit_field

CONFIG = ROOT / "configs/global/ppt17_locked.json"
DEFAULTS = ROOT / "configs/global/ppt17.yaml"
REF = ROOT / "configs/global/ppt17_reference.json"
KEYS = ("acc1", "acc5", "ndcg5")
SHARED_KEYS = (
    "protocol",
    "remove_unseen_user_poi",
    "seed",
    "fast_xattn",
    "batch_size",
    "eval_batch_size",
    "controller_hidden",
    "neural_gain",
    "stat_init",
    "stat_set",
    "history",
    "weight_decay",
    "joint_controller_lr",
    "controller_lr",
    "controller_epochs",
)
BACKBONE_KEYS = ("model", "surd_route", "lambda_surd", "epochs", "lr", "stat_lr")
CITY_LOCK_KEYS = ("rounds", "selected", "validation", "test_tuned")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _same(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float(left) == float(right)
    return left == right


def city_config_path(city):
    return ROOT / "configs" / city / "ppt17.yaml"


def load_defaults():
    cfg = yaml.safe_load(DEFAULTS.read_text())
    if not isinstance(cfg, dict):
        raise ValueError("expected PPT-17 defaults")
    return cfg


def load_city_settings(city):
    path = city_config_path(city)
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError(f"expected city PPT-17 config: {path}")
    missing = [k for k in BACKBONE_KEYS + CITY_LOCK_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path} missing {missing}")
    return cfg


def load_spec():
    """Assemble the locked run from shared defaults and each city's own config."""
    lock = json.loads(CONFIG.read_text())
    defaults = load_defaults()
    shared = {k: defaults[k] for k in SHARED_KEYS}
    if not _same(shared, lock["shared"]):
        raise ValueError("PPT-17 defaults drifted from the locked shared settings")
    if not _same(defaults["field_epochs"], lock["field_epochs"]):
        raise ValueError("field_epochs drifted from the locked run")
    if not _same(defaults["alpha_grid"], lock["alpha_grid"]) or not _same(
        defaults["beta_grid"], lock["beta_grid"]
    ):
        raise ValueError("coefficient grid drifted from the locked run")
    spec = {
        "base": lock["base"],
        "pr86": lock["pr86"],
        "field_epochs": defaults["field_epochs"],
        "alpha_grid": list(defaults["alpha_grid"]),
        "beta_grid": list(defaults["beta_grid"]),
        "shared": shared,
        "cities": {},
    }
    for city, info in lock["cities"].items():
        city_cfg = load_city_settings(city)
        backbone = {k: city_cfg[k] for k in BACKBONE_KEYS}
        if not _same(backbone, info["backbone"]) or not _same(
            city_cfg["test_tuned"], info["test_tuned"]
        ):
            raise ValueError(f"{city} config drifted from the locked city settings")
        spec["cities"][city] = {
            "backbone": dict(info["backbone"]),
            "test_tuned": list(info["test_tuned"]),
            "validation": list(city_cfg["validation"]),
            "selected": dict(city_cfg["selected"]),
            "rounds": city_cfg["rounds"],
            "sthgcn": list(info["sthgcn"]),
            "sha256": list(info["sha256"]),
        }
    return spec


def validate_data(spec, cities, raw):
    for city in cities:
        for name, expected in zip(PARTS, spec["cities"][city]["sha256"], strict=True):
            path = raw / f"tab_{city}_{name}.parquet"
            if digest(path) != expected:
                raise ValueError(f"Input mismatch: {path}. Use the pinned replay_data files.")


def config(spec, city, args):
    c = spec["cities"][city]
    cfg = {
        **spec["shared"],
        **c["backbone"],
        "raw": str(args.raw),
        "cache": str(args.out / "cache"),
        "device": args.device,
    }
    if (
        cfg["history"] != "train_isolated"
        or not cfg["remove_unseen_user_poi"]
        or cfg["protocol"] != "sthgcn"
        or cfg["stat_set"] != "all"
        or cfg["model"] not in ("ppt17_dynamic", "ppt17_warm")
        or cfg["surd_route"] not in ("sample", "both")
    ):
        raise ValueError("Wrong experiment")
    return cfg


def train_shared(spec, args):
    """Only Train files enter this shared estimator. Discard each temporary shard after fitting."""
    cities = sorted(spec["cities"])
    batches = {}
    torch.set_num_threads(3)
    with TemporaryDirectory(dir=args.out) as tmp:
        for city in cities:
            path = build_city(city, args.raw, args.out / "cache", through=0)
            blocks = batches[city] = []
            for j, (_, *values) in enumerate(fields(path, 0)):
                p = Path(tmp) / f"{city}_{j}.pt"
                torch.save(compress(*values), p)
                blocks.append(torch.load(p, weights_only=True, mmap=True, map_location="cpu"))
            print(city, len(blocks), "Train batches", flush=True)
        epochs = spec["field_epochs"]
        fit_field(cities, batches, Path(tmp), epochs, args.device)
        state = torch.load(Path(tmp) / f"field-{epochs}.pt", weights_only=True, map_location="cpu")
    torch.save(state, args.out / "field.pt")
    return state


def train_local(city, cfg, out):
    profiles = exp.resolved_profile(city, cfg)
    first = next(iter(profiles.values()))
    train, val = (exp.stage(city, cfg, first, k) for k in (0, 1))
    states, log = {}, {}
    for name, profile in profiles.items():
        p = out / (name + ".pt")
        if name == "dynamic" and cfg["model"] == "ppt17_warm":
            log[name] = exp.fit_controller(city, cfg, profile, train, val, p, states["static"])
        else:
            log[name] = exp.fit_neural(city, cfg, name, profile, train, val, p)
        states[name] = torch.load(p, weights_only=True, map_location="cpu")
    save_json(out / "epochs.json", log)
    return exp.assemble(city, cfg, train, val, states)


def top_digest(top):
    return hashlib.sha256(np.asarray(top, dtype="<i8").tobytes()).hexdigest()


def mix(ppt, log_mass, row, col, delta, seen, params):
    alpha, beta, repeat = params
    z = ppt * alpha + log_mass * beta
    z[row, col] += delta + seen * repeat
    return z


@torch.inference_mode()
def evaluate(city, cfg, ck, field, phase, settings):
    data, ppt = backbone(city, cfg, ck, phase)
    phase_name = PARTS[phase]
    if phase == 1 and ck["val_key"] != data.keys[phase_name]:
        raise ValueError("Validation ledger drift")
    if ck.get("test_cache") and phase == 2 and ck["test_cache"] != data.path.name:
        raise ValueError("Test data drift")
    vocab = data.output_ids.cpu()
    y = data.labels.cpu()
    tops = {k: torch.empty((len(y), 5), dtype=torch.long) for k in settings}
    seen_rows = np.zeros(len(y), dtype=bool)
    for r, mass, row, col, x, gold in fields(data.path, phase):
        if (
            seen_rows[r].any()
            or not np.array_equal(gold, y[r].numpy())
            or mass.shape != (len(r), len(vocab))
        ):
            raise ValueError("Query / dictionary misalignment")
        seen_rows[r] = True
        p = ppt[r]
        delta = field(torch.from_numpy(x).to(cfg["device"])).cpu()
        seen = torch.from_numpy(x[:, COLUMNS["u_seen"]] > 0)
        log_mass = torch.from_numpy(np.log(mass))
        for k, params in settings.items():
            z = p if params is None else mix(p, log_mass, row, col, delta, seen, params)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite score")
            top, _ = full_ranking(z, y[r])
            tops[k][r] = vocab[top]
    if not seen_rows.all() or len(y) != data.audit[phase_name]["kept"]:
        raise ValueError("An eligible target was dropped")
    gold = vocab[y].numpy()
    result = {}
    for k, top in tops.items():
        m = metrics(gold, top.numpy())
        result[k] = dict(params=settings[k], **m, top5_sha256=top_digest(top))
    return (
        result,
        dict(y=gold, **{k: v.numpy() for k, v in tops.items()}),
        data.keys[phase_name],
        data.audit,
    )


def run(city, spec, args, field, ck=None):
    info = spec["cities"][city]
    cfg = config(spec, city, args)
    torch.set_num_threads(3 if city == "bandung" else 1)
    out = args.out / city
    out.mkdir()
    if ck is None:
        ck = train_local(city, cfg, out)
    exp.validate_checkpoint(city, cfg, ck, exp.resolved_profile(city, cfg))
    selected = {k: v["epoch"] for k, v in ck["models"].items()}
    if selected != info["selected"]:
        raise ValueError(f"{city} selected checkpoint {selected} != {info['selected']}")
    model = ck["models"]["dynamic"]
    if "tree" in ck or not torch.equal(model["state"]["stat_mask"], torch.ones(16)):
        raise ValueError("Wrong head or statistics mask")
    save_json(
        out / "effective.json",
        dict(config=cfg, profiles=exp.resolved_profile(city, cfg), lock=info),
    )
    # The control never inspects Test during coefficient selection.
    grid = {
        f"g{i}_{j}": [a, b, 0.0]
        for i, a in enumerate(spec["alpha_grid"])
        for j, b in enumerate(spec["beta_grid"])
    }
    val, _, val_key, _ = evaluate(city, cfg, ck, field, 1, grid)
    winner = max(grid, key=lambda k: exp.quality(val[k]))
    save_json(out / "validation.json", dict(winner=winner, grid=val))
    if not _same(grid[winner], info["validation"]):
        raise ValueError(f"{city} validation choice {grid[winner]} != {info['validation']}")
    options = dict(ppt17=None, validation=grid[winner], test_tuned=info["test_tuned"])
    test, arrays, test_key, audit = evaluate(city, cfg, ck, field, 2, options)
    np.savez_compressed(out / "predictions.npz", **arrays)
    for name, m in test.items():
        m["beats"] = [m[k] > b for k, b in zip(KEYS, info["sthgcn"], strict=True)]
        print(
            city,
            name,
            m["params"],
            *(f"{100*m[k]:.5f}" for k in KEYS),
            m["hits1"],
            m["hits5"],
            m["n"],
            m["beats"],
            flush=True,
        )
    result = dict(
        city=city,
        train_count=ck["train_used"],
        dictionary=len(ck["outputs"]),
        val_key=val_key,
        test_key=test_key,
        epochs={k: v["epoch"] for k, v in ck["models"].items()},
        sthgcn=info["sthgcn"],
        test=test,
    )
    save_json(out / "report.json", dict(**result, audit=audit, validation_winner=val[winner]))
    return result, ck


def main():
    spec = load_spec()
    ref = json.loads(REF.read_text())
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--raw", type=Path, default=ROOT / "replay_data")
    parser.add_argument("--cities", nargs="+", choices=sorted(spec["cities"]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path)
    mode.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    cities = args.cities or list(spec["cities"])
    if len(set(cities)) != len(cities):
        parser.error("Duplicate city")
    if ref["config_sha256"] != digest(CONFIG):
        parser.error("Locked parameters changed")
    if args.weights and digest(args.weights) != ref["weights_sha256"]:
        parser.error("Expected the exact eight-city checkpoint")
    validate_data(spec, spec["cities"] if args.fit else cities, args.raw)
    build()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.weights:
        pack = torch.load(args.weights, map_location="cpu", weights_only=True)
        if pack["config_sha256"] != digest(CONFIG):
            raise ValueError("Wrong checkpoint configuration")
    else:
        pack = dict(field=train_shared(spec, args), cities={}, config_sha256=digest(CONFIG))
    field = Field()
    field.load_state_dict(pack["field"])
    field.to(args.device).eval()
    results = {}
    for city in cities:
        ck = pack["cities"][city] if args.weights else None
        results[city], pack["cities"][city] = run(city, spec, args, field, ck)
    if args.fit:
        torch.save(pack, args.out / "refit.pt")
    mismatches = [city for city in cities if results[city] != ref["cities"][city]]
    save_json(
        args.out / "summary.json",
        dict(
            mode="fit" if args.fit else "replay",
            device=args.device,
            torch=str(torch.__version__),
            config_sha256=digest(CONFIG),
            cities=results,
            mismatches=mismatches,
        ),
    )
    if mismatches:
        raise SystemExit(
            f"Reference drift in {mismatches}. Inspect report.json and effective.json."
        )
    print("MATCH: validation choices, metrics and test Top-5 digests", flush=True)


if __name__ == "__main__":
    main()
