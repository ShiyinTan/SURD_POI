"""Cross-city neural correction for PPT17. A zero kernel is not a removed class."""

import numpy as np
import torch
from torch import nn

from src.city_branch.global_history import NAMES, read_events, schedule
from src.data.attention_cache import snapshot_ids
from src.data.sthgcn_filter import visibility

COLUMNS = {name: i for i, name in enumerate(NAMES[:104])}


def pack(x, prior, log_mass):
    # Fixed transforms, no statistics fitted on validation or test rows.
    missing = ~np.isfinite(x)
    a = np.nan_to_num(x, nan=0.0)
    a[:, COLUMNS["distance"]] *= 5
    a[:, COLUMNS["geo_first"]] *= 5
    f = np.sign(a) * np.log1p(np.abs(a))
    f[missing] = -1
    desc = np.column_stack(
        (
            np.log1p(100 * prior),
            log_mass,
            np.cos(a[:, COLUMNS["hour"]] * (np.pi / 12)),
            np.sin(a[:, COLUMNS["hour"]] * (np.pi / 12)),
            (a[:, COLUMNS["length"]] == 1),
            (a[:, COLUMNS["u_ends_rank"]] > 0),
            (a[:, COLUMNS["u_last"]] > 0),
        )
    )
    return np.clip(np.rint(16 * np.column_stack((f, desc))), -127, 127).astype("int8")


def fields(path, phase, size=128):
    """Yield full dense masses and exact CSR nonzeros in chronological order."""
    from src.city_branch._global_stream import Stream

    a = read_events(path)
    if a["part"].max() != phase:
        raise ValueError("wrong split isolation")
    keep, allowed, _, _ = visibility(a)
    vocab = np.flatnonzero(allowed)
    q = a["q"][keep[a["q"]] & (a["part"][a["q"]] == phase)]
    before, order = schedule(a, q, "all_target")
    tape = np.column_stack([a[k] for k in ("t", "u", "p", "c", "trip", "slot", "edge")])
    index = Stream(tape, a["xyz"], order, int(a["n_train_poi"]))
    expected = np.searchsorted(a["t"][order], before, side="left")
    perm = np.argsort(before, kind="stable")
    sid = snapshot_ids(np.load(path / "cut.npy"), before)
    atoms = np.load(path / "atoms.npy", mmap_mode="r")
    for lo in range(0, len(q), size):
        r = perm[lo : lo + size]
        ids, g, x, obs, mass = index.field_batch(q[r] - 1, before[r], vocab)
        if not np.array_equal(obs, expected[r]):
            raise ValueError("strictly earlier history mismatch")
        good = allowed[ids]
        row = np.repeat(np.arange(len(r)), g)[good]
        col = vocab.searchsorted(ids[good])
        snap = sid[r[row]]
        prior = np.zeros((len(row), 26), np.float32)
        ok = snap >= 0
        prior[ok] = atoms[snap[ok], ids[good][ok]]
        feat = pack(x[good], prior, np.log(mass[row, col]))
        target = vocab.searchsorted(a["p"][q[r]])
        yield r, mass, row, col, feat, target


def compress(mass, row, col, feat, target):
    # Exact full softmax. All unmodified logits are constant in the residual
    # parameters. Sum their exp() once, including off-support labels.
    base = np.log(mass[row, col])
    label = col == target[row]
    gold = np.log(mass[np.arange(len(mass)), target])
    mass[row, col] = 0.0
    other = mass.sum(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore"):
        bg = np.log(other).astype(np.float32)
    return tuple(map(torch.from_numpy, (feat, row, base, label, gold, bg)))


def objective(net, chunk):
    x, row, base, label, gold, bg = chunk
    z = net(x)
    scores = torch.cat((bg, z + base))
    owner = torch.cat((torch.arange(len(bg), device=row.device), row))
    peak = torch.full_like(bg, -torch.inf).scatter_reduce_(0, owner, scores.detach(), "amax")
    norm = torch.zeros_like(bg).scatter_add_(0, owner, (scores - peak[owner]).exp())
    return (torch.sum(peak + norm.log() - gold) - z[label].sum()) / len(bg)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(136, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x.float() / 16).flatten()


def fit_field(cities, batches, out, epochs, device):
    # Interleave cities by relative progress. Within each city, never shuffle.
    import time

    torch.manual_seed(0)
    model = Field().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    order = sorted(
        ((i + 0.5) / len(batches[c]), c, i) for c in cities for i in range(len(batches[c]))
    )
    for e in range(1, epochs + 1):
        t = time.monotonic()
        if e in (6, 11):
            opt.param_groups[0]["lr"] *= 0.4
        running = 0.0
        for _, c, i in order:
            opt.zero_grad(set_to_none=True)
            loss = objective(model, tuple(v.to(device) for v in batches[c][i]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            running += loss.detach()
        torch.save(model.state_dict(), out / f"field-{e}.pt")
        print("field", e, float(running) / len(order), round(time.monotonic() - t, 2), flush=True)


@torch.inference_mode()
def backbone(city, cfg, ck, phase):
    from scripts.train_ppt17 import restored, stage

    state = ck["models"]["dynamic"]
    data = stage(city, cfg, state["profile"], phase)
    if ck["sizes"] != data.sizes or not torch.equal(ck["outputs"], data.output_ids.cpu()):
        raise ValueError("data mismatch")
    data.prepare_sparse()
    model = restored(state, data)
    scores = torch.empty((len(data.rows), len(data.output_ids)))
    for local, ix, b, sid, width in data.batches(data.rows, cfg["eval_batch_size"]):
        scores[local] = model(b, data, ix, sid, width).cpu()
    if not scores.isfinite().all():
        raise ValueError("nonfinite logits")
    return data, scores
