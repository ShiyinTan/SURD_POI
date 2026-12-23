"""Eligibility for the Massive-STEPS STHGCN evaluation. Do not trim the event tape."""

import numpy as np


def visibility(a):
    # UserRank=1 and trajectory rank=1 are ignored before train membership is fitted.
    # On the 15 released splits the earliest row of a user is always a trail start.
    u, p, t, part = (a[k] for k in ("u", "p", "t", "part"))
    first_user = np.full(int(u.max()) + 1, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first_user, u, t)
    usable = (a["slot"] > 0) & (t > first_user[u])
    train = usable & (part == 0)
    users = np.zeros(len(first_user), bool)
    pois = np.zeros(int(p.max()) + 1, bool)
    users[u[train]] = True
    pois[p[train]] = True
    first_poi = np.full(len(pois), np.iinfo(np.int64).max, np.int64)
    np.minimum.at(first_poi, p, t)
    terminal = np.r_[np.diff(a["trip"]) != 0, True]
    # Preserve strict timestamp exclusions. Never replace an excluded last target.
    possible = usable & terminal & a["valid"]
    known_user = users[u]
    known_poi = pois[p]
    keep = possible & known_user & known_poi
    audit = dict(
        train_users=int(users.sum()),
        train_pois=int(pois.sum()),
        raw_train_users=int(a["n_train_user"]),
        raw_train_pois=int(a["n_train_poi"]),
    )
    for k, name in [(1, "validation"), (2, "test")]:
        mask = possible & (part == k)
        audit[name] = dict(
            before=int(mask.sum()),
            unseen_user=int((mask & ~known_user).sum()),
            unseen_poi_after_user=int((mask & known_user & ~known_poi).sum()),
            kept=int((keep & (part == k)).sum()),
        )
    return keep, pois, first_poi, audit


def scored_positions(ids, owners, cut, allowed, first):
    # Filter before LightGBM, not after top-k. A placeholder is never scored.
    if np.any(ids >= len(allowed)):
        raise ValueError("candidate outside the event vocabulary")
    safe = np.maximum(ids, 0)
    return (ids >= 0) & allowed[safe] & (first[safe] < cut[owners])
