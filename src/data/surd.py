"""Offline 26-d SURD prior for each output POI.

Specific information of a source subset A at POI y is

    I_A(y) = sum_{s: p(s|y)>0} p(s|y) log2( p(s|y) / p(s) ).

Single-source values are sorted ascending (ties: P, C, T, L index). Each step up is given to the
sources still at or above that level: one source left -> U, several -> the matching R column.
Orders 2, 3, and 4 are sorted the same way. The new mass of a subset is

    max(0, I_A - max(max I of the previous order, previous I in this order)).

That mass is S_A. Columns are [U_P, U_C, U_T, U_L, R_11, S_11] with the multi-source names from
src/model/blocks.py. Rows are shrunk toward the frequency-weighted global row. omega = 0 when a
POI has no local information, and the global row is stored as a placeholder.

The 26 numbers are checked against I_PCTL. A non-zero gap is stored; the teacher used in the loss
is the normalized 26-vector, so it still sums to 1.
"""

import hashlib
import json
from collections import Counter

import numpy as np
import torch

from src.data.features import FEATURE_VERSION
from src.model.blocks import MULTIS, PAIRS, SOURCES, TRIPLES, surd_column_names

TIE_RULE = (
    "ascending specific information, then ascending source index; "
    "sources P=0, C=1, T=2, L=3; "
    "same-order subsets use itertools.combinations order"
)

SINGLE_AXES = ((0,), (1,), (2,), (3,))
MULTI_AXES = tuple(tuple(SOURCES.index(char) for char in name) for name in MULTIS)


def hash_embed(key, dim, seed):
    digest = hashlib.sha256(f"{seed}|{key}".encode("utf-8")).digest()
    rng = np.random.RandomState(int.from_bytes(digest[:4], "little"))
    vector = rng.normal(size=int(dim)).astype(np.float64)
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return vector
    return vector / norm


def _cached_hash(cache, source, key, dim, seed):
    token = (source, str(key))
    found = cache.get(token)
    if found is None:
        found = hash_embed(token[1], dim, seed + (0 if source == "P" else 1))
        cache[token] = found
    return found


def summarize_sequence(vectors, decay):
    vectors = np.asarray(vectors, dtype=np.float64)
    n = vectors.shape[0]
    weights = np.power(float(decay), np.arange(n - 1, -1, -1, dtype=np.float64))
    weights = weights / weights.sum()
    decayed = (vectors * weights[:, None]).sum(axis=0)
    return np.concatenate([vectors[-1], decayed, vectors.mean(axis=0), np.array([np.log1p(n)])])


def source_matrix(example, source, hash_dim, hash_seed, cache):
    if source == "P":
        rows = [_cached_hash(cache, "P", item, hash_dim, hash_seed) for item in example["raw_poi"]]
        return np.stack(rows, axis=0)
    if source == "C":
        rows = [
            _cached_hash(cache, "C", item if item else "UNK", hash_dim, hash_seed)
            for item in example["raw_category"]
        ]
        return np.stack(rows, axis=0)
    if source == "T":
        return np.asarray(example["time"], dtype=np.float64)
    if source == "L":
        return np.asarray(example["loc"], dtype=np.float64)
    raise KeyError(source)


def kmeans(points, k, n_iter, seed):
    rng = np.random.RandomState(seed)
    n, dim = points.shape
    if n == 0:
        raise ValueError("k-means needs at least one row")
    k = int(k)
    if k < 1:
        raise ValueError("n_clusters must be positive")
    centers = np.empty((k, dim), np.float64)
    take = rng.choice(n, size=min(k, n), replace=False)
    centers[: take.size] = points[take]
    if take.size < k:
        centers[take.size :] = points[rng.randint(0, n, size=k - take.size)]
    labels = np.full(n, -1, np.int64)
    for _ in range(int(n_iter)):
        distance = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
        new_labels = distance.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            chosen = labels == j
            if np.any(chosen):
                centers[j] = points[chosen].mean(axis=0)
    return centers, labels


def fit_four_source_quantizers(examples, cfg):
    if not examples:
        raise ValueError("reference segment is empty; lower prior_cutoff")
    cache = {}
    hash_dim = int(cfg["id_hash_dim"])
    hash_seed = int(cfg["hash_seed"])
    decay = float(cfg["summary_decay"])
    grouped = {source: [] for source in SOURCES}
    for example in examples:
        for source in SOURCES:
            matrix = source_matrix(example, source, hash_dim, hash_seed, cache)
            grouped[source].append(summarize_sequence(matrix, decay))
    quantizer = {"meta": _quantizer_meta(cfg)}
    for index, source in enumerate(SOURCES):
        data = np.stack(grouped[source], axis=0)
        mean = data.mean(axis=0)
        std = np.maximum(data.std(axis=0), 1e-6)
        centers, labels = kmeans((data - mean) / std, cfg["n_clusters"], cfg["kmeans_iters"], cfg["seed"] + index)
        quantizer[source] = {"mean": mean, "std": std, "centers": centers, "occupied": int(len(np.unique(labels)))}
    return quantizer


def _quantizer_meta(cfg):
    return {
        "feature_version": FEATURE_VERSION,
        "id_hash_dim": int(cfg["id_hash_dim"]),
        "hash_seed": int(cfg["hash_seed"]),
        "summary_decay": float(cfg["summary_decay"]),
        "n_clusters": int(cfg["n_clusters"]),
        "tie_break": "nearest center, smaller index wins",
    }


def encode_sources(quantizer, example, cache, cfg):
    meta = quantizer["meta"]
    codes = []
    for source in SOURCES:
        matrix = source_matrix(example, source, meta["id_hash_dim"], meta["hash_seed"], cache)
        summary = summarize_sequence(matrix, meta["summary_decay"])
        packed = quantizer[source]
        standardized = (summary - packed["mean"]) / packed["std"]
        distance = ((packed["centers"] - standardized) ** 2).sum(axis=-1)
        codes.append(int(distance.argmin()))
    return tuple(codes)


def _check_quantizer(meta, cfg):
    if meta["feature_version"] != FEATURE_VERSION:
        raise ValueError("quantizer feature version does not match the code")
    for key in ("n_clusters", "id_hash_dim", "hash_seed"):
        if int(meta[key]) != int(cfg[key]):
            raise ValueError(f"quantizer {key} {meta[key]} != config {cfg[key]}")
    if abs(float(meta["summary_decay"]) - float(cfg["summary_decay"])) > 1e-12:
        raise ValueError(
            f"quantizer summary_decay {meta['summary_decay']} != config {cfg['summary_decay']}"
        )


def count_joint(quantizer, examples, cfg):
    meta = quantizer["meta"]
    _check_quantizer(meta, cfg)
    joint = Counter()
    cache = {}
    for example in examples:
        codes = encode_sources(quantizer, example, cache, cfg)
        joint[(int(example["y"]), *codes)] += 1
    return joint


def _subset_specific(records, axes, alpha=0.0):
    """Specific information I_A(y) for subset axes.

    alpha=0: empirical p(s|y)=n_ys/n_y (legacy).
    alpha>0: joint-smoothed r(y,s)=(n_ys + α p(s))/(n_y + α) with
    m(s)=Σ_y (n_y/N) r(y,s); I_A(y)=Σ_s r log2(r/m). Shared α across subsets.
    """
    conditional = {}
    marginal = Counter()
    support = Counter()
    total = 0
    for y, states, count in records:
        state = tuple(states[axis] for axis in axes)
        bucket = conditional.get(y)
        if bucket is None:
            bucket = Counter()
            conditional[y] = bucket
        bucket[state] += count
        marginal[state] += count
        support[y] += count
        total += count
    info = {}
    if total == 0:
        return info
    alpha = float(alpha)
    if alpha <= 0.0:
        for y, bucket in conditional.items():
            n_y = support[y]
            acc = 0.0
            for state, count in bucket.items():
                p_given = count / n_y
                p_state = marginal[state] / total
                if p_given > 0.0 and p_state > 0.0:
                    acc += p_given * np.log2(p_given / p_state)
            info[y] = float(acc)
        return info

    # Global state distribution p(s) = Σ_y n_ys / N from raw counts.
    p_state = {state: marginal[state] / total for state in marginal}
    # All states that appear globally (needed when n_ys=0 but p(s)>0).
    all_states = tuple(p_state.keys())
    # Smoothed conditionals r(y,·) and masses m(s).
    r_tables = {}
    m_state = Counter()
    for y, bucket in conditional.items():
        n_y = float(support[y])
        if n_y <= 0.0:
            continue
        denom = n_y + alpha
        row = {}
        for state in all_states:
            n_ys = float(bucket.get(state, 0))
            r = (n_ys + alpha * p_state[state]) / denom
            row[state] = r
            m_state[state] += (n_y / total) * r
        r_tables[y] = row
    for y, row in r_tables.items():
        acc = 0.0
        for state, r in row.items():
            m = float(m_state[state])
            if r > 0.0 and m > 0.0:
                acc += r * np.log2(r / m)
        info[y] = float(acc)
    return info


def allocate_26(single, multi):
    """Map one POI's subset informations to the 26 non-negative SURD atoms."""
    single = np.maximum(np.asarray(single, dtype=np.float64), 0.0)
    multi = np.maximum(np.asarray(multi, dtype=np.float64), 0.0)
    unique = np.zeros(4, dtype=np.float64)
    redundant = np.zeros(len(MULTIS), dtype=np.float64)
    order = sorted(range(4), key=lambda i: (single[i], i))
    previous = 0.0
    remaining = [0, 1, 2, 3]
    for index in order:
        delta = float(single[index] - previous)
        if delta > 0.0:
            if len(remaining) == 1:
                unique[remaining[0]] += delta
            else:
                key = "".join(SOURCES[j] for j in remaining)
                redundant[MULTIS.index(key)] += delta
        remaining.remove(index)
        previous = float(single[index])
    synergy = np.zeros(len(MULTIS), dtype=np.float64)
    pair_n = len(PAIRS)
    triple_n = len(TRIPLES)
    groups = {
        2: (list(range(0, pair_n)), None),
        3: (list(range(pair_n, pair_n + triple_n)), list(range(0, pair_n))),
        4: (list(range(pair_n + triple_n, len(MULTIS))), list(range(pair_n, pair_n + triple_n))),
    }
    for order_k in (2, 3, 4):
        indexes, previous_indexes = groups[order_k]
        if previous_indexes is None:
            ceiling = float(single.max()) if single.size else 0.0
        else:
            ceiling = float(multi[previous_indexes].max())
        running = 0.0
        for index in sorted(indexes, key=lambda i: (multi[i], i)):
            delta = float(multi[index] - max(ceiling, running))
            if delta > 0.0:
                synergy[index] = delta
            running = float(multi[index])
    return np.concatenate([unique, redundant, synergy])


def _records_of(joint):
    return [(int(key[0]), tuple(int(part) for part in key[1:]), int(count)) for key, count in joint.items()]


def make_26d_prior_from_marginals(joint, n_poi, kappa_n, kappa_I, cutoff, alpha=0.0):
    if kappa_n <= 0 or kappa_I <= 0:
        raise ValueError("kappa_n and kappa_I must be positive")
    alpha = float(alpha)
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    records = _records_of(joint)
    single_info = [_subset_specific(records, axes, alpha=alpha) for axes in SINGLE_AXES]
    multi_info = [_subset_specific(records, axes, alpha=alpha) for axes in MULTI_AXES]
    support = Counter()
    for y, _, count in records:
        support[y] += count

    raw = np.zeros((n_poi, 26), dtype=np.float64)
    info = np.zeros(n_poi, dtype=np.float64)
    n_events = np.zeros(n_poi, dtype=np.float64)
    gap = np.zeros(n_poi, dtype=np.float64)
    for y, n_y in support.items():
        if y < 0 or y >= n_poi:
            continue
        single = np.array([table.get(y, 0.0) for table in single_info], dtype=np.float64)
        multi = np.array([table.get(y, 0.0) for table in multi_info], dtype=np.float64)
        components = allocate_26(single, multi)
        raw[y] = components
        info[y] = float(multi[-1])
        n_events[y] = float(n_y)
        gap[y] = float(components.sum() - info[y])

    valid = (n_events > 0) & (info > 0) & (raw.sum(axis=1) > 0)
    if np.any(valid):
        total = (raw[valid] * n_events[valid, None]).sum(axis=0)
        global_row = total / total.sum() if total.sum() > 0 else np.zeros(26, dtype=np.float64)
    else:
        global_row = np.zeros(26, dtype=np.float64)
    global_ok = bool(global_row.sum() > 0)

    normalized = np.zeros_like(raw)
    teacher = np.zeros_like(raw)
    weight = np.zeros(n_poi, dtype=np.float64)
    for y in range(n_poi):
        if not valid[y]:
            teacher[y] = global_row if global_ok else 0.0
            continue
        share = raw[y] / raw[y].sum()
        normalized[y] = share
        shrink = n_events[y] / (n_events[y] + float(kappa_n))
        teacher[y] = shrink * share + (1.0 - shrink) * global_row
        weight[y] = shrink * info[y] / (info[y] + float(kappa_I))

    return {
        "raw": raw,
        "normalized": normalized,
        "teacher": teacher,
        "weight": weight,
        "valid": valid,
        "n_events": n_events,
        "info": info,
        "gap": gap,
        "global_row": global_row,
        "cutoff": int(cutoff),
        "kappa_n": float(kappa_n),
        "kappa_I": float(kappa_I),
        "alpha": float(alpha),
        "columns": list(surd_column_names()),
        "tie_rule": TIE_RULE,
        "max_abs_gap": float(np.max(np.abs(gap[valid]))) if np.any(valid) else 0.0,
    }


def smoothing_alpha_from_cfg(cfg) -> float:
    """Boolean surd_prior_improved → α=1.0; else 0.0 (legacy empirical)."""
    return 1.0 if bool(cfg.get("surd_prior_improved", False)) else 0.0


def split_train_time_segments(examples, n_segments):
    """Split train examples by ascending target_time into n near-equal segments.

    Same timestamp must not cross a segment boundary. Returns list of lists.
    """
    n_segments = int(n_segments)
    if n_segments < 1:
        raise ValueError("surd_num_segments must be >= 1")
    if not examples:
        raise ValueError("no train examples for incremental SURD")
    ordered = sorted(
        examples,
        key=lambda ex: (int(ex["target_time"]), str(ex.get("event_key", "")), int(ex.get("y", -1))),
    )
    if n_segments == 1:
        return [list(ordered)]
    # Group by identical target_time so a timestamp never splits.
    groups = []
    current_t = None
    bucket = []
    for ex in ordered:
        t = int(ex["target_time"])
        if current_t is None or t == current_t:
            bucket.append(ex)
            current_t = t
        else:
            groups.append(bucket)
            bucket = [ex]
            current_t = t
    if bucket:
        groups.append(bucket)
    if len(groups) <= n_segments:
        # Fewer distinct timestamps than segments: one segment per group, pad empty? Spec wants 10;
        # use as many non-empty as possible and merge leftovers into last.
        segments = [list(g) for g in groups]
        while len(segments) < n_segments:
            segments.append([])
        # Prefer not to leave trailing empties if we can merge — keep empties only if forced.
        # Collapse trailing empties into previous by returning only non-empty + pad at end as empty skip.
        return [seg for seg in segments if seg] if len([s for s in segments if s]) >= 1 else segments

    total = len(ordered)
    target_sizes = [total // n_segments] * n_segments
    for i in range(total % n_segments):
        target_sizes[i] += 1
    segments = []
    gi = 0
    for seg_i, want in enumerate(target_sizes):
        if seg_i == n_segments - 1:
            # Remainder of groups.
            rest = []
            while gi < len(groups):
                rest.extend(groups[gi])
                gi += 1
            segments.append(rest)
            break
        taken = []
        count = 0
        while gi < len(groups):
            g = groups[gi]
            # Always take at least one group into a non-final segment if empty so far.
            if taken and count + len(g) > want and count >= want:
                break
            if taken and count >= want:
                break
            taken.extend(g)
            count += len(g)
            gi += 1
            if count >= want:
                break
        segments.append(taken)
    # Drop accidental empties in the middle by merging forward (should be rare).
    cleaned = []
    for seg in segments:
        if not seg and cleaned:
            continue
        if not seg:
            continue
        cleaned.append(seg)
    while len(cleaned) < n_segments and cleaned:
        # Should not pad empties for prepare loop — caller uses len(cleaned).
        break
    return cleaned if cleaned else segments


def build_incremental_priors(examples_train, vocab_n_poi, cfg):
    """Fit quantizer on segment 0; cumulative raw joint → prior_01..prior_K + prior.npz alias.

    Returns (quantizer, priors_list, segment_meta) where priors_list[k-1] is snapshot k.
    """
    n_segments = int(cfg.get("surd_num_segments", 10) or 10)
    segments = split_train_time_segments(examples_train, n_segments)
    # Drop empty segments (e.g. too few timestamps).
    segments = [seg for seg in segments if seg]
    if not segments:
        raise ValueError("incremental SURD: all segments empty")
    alpha = smoothing_alpha_from_cfg(cfg)
    quantizer = fit_four_source_quantizers(segments[0], cfg)
    joint = Counter()
    priors = []
    meta = []
    for k, segment in enumerate(segments):
        delta = count_joint(quantizer, segment, cfg)
        joint.update(delta)
        cutoff = max(int(ex["target_time"]) for ex in segment) + 1
        prior = make_26d_prior_from_marginals(
            joint,
            vocab_n_poi,
            float(cfg["kappa_n"]),
            float(cfg["kappa_I"]),
            cutoff,
            alpha=alpha,
        )
        priors.append(prior)
        meta.append(
            {
                "snapshot_id": k + 1,
                "n_segment": len(segment),
                "n_joint_events": int(sum(joint.values())),
                "max_target_time": cutoff - 1,
                "cutoff": cutoff,
                "alpha": alpha,
            }
        )
    quantizer["meta"]["reference_cutoff"] = int(priors[-1]["cutoff"])
    quantizer["meta"]["surd_prior_mode"] = "incremental"
    quantizer["meta"]["surd_num_segments"] = len(segments)
    return quantizer, priors, meta


def save_quantizer(path, quantizer):
    payload = {"meta": np.array(json.dumps(quantizer["meta"]))}
    for source in SOURCES:
        packed = quantizer[source]
        payload[f"{source}_mean"] = packed["mean"]
        payload[f"{source}_std"] = packed["std"]
        payload[f"{source}_centers"] = packed["centers"]
        payload[f"{source}_occupied"] = np.int64(packed["occupied"])
    np.savez_compressed(path, **payload)


def load_quantizer(path):
    with np.load(path, allow_pickle=False) as blob:
        meta = json.loads(str(blob["meta"]))
        quantizer = {"meta": meta}
        for source in SOURCES:
            quantizer[source] = {
                "mean": blob[f"{source}_mean"],
                "std": blob[f"{source}_std"],
                "centers": blob[f"{source}_centers"],
                "occupied": int(blob[f"{source}_occupied"]),
            }
    return quantizer


def save_prior(path, prior):
    np.savez_compressed(
        path,
        raw=prior["raw"],
        normalized=prior["normalized"],
        teacher=prior["teacher"],
        weight=prior["weight"],
        valid=prior["valid"],
        n_events=prior["n_events"],
        info=prior["info"],
        gap=prior["gap"],
        global_row=prior["global_row"],
        cutoff=np.int64(prior["cutoff"]),
        kappa_n=np.float64(prior["kappa_n"]),
        kappa_I=np.float64(prior["kappa_I"]),
        alpha=np.float64(prior.get("alpha", 0.0)),
        columns=np.array(json.dumps(prior["columns"])),
        tie_rule=np.array(prior["tie_rule"]),
        max_abs_gap=np.float64(prior["max_abs_gap"]),
    )


def load_prior(path):
    with np.load(path, allow_pickle=False) as blob:
        columns = json.loads(str(blob["columns"]))
        if columns != list(surd_column_names()):
            raise ValueError("prior columns do not match the current block order")
        return {
            "raw": blob["raw"],
            "normalized": blob["normalized"],
            "teacher": blob["teacher"],
            "weight": blob["weight"],
            "valid": blob["valid"],
            "n_events": blob["n_events"],
            "info": blob["info"],
            "gap": blob["gap"],
            "global_row": blob["global_row"],
            "cutoff": int(blob["cutoff"]),
            "kappa_n": float(blob["kappa_n"]),
            "kappa_I": float(blob["kappa_I"]),
            "alpha": float(blob["alpha"]) if "alpha" in blob.files else 0.0,
            "columns": columns,
            "tie_rule": str(blob["tie_rule"]),
            "max_abs_gap": float(blob["max_abs_gap"]),
        }


class TorchPrior:
    def __init__(self, teacher, weight, valid, cutoff):
        self.teacher = torch.as_tensor(teacher, dtype=torch.float32)
        self.weight = torch.as_tensor(weight, dtype=torch.float32)
        self.valid = torch.as_tensor(valid, dtype=torch.bool)
        self.cutoff = int(cutoff)

    def to(self, device):
        self.teacher = self.teacher.to(device)
        self.weight = self.weight.to(device)
        self.valid = self.valid.to(device)
        return self


def torch_prior(prior):
    return TorchPrior(prior["teacher"], prior["weight"], prior["valid"], prior["cutoff"])
