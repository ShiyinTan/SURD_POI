"""One city-specific full-vocabulary LightGBM. No candidate generation or negative sampling."""

from collections import Counter, defaultdict
import numpy as np
import torch

# One integer key per exact vector of binned features. The lower 19 bits alone
# describe all POIs without personalized or direct transition evidence.
FIELDS = (
    ("pop", 4),
    ("user_cat", 4),
    ("cat_transition", 4),
    ("proximity", 4),
    ("near", 1),
    ("same_cat", 1),
    ("singleton", 1),
    ("repeat", 4),
    ("same", 1),
    ("user_count", 4),
    ("age", 4),
    ("user_hour", 4),
    ("user_share", 4),
    ("user_direct", 4),
    ("direct", 4),
    ("direct_share", 4),
    ("back", 4),
)
BG = 1 << 19
SHIFT = {name: sum(n for _, n in FIELDS[:i]) for i, (name, _) in enumerate(FIELDS)}


def unpack(keys):
    return np.stack(
        [((keys >> SHIFT[k]) & ((1 << bits) - 1)).astype(np.uint8) for k, bits in FIELDS], 1
    )


def bucket(n):
    # Exact small counts and coarser tails for sparse histories.
    return n if n <= 7 else min(15, 5 + int(n).bit_length())


class Links:
    """Sparse personal and transition features at t_minus. Consume queries chronologically."""

    def __init__(self, a, outputs):
        self.a = a
        self.order = np.argsort(a["t"], kind="stable")
        self.index = 0
        self.previous = None
        self.column = np.full(int(max(a["p"].max(), np.max(outputs))) + 1, -1, np.int64)
        self.column[outputs] = np.arange(len(outputs))
        self.user = defaultdict(dict)
        self.u_count = Counter()
        self.hour = Counter()
        self.u_pair = Counter()
        self.direct = defaultdict(Counter)
        self.back = defaultdict(Counter)
        self.total = Counter()

    def add(self, keys, queries):
        a = self.a
        t, p, u = a["t"], a["p"], a["u"]
        for row, q in zip(keys, queries):
            cutoff = t[q]
            if self.previous is not None and cutoff < self.previous:
                raise ValueError("tree feature stream moved backwards")
            self.previous = cutoff
            while self.index < len(self.order) and t[self.order[self.index]] < cutoff:
                i = self.order[self.index]
                self.index += 1
                uid, poi = u[i], p[i]
                col = int(self.column[poi])
                self.u_count[uid] += 1
                if col >= 0:
                    old = self.user[uid].get(col, (0, None))
                    self.user[uid][col] = (old[0] + 1, t[i])
                    self.hour[uid, col, t[i] // 10800 % 8] += 1
                if a["edge"][i]:
                    src = p[i - 1]
                    self.total[src] += 1
                    if col >= 0:
                        self.direct[src][col] += 1
                        self.u_pair[uid, src, col] += 1
                    origin = int(self.column[src])
                    if origin >= 0:
                        self.back[poi][origin] += 1
            uid, src = u[q - 1], p[q - 1]
            if self.column[src] >= 0:
                row[self.column[src]] |= 1 << SHIFT["same"]
            hour = t[q - 1] // 10800 % 8
            for col, (n, last) in self.user[uid].items():
                age = min(15, int(1 + (cutoff - last) // 3600).bit_length())
                row[col] |= (
                    (bucket(n) << SHIFT["user_count"])
                    | (age << SHIFT["age"])
                    | (bucket(self.hour[uid, col, hour]) << SHIFT["user_hour"])
                    | (min(15, 1 + int(15 * n / self.u_count[uid])) << SHIFT["user_share"])
                    | (bucket(self.u_pair[uid, src, col]) << SHIFT["user_direct"])
                )
            for col, n in self.direct[src].items():
                row[col] |= (bucket(n) << SHIFT["direct"]) | (
                    min(15, 1 + int(15 * n / self.total[src])) << SHIFT["direct_share"]
                )
            for col, n in self.back[src].items():
                row[col] |= bucket(n) << SHIFT["back"]


def pack(features, data, ix, b, links, queries):
    s = data.signals
    # No label enters this function. KNN is only one binary feature, never a filter.
    keys = torch.zeros((len(ix), s.v), device=ix.device, dtype=torch.int32)
    for name, values in features:
        if name == "user_popularity":
            continue  # precise counts are already supplied by Links
        if name == "knn":
            keys.bitwise_or_(values.int() << SHIFT["near"])
        elif name == "distance":
            keys.bitwise_or_((values * 15).round().int() << SHIFT["proximity"])
        elif name == "repeat":
            keys.bitwise_or_((values * 12).ceil().clamp_max_(15).int() << SHIFT["repeat"])
        else:
            key = {
                "popularity": "pop",
                "user_category": "user_cat",
                "cat_cat_transition": "cat_transition",
            }[name]
            keys.bitwise_or_((values * 2).round().clamp_max_(15).int() << SHIFT[key])
    last_cat = getattr(b, "raw_last_category", b.category[:, -1:] - 2)
    same = (s.category == last_cat) & (s.category_time < s.time[ix, None])
    keys.bitwise_or_(same.int() << SHIFT["same_cat"])
    keys.bitwise_or_((data.lengths[ix, None] == 1).int() << SHIFT["singleton"])
    if links is None:
        # The neural tape already holds the same high bits, including user_count.
        # Different non-padding columns are unique per row. The low bits are disjoint.
        keys = keys.long()
        if b.sparse_width:
            cols, bits = data.sparse.gather(b.sparse_row, b.sparse_width)
            keys.scatter_add_(1, cols, bits)
        return keys.cpu().numpy()
    result = keys.cpu().numpy().astype(np.int64)
    links.add(result, queries)
    return result


def histogram(data, model, events, size):
    links = (
        None
        if getattr(data, "sparse", None) is not None
        else Links(events, data.output_ids.cpu().numpy())
    )
    bg = np.zeros(BG, np.int64)
    extra = []
    pos = []
    for local, ix, b, _, width in data.batches(data.train, size, training=True):
        features = data.signals.features(ix, b, width, model.net.candidate_signals)
        keys = pack(features, data, ix, b, links, data.q_np[data.train[local]])
        pos.append(keys[np.arange(len(keys)), data.labels[ix].cpu().numpy()])
        flat = keys.ravel()
        tail = flat >= BG
        bg += np.bincount(flat[~tail], minlength=BG)
        extra.append(keys[tail.reshape(keys.shape)])
    # Use separate positive and negative multiplicities. No train pair is discarded.
    rare, count = np.unique(np.concatenate(extra), return_counts=True)
    ids = np.flatnonzero(bg)
    keys = np.concatenate([ids, rare])
    total = np.concatenate([bg[ids], count])
    positive = np.bincount(np.searchsorted(keys, np.concatenate(pos)), minlength=len(keys))
    if (
        total.sum() != len(data.train) * len(data.output_ids)
        or positive.sum() != len(data.train)
        or (positive > total).any()
    ):
        raise ValueError("incomplete tree training histogram")
    return keys, positive, total - positive


def fit(data, model, events, cfg):
    import lightgbm as lgb

    keys, positive, negative = histogram(data, model, events, cfg["eval_batch_size"])
    pos, neg = positive > 0, negative > 0
    x = unpack(np.r_[keys[pos], keys[neg]])
    label = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    weights = np.r_[positive[pos], negative[neg] / (len(data.output_ids) - 1)]
    train = lgb.Dataset(
        x.astype(np.float32), label=label, weight=weights, feature_name=[k for k, _ in FIELDS]
    )
    params = dict(
        objective="binary",
        learning_rate=cfg["tree_lr"],
        num_leaves=cfg["tree_leaves"],
        min_data_in_leaf=8,
        min_sum_hessian_in_leaf=0.2,
        lambda_l2=1.0,
        max_depth=7,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        num_threads=1,
        seed=cfg["seed"],
    )
    tree = lgb.train(params, train, num_boost_round=cfg["tree_rounds"])
    detail = dict(positive=int(positive.sum()), negative=int(negative.sum()), weighted_rows=len(x))
    return tree.model_to_string(), detail


class FullTree:
    """Evaluate identical feature vectors once. Every column receives its own tree score."""

    def __init__(self, model_string):
        import lightgbm as lgb

        self.tree = lgb.Booster(model_str=model_string)
        if self.tree.feature_name() != [k for k, _ in FIELDS]:
            raise ValueError("tree schema mismatch")
        self.table = np.full(BG, np.nan, np.float32)

    def predict(self, keys):
        result = np.empty(keys.shape, np.float32)
        tail = keys >= BG
        idx = keys[~tail]
        missing = np.flatnonzero((np.bincount(idx, minlength=BG) > 0) & np.isnan(self.table))
        rare, rev = np.unique(keys[tail], return_inverse=True)
        values = self.tree.predict(
            unpack(np.r_[missing, rare]).astype(np.float32), num_threads=1, raw_score=True
        )
        self.table[missing] = values[: len(missing)]
        result[~tail] = self.table[idx]
        result[tail] = values[len(missing) :][rev]
        return result
