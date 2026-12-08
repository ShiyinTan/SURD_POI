"""City splits, vocab, and prefix examples.

POI input ids: PAD 0, UNK 1, train venue output_index + 2.
Category input ids use their own PAD 0 / UNK 1. User id 0 is unknown.
Output rows are train venues sorted by venue id. The same (user, trail) in two splits is reported
and not merged. Exact duplicate rows are dropped. Adjacent visits to the same POI at different
times stay. With trust_row_order false, a sample whose window overlaps a same-timestamp group is
dropped and counted. A manifest venue that disagrees with the event is dropped and counted; it is
not an OOV target and it is not in the coverage denominator. With remove_unseen_user_poi true
(default), validation and test samples whose user is absent from train are dropped and counted
(n_unseen_user_targets), matching Massive-STEPS STHGCN preprocessing.
"""

import hashlib
import json
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch

from src.data.features import FEATURE_VERSION, LOC_FIELDS, TIME_FIELDS, make_example, parse_timestamp, to_unix

PAD = 0
UNK = 1


def _json_user(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


class CityVocab:
    PAD = PAD
    UNK = UNK

    def __init__(self, city, pois, categories, users, category_field):
        self.city = city
        self.pois = [int(poi) for poi in pois]
        self.categories = [str(cat) for cat in categories]
        self.users = [_json_user(user) for user in users]
        self.category_field = category_field
        self.poi_to_out = {poi: index for index, poi in enumerate(self.pois)}
        self.cat_to_in = {cat: index + 2 for index, cat in enumerate(self.categories)}
        self.user_to_uid = {user: index + 1 for index, user in enumerate(self.users)}

    @property
    def n_poi(self):
        return len(self.pois)

    @property
    def n_poi_in(self):
        return self.n_poi + 2

    @property
    def n_category_in(self):
        return len(self.categories) + 2

    @property
    def n_users(self):
        return len(self.users) + 1

    def output_id(self, venue_id):
        return self.poi_to_out[int(venue_id)]

    def poi_input_id(self, venue_id):
        found = self.poi_to_out.get(int(venue_id))
        if found is None:
            return UNK
        return found + 2

    def category_input_id(self, category):
        if category is None or category == "":
            return UNK
        return self.cat_to_in.get(str(category), UNK)

    def uid(self, user_id):
        return self.user_to_uid.get(user_id, 0)

    def decode_output(self, index):
        table = torch.tensor(self.pois, dtype=torch.long, device=index.device)
        return table[index]

    def fingerprint(self):
        payload = {
            "city": self.city,
            "category_field": self.category_field,
            "pois": self.pois,
            "categories": self.categories,
            "users": self.users,
        }
        blob = json.dumps(payload, sort_keys=True, default=_json_user).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def to_dict(self):
        return {
            "city": self.city,
            "category_field": self.category_field,
            "pois": self.pois,
            "categories": self.categories,
            "users": self.users,
            "pad": PAD,
            "unk": UNK,
            "fingerprint": self.fingerprint(),
        }


def vocab_from_dict(payload):
    vocab = CityVocab(
        payload["city"],
        payload["pois"],
        payload["categories"],
        payload["users"],
        payload["category_field"],
    )
    if vocab.fingerprint() != payload["fingerprint"]:
        raise ValueError("vocab fingerprint does not match its contents")
    return vocab


def save_vocab(path, vocab):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(vocab.to_dict(), handle, indent=2)
        handle.write("\n")


def load_vocab(path):
    with open(path, encoding="utf-8") as handle:
        return vocab_from_dict(json.load(handle))


def _category_of(row, category_field):
    value = row.get("category_id")
    if value is None and category_field in row:
        value = row[category_field]
    if value is None:
        return ""
    return str(value)


def fit_city_vocab(train_rows, cfg):
    field = cfg["category_field"]
    pois = sorted({int(row["venue_id"]) for row in train_rows})
    categories = sorted({_category_of(row, field) for row in train_rows if _category_of(row, field)})
    users = sorted({_json_user(row["user_id"]) for row in train_rows}, key=lambda user: (isinstance(user, str), user))
    return CityVocab(cfg["city"], pois, categories, users, field)


def _coord_key(value):
    if value is None:
        return None
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def drop_exact_duplicates(events):
    seen = set()
    kept = []
    dropped = 0
    for event in events:
        key = (
            int(event["venue_id"]),
            "" if event["category_id"] is None else str(event["category_id"]),
            event["time"],
            _coord_key(event["lat"]),
            _coord_key(event["lon"]),
        )
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(event)
    return kept, dropped


def ordered_trails(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(_json_user(row["user_id"]), str(row["trail_id"]))].append(row)
    for key in sorted(groups, key=lambda item: (str(item[0]), item[1])):
        events = sorted(groups[key], key=lambda row: (row["time"], int(row["source_index"])))
        kept, dropped = drop_exact_duplicates(events)
        yield key, kept, dropped


def tie_spans(events):
    spans = []
    index = 0
    while index < len(events):
        end = index + 1
        while end < len(events) and events[end]["time"] == events[index]["time"]:
            end += 1
        if end - index > 1:
            spans.append((index, end))
        index = end
    return spans


def depends_on_tie(target_index, window_start, spans):
    for start, end in spans:
        if start <= target_index and end > window_start:
            return True
    return False


def target_positions(n_events, split, cfg, manifest_index, user_id, trail_id):
    if n_events < 2:
        return []
    policy = cfg["train_targets"] if split == "train" else cfg["eval_targets"]
    if policy == "all_prefixes":
        return list(range(1, n_events))
    if policy == "last_only":
        return [n_events - 1]
    if policy == "manifest":
        return list(manifest_index.get((split, user_id, str(trail_id)), []))
    raise ValueError(policy)


def trail_key_conflicts(splits):
    owner = {}
    conflicts = []
    seen = set()
    for split, rows in splits.items():
        for row in rows:
            key = (_json_user(row["user_id"]), str(row["trail_id"]))
            previous = owner.get(key)
            if previous is None:
                owner[key] = split
            elif previous != split and (previous, split, key) not in seen:
                seen.add((previous, split, key))
                conflicts.append(
                    {"user_id": key[0], "trail_id": key[1], "splits": [previous, split]}
                )
    return conflicts


def load_eval_manifest(path, city=None):
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    index = defaultdict(list)
    declared = []
    venues = {}
    for row in rows:
        if city is not None and row.get("city") not in (None, "") and str(row["city"]) != str(city):
            raise ValueError(f"manifest city {row['city']} != {city}")
        user = row["user_id"]
        if isinstance(user, str) and user.lstrip("-").isdigit():
            user = int(user)
        trail = str(row["trail_id"])
        target_index = int(row["target_index"])
        split = row["split"]
        index[(split, user, trail)].append(target_index)
        venue = row.get("venue_id")
        declared.append((split, user, trail, target_index, venue))
        if venue not in (None, ""):
            key = (split, user, trail, target_index)
            venue = int(venue)
            if key in venues and venues[key] != venue:
                raise ValueError(f"manifest lists two venues for {key}")
            venues[key] = venue
    return index, declared, venues


def reconcile_manifest(examples, declared, vocab, mismatch_keys=None):
    have = {
        (ex["split"], ex["user_id"], str(ex["trail_id"]), int(ex["target_index"])) for ex in examples
    }
    mismatch_keys = {tuple(key) for key in (mismatch_keys or [])}
    matched = oov = missing = mismatch = 0
    for split, user, trail, target_index, venue in declared:
        key = (split, user, trail, target_index)
        if key in mismatch_keys:
            mismatch += 1
        elif key in have:
            matched += 1
        elif venue is not None and int(venue) not in vocab.poi_to_out:
            oov += 1
        else:
            missing += 1
    return {
        "manifest": len(declared),
        "matched": matched,
        "oov": oov,
        "venue_mismatch": mismatch,
        "missing": missing,
    }


def _copy_event(event, split_order):
    copied = dict(event)
    copied["_split_order"] = int(split_order)
    return copied


def merge_context_history(trail_events, target_index, context_rows, *, time_policy="strict_time"):
    """Merge extra check-ins into this trail's prefix before the target.

    The returned list ends with a copy of the target so tie checks can use the same
    window rule as a normal trail.

    time_policy:
      - strict_time: keep context rows with time < target_time only
      - include_all: keep *all* train/val context rows (any time) plus any other
        context rows with time < target_time (typically earlier test-period visits)
    """
    target = trail_events[target_index]
    target_time = target["time"]
    merged = []
    for event in context_rows:
        order = int(event.get("_split_order", 0))
        # train=0, validation=1, test/other=2+
        is_train_val = order <= 1
        if time_policy == "include_all" and is_train_val:
            merged.append(_copy_event(event, order))
        elif event["time"] < target_time:
            merged.append(_copy_event(event, order))
    for event in trail_events[:target_index]:
        if event["time"] < target_time:
            merged.append(_copy_event(event, 2))
    merged.sort(key=lambda event: (event["time"], int(event.get("_split_order", 2)), int(event["source_index"])))
    deduped, _dropped = drop_exact_duplicates(merged)
    return deduped + [_copy_event(target, 2)]


def build_split(
    rows,
    split,
    vocab,
    cfg,
    manifest_index,
    manifest_venues=None,
    context_by_user=None,
    *,
    time_policy="strict_time",
    force_as_of_before_target=False,
):
    manifest_venues = manifest_venues or {}
    # Match Massive-STEPS STHGCN remove_unseen_user_poi: drop eval samples whose user
    # or target POI is absent from train. Train defines the vocab, so this only bites val/test.
    remove_unseen = bool(cfg.get("remove_unseen_user_poi", True))
    stats = {
        "n_rows": len(rows),
        "n_duplicate_rows": 0,
        "n_tie_groups": 0,
        "n_target_positions": 0,
        "n_tie_excluded": 0,
        "n_manifest_venue_mismatch": 0,
        "manifest_venue_mismatch_keys": [],
        "n_unseen_user_targets": 0,
        "n_oov_targets": 0,
        "n_closed": 0,
        "remove_unseen_user_poi": remove_unseen,
    }
    examples = []
    offset = cfg["utc_offset_hours"]
    for (user_id, trail_id), events, dropped in ordered_trails(rows):
        stats["n_duplicate_rows"] += dropped
        spans = tie_spans(events)
        stats["n_tie_groups"] += len(spans)
        positions = target_positions(len(events), split, cfg, manifest_index, user_id, trail_id)
        for target_index in positions:
            if target_index < 1 or target_index >= len(events):
                raise ValueError(f"bad target index {target_index} on {split} {trail_id}")
            stats["n_target_positions"] += 1
            window_start = max(0, target_index - int(cfg["max_history"]))
            if not cfg["trust_row_order"] and depends_on_tie(target_index, window_start, spans):
                stats["n_tie_excluded"] += 1
                continue
            target = events[target_index]
            venue_key = (split, user_id, str(trail_id), int(target_index))
            expected = manifest_venues.get(venue_key)
            if expected is not None and int(target["venue_id"]) != int(expected):
                stats["n_manifest_venue_mismatch"] += 1
                stats["manifest_venue_mismatch_keys"].append(list(venue_key))
                continue
            if remove_unseen and split != "train" and user_id not in vocab.user_to_uid:
                stats["n_unseen_user_targets"] += 1
                continue
            if int(target["venue_id"]) not in vocab.poi_to_out:
                stats["n_oov_targets"] += 1
                continue
            origins = None
            if context_by_user is None:
                history = events[window_start:target_index]
            else:
                sequence = merge_context_history(
                    events,
                    target_index,
                    context_by_user.get(user_id, []),
                    time_policy=time_policy,
                )
                local_target = len(sequence) - 1
                window_start = max(0, local_target - int(cfg["max_history"]))
                if not cfg["trust_row_order"] and depends_on_tie(local_target, window_start, tie_spans(sequence)):
                    stats["n_tie_excluded"] += 1
                    continue
                history = sequence[window_start:local_target]
                origins = [int(event.get("_split_order", 2)) for event in history]
            if not history:
                stats["n_tie_excluded"] += 1
                continue
            as_of_time = history[-1]["time"]
            if force_as_of_before_target:
                # Signals see everything with unix <= target_unix-1 (target excluded).
                as_of_time = target["time"]
                # make_example converts via to_unix; pass a one-second-earlier stamp by
                # storing target_time and letting the caller adjust — use history last
                # when it is already < target, else keep last history time.
                if as_of_time >= target["time"]:
                    # include_all may place train/val after target in the window; clamp
                    # as_of to the latest history event strictly before target when any.
                    before = [event["time"] for event in history if event["time"] < target["time"]]
                    as_of_time = before[-1] if before else history[-1]["time"]
            example = make_example(
                history=history,
                vocab=vocab,
                uid_raw=user_id,
                y=vocab.output_id(target["venue_id"]),
                event_key=f"{cfg['city']}|{split}|{user_id}|{trail_id}|{target_index}",
                as_of=as_of_time,
                target_time=target["time"],
                offset_hours=offset,
                split=split,
                trail_id=trail_id,
                target_index=target_index,
                origins=origins,
            )
            if force_as_of_before_target:
                # Override unix as_of to target_unix - 1 so signal tables exclude the label.
                example["as_of"] = int(example["target_time"]) - 1
            examples.append(example)
    stats["n_closed"] = len(examples)
    # Coverage denominator: requested targets that are ordered and agree with the manifest.
    # Unseen-user and OOV targets stay in this count. Tie drops and venue mismatches do not.
    stats["n_valid_targets"] = (
        stats["n_target_positions"] - stats["n_tie_excluded"] - stats["n_manifest_venue_mismatch"]
    )
    return examples, stats


def build_all_examples(splits, vocab, cfg, manifest_index=None, manifest_venues=None):
    manifest_index = manifest_index or {}
    manifest_venues = manifest_venues or {}
    context = cfg.get("test_context", "train")
    time_policy = cfg.get("causal_train_val_mode", "include_all")
    apply_to_train = bool(cfg.get("causal_apply_to_train", False))
    context_by_user = None
    if context == "train_val":
        # Test histories may read train and validation. Train and validation examples stay inside their split.
        context_by_user = defaultdict(list)
        for order, split_name in ((0, "train"), (1, "validation")):
            for row in splits.get(split_name, []):
                item = dict(row)
                item["_split_order"] = order
                context_by_user[_json_user(row["user_id"])].append(item)
        test_time_policy = "strict_time"
        force_as_of = False
    elif context == "causal_all":
        # Signal tables are always causal_all for every split; history merge is optional.
        widen = bool(cfg.get("causal_widen_history", True))
        scope = cfg.get("causal_index_scope", "all")
        context_by_user = None
        if widen:
            context_by_user = defaultdict(list)
            # Match index scope for history pool (train-only sanity keeps trail-like merge).
            split_order = ((0, "train"),) if scope == "train" else ((0, "train"), (1, "validation"), (2, "test"))
            for order, split_name in split_order:
                for row in splits.get(split_name, []):
                    item = dict(row)
                    item["_split_order"] = order
                    context_by_user[_json_user(row["user_id"])].append(item)
        test_time_policy = time_policy if time_policy in ("strict_time", "include_all") else "include_all"
        force_as_of = True
    else:
        test_time_policy = "strict_time"
        force_as_of = False
    examples = {}
    stats = {}
    for split, rows in splits.items():
        use_context = None
        policy = "strict_time"
        force = False
        if context_by_user is not None and split == "test":
            use_context = context_by_user
            policy = test_time_policy
            force = force_as_of
        elif context_by_user is not None and apply_to_train and split in ("train", "validation"):
            # Matched train/val/test history pool (still strict_time on train/val).
            use_context = context_by_user
            policy = "strict_time"
            force = force_as_of
        examples[split], stats[split] = build_split(
            rows,
            split,
            vocab,
            cfg,
            manifest_index,
            manifest_venues,
            context_by_user=use_context,
            time_policy=policy,
            force_as_of_before_target=force,
        )
    return examples, stats


def resolve_cutoff(train_examples, cfg):
    if cfg.get("prior_cutoff"):
        stamp = parse_timestamp(cfg["prior_cutoff"])
        if isinstance(stamp, datetime):
            return to_unix(stamp, cfg["utc_offset_hours"])
    times = sorted(int(example["target_time"]) for example in train_examples)
    if not times:
        raise ValueError("no training examples to place the prior cutoff")
    quantile = float(cfg["prior_cutoff_quantile"])
    if not 0.0 < quantile < 1.0:
        raise ValueError("prior_cutoff_quantile must be between 0 and 1")
    position = min(len(times) - 1, max(0, int(quantile * len(times))))
    return int(times[position])


def reference_examples(examples, cutoff_unix):
    return [example for example in examples if int(example["target_time"]) < int(cutoff_unix)]


def train_poi_counts(examples, n_poi):
    counts = np.zeros(n_poi, dtype=np.int64)
    for example in examples:
        counts[int(example["y"])] += 1
    return counts


def head_threshold(counts, quantile):
    positive = counts[counts > 0]
    if positive.size == 0:
        return 0
    return float(np.quantile(positive.astype(np.float64), float(quantile)))


def save_examples(path, examples, fingerprint):
    torch.save(
        {
            "feature_version": FEATURE_VERSION,
            "time_fields": list(TIME_FIELDS),
            "loc_fields": list(LOC_FIELDS),
            "vocab_fingerprint": fingerprint,
            "splits": examples,
        },
        path,
    )


def load_examples(path, fingerprint):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob["feature_version"] != FEATURE_VERSION:
        raise ValueError(
            f"feature version {blob['feature_version']} != {FEATURE_VERSION}; rebuild examples"
        )
    if list(blob.get("time_fields", [])) != list(TIME_FIELDS) or list(blob.get("loc_fields", [])) != list(LOC_FIELDS):
        raise ValueError("example time/location columns do not match this code; rebuild examples")
    if blob["vocab_fingerprint"] != fingerprint:
        raise ValueError("examples were built for a different vocab")
    return blob["splits"]


def load_city_tabular(dataset_id, dataset_config, revision, category_field):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("pip install datasets  # required to read Massive-STEPS") from exc
    kwargs = {}
    if revision:
        kwargs["revision"] = revision
    dataset = load_dataset(dataset_id, dataset_config, **kwargs)
    splits = {}
    for split in dataset:
        rows = []
        for index, record in enumerate(dataset[split]):
            category = record[category_field]
            rows.append(
                {
                    "trail_id": str(record["trail_id"]),
                    "user_id": int(record["user_id"]),
                    "venue_id": int(record["venue_id"]),
                    "category_id": "" if category is None else str(category),
                    "time": parse_timestamp(record["timestamp"]),
                    "lat": None if record["latitude"] is None else float(record["latitude"]),
                    "lon": None if record["longitude"] is None else float(record["longitude"]),
                    "source_index": index,
                }
            )
        splits[split] = rows
    return splits
