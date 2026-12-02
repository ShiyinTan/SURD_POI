# Code index

Spec: `SURD_POI_Efficient_Scoring_Design2.md`. One city, one training vocabulary. The model scores every train POI. It does not take a candidate list.

A query is 128-d by default: 16 trajectory blocks (112) plus a user block (16). The logit of POI `y` is `q · W[y] + b[y]`. The same 17 dots and the bias are what `explain_one` returns.

## Change a hyperparameter

Edit `configs/city.yaml`. `scripts/prepare.py`, `scripts/train.py`, and `scripts/evaluate.py` read that file (train also stores a copy in the checkpoint).

| Knob | Key |
|---|---|
| City and split protocol | `dataset_id`, `city`, `train_targets`, `eval_targets`, `trust_row_order`, `max_history` |
| Clock | `utc_offset_hours` (naive timestamps are civil time; unix uses this fixed offset) |
| Category key | `category_field` (`venue_category_id` or `venue_category_id_code`) |
| Encoder | `encoder_dim`, `encoder_layers`, `attention_heads`, `ffn_dim`, `interaction_dim` |
| User | `user_mode` (`lookup`, `gnn`, `none`), `user_dim`, `snapshot_dir` |
| Loss and fit | `lambda_surd`, `lr`, `epochs`, `batch_size`, `seed` |
| Prior | `prior_cutoff` or `prior_cutoff_quantile`, `kappa_n`, `kappa_I`, `n_clusters`, `id_hash_dim`, `summary_decay`, `kmeans_iters`, `hash_seed` |
| Metrics | `topk`, `score_chunk`, `head_quantile` |

`history_widths: null` keeps the defaults below. A list of 16 positive ints overrides them. `output_dim` must equal the sum of those widths plus `user_dim`.

## Change a module

Block order is the one list everything else slices. Do not re-declare it.

| Edit | File | Symbol |
|---|---|---|
| Block names, default widths, SURD column names | `src/model/blocks.py` | `BLOCK_NAMES`, `DEFAULT_HISTORY_WIDTHS`, `surd_column_names` |
| Source Transformer | `src/model/blocks.py` | `SourceEncoder`, `CausalEncoder` |
| 16 gated trajectory blocks | `src/model/blocks.py` | `InteractionBlocks` |
| User lookup / frozen graph snapshots | `src/model/users.py` | `LookupUserProvider`, `SnapshotUserProvider`, `SnapshotStore.latest` |
| Query, `W`, `b`, per-POI explanation | `src/model/recommender.py` | `encode_query`, `forward`, `explain_one` |
| Cross-entropy and SURD KL | `src/model/objectives.py` | `training_step`, `prior_loss`, `PriorDecoder` |
| Time (6) and location (8) layout | `src/data/features.py` | `TIME_FIELDS`, `LOC_FIELDS`, `prefix_arrays` |
| Vocab, trails, prefixes | `src/data/massive_steps.py` | `fit_city_vocab`, `ordered_trails` (yields key, events, n_duplicates), `build_split` |
| Quantizer, joint counts, 26-d prior | `src/data/surd.py` | `fit_four_source_quantizers`, `count_joint`, `allocate_26`, `make_26d_prior_from_marginals` |
| Top-k, rank, Recall / NDCG / MRR | `src/evaluate.py` | `exact_blockwise_topk`, `true_ranks`, `ranking_metrics` |

Default history widths, in `BLOCK_NAMES` order: base 12, then P C T L at 8, six pairs at 8, four triples and PCTL at 4. Pairs are `PC PT PL CT CL TL`. Triples are `PCT PCL PTL CTL`.

SURD columns follow that multi-source order: 4 unique, 11 redundant, 11 synergistic. The user block is not in the prior. `PriorDecoder` maps the base block (width 12) to the 11 redundant shares.

Heads: `encoder_dim / attention_heads` (8 with the default 32 / 4). The feed-forward width is `ffn_dim` (128). Each encoder is its own weights. The position table is shared. LayerNorm is on each encoder layer so padded steps do not need dropout. Dropout is off.

A padded query does not attend, and a real query does not attend to padded keys or to future keys.

## Data flow

`scripts/prepare.py` writes one directory:

| File | Contents |
|---|---|
| `vocab.json` | Train POIs, categories, users, fingerprint. Output row `i` is `pois[i]`. |
| `examples.pt` | Per-split prefixes. Model inputs are unpadded numpy arrays. |
| `quantizer.npz` | Per-source mean, std, k-means centers. Fit on train targets strictly before the cutoff. |
| `prior.npz` | `raw`, `normalized`, `teacher`, `weight`, `valid`, cutoff, column names. |
| `manifest.json` | Counts, OOV, tie drops, cutoff, head threshold, trail-key conflicts. |
| `config.yaml` | The yaml used for that prepare. |

POI ids: pad 0, unknown 1, known input = output index + 2. Category ids have their own pad and unknown. User id 0 is unknown. Exact duplicate rows are dropped. Two visits to the same POI at different times are kept. `trust_row_order: false` drops any sample whose window overlaps a same-timestamp group.

The reference segment is train examples with `target_time < cutoff`. The auxiliary loss sees only rows with `as_of >= cutoff`. Main cross-entropy uses every closed-set training prefix.

Train targets are all prefixes (`m - 1` samples from a trail of length `m`, history = the last `max_history` check-ins before the target). Validation and test are last-only, unless `eval_targets: manifest`. A manifest is a JSON list of `{split, user_id, trail_id, target_index}`.

Graph snapshots are external `.npz` files (`vectors`, `user_keys`, `user_rows`, `city`, `snapshot_id`, `data_cutoff`, `param_cutoff`, `available_time`, `version`). A sample may use a snapshot only when all three times are `<= as_of`. The latest of those is kept. Missing rows and zero vectors are missing users. `scripts/train.py` saves `checkpoints/best.pt` by validation NDCG@10. The checkpoint stores the config, seed, vocab fingerprint, block signature, feature version, user mode, and snapshot manifest. Evaluate refuses a mismatch.

`src/data/features.py` `FEATURE_VERSION` is `v1`. Bump it if the 6- or 8-column layout changes; old example files then fail on load.

Head POIs are those whose train-target count is at or above `head_quantile` of the positive counts (default 0.8).

## Run

From the repo root, with `numpy`, `pyyaml`, and `torch`. Real Massive-STEPS also needs `datasets` (`requirements.txt`).

```bash
python scripts/prepare.py --config configs/city.yaml --synthetic --out artifacts/synthetic
python scripts/train.py --config configs/city.yaml --data artifacts/synthetic --epochs 1
python scripts/evaluate.py --data artifacts/synthetic --ckpt artifacts/synthetic/checkpoints/best.pt --split test
```

Drop `--synthetic` to download `dataset_id` / `dataset_config` from the Hugging Face hub.

```bash
python tests/test_contract.py
```

Checks the width identity, tie-aware top-k, user-block ablation, snapshot cutoff, SURD allocation, prefix rules, and one synthetic train step.

## Not in this tree

A plain output head, and the older history-only model with a 28-d base, are comparisons named in the spec. They are not modules here. `user_mode: none` is the same 17-block model with a zero user block.
