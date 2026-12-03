# Code index

Spec: `SURD_POI_Efficient_Scoring_Design2.md`. One city, one training vocabulary. The model scores every train POI. A query is 128-d by default: 16 trajectory blocks (112) plus a user block (16). The logit of POI `y` is `q · W[y] + b[y]`. `explain_one` returns those 17 dots and the bias.

Edit hyperparameters in `configs/city.yaml`. Edit block order only in `src/model/blocks.py`.

## Hyperparameters

| YAML key | Default | Where it is read |
|---|---|---|
| `dataset_id`, `dataset_config`, `revision` | Massive-STEPS Shanghai, `tabular`, null | `scripts/prepare.py` → `load_city_tabular` |
| `city` | `shanghai` | vocab, `batch.city`, snapshot `city`. Strings must match exactly |
| `category_field` | `venue_category_id` | `fit_city_vocab` (`venue_category_id` or `venue_category_id_code`) |
| `utc_offset_hours` | 8 | `features.to_unix`. Naive stamps are civil time; this offset makes unix |
| `timezone_name` | `Asia/Shanghai` | recorded next to the offset. The clock path uses `utc_offset_hours` |
| `train_targets` | `all_prefixes` | `target_positions`. A trail of length `m` yields `m - 1` targets |
| `eval_targets` | `last_only` | `target_positions`. `manifest` reads `eval_manifest` |
| `eval_manifest` | null | `load_eval_manifest`. JSON list of `{split, user_id, trail_id, target_index, venue_id?, city?}` |
| `trust_row_order` | false | `build_split`. See Protocol |
| `max_history` | 50 | window in `build_split`; position table in `SourceEncoder` |
| `encoder_dim` | 32 | `SourceEncoder`. Head width is `encoder_dim / attention_heads` |
| `encoder_layers` | 2 | `CausalEncoder` |
| `attention_heads` | 4 | `MultiHeadSelfAttention` |
| `ffn_dim` | 128 | `EncoderLayer` (32 → 128 → 32 with the defaults) |
| `interaction_dim` | 8 | `InteractionBlocks.to_interaction` |
| `history_widths` | null | `history_widths`. null keeps `DEFAULT_HISTORY_WIDTHS` |
| `user_dim` | 16 | user block. Outside the SURD norm |
| `user_mode` | `lookup` | `build_recommender`: `lookup`, `gnn`, or `none` |
| `output_dim` | 128 | must equal `sum(history_widths) + user_dim` |
| `snapshot_dir` | null | `load_snapshot_dir` when `user_mode` is `gnn` |
| `lambda_surd` | 0.1 | `training_step` |
| `batch_size` | 64 | `iter_batches`. Batches are sorted by `(target_time, event_key)` |
| `lr` | 0.001 | Adam in `scripts/train.py` |
| `epochs` | 5 | `scripts/train.py` |
| `seed` | 0 | `set_seed`, and k-means (`seed + source index`) |
| `topk` | 5, 10, 20 | `ranking_metrics` |
| `score_chunk` | 4096 | `exact_blockwise_topk`, `true_ranks` |
| `prior_cutoff` | null | `resolve_cutoff`. A timestamp, or null to use the quantile |
| `prior_cutoff_quantile` | 0.8 | `resolve_cutoff` |
| `kappa_n`, `kappa_I` | 10, 0.5 | `make_26d_prior_from_marginals`. Both must be > 0 |
| `n_clusters` | 8 | `fit_four_source_quantizers` |
| `id_hash_dim`, `hash_seed` | 8, 0 | `hash_embed` for P and C |
| `summary_decay` | 0.5 | `summarize_sequence` (last, decayed mean, mean, log1p length) |
| `kmeans_iters` | 25 | `kmeans`. Nearest center; smaller index wins ties |
| `head_quantile` | 0.8 | `head_threshold` on positive train-target counts |

`history_widths: null` is the table below. A list of 16 positive ints overrides the widths only. Names stay in `BLOCK_NAMES`.

## Blocks

Index, name, default width. SURD columns are defined by `surd_column_names()`: `U_P U_C U_T U_L`, then `R_*` for the 11 multi-source names, then `S_*` for the same 11. The base block is the total redundancy; `PriorDecoder` splits it into the 11 `R_*` shares. The user block has no prior column.

| i | name | width | reads | role |
|---|---|---|---|---|
| 0 | base | 12 | P, C, T, L | redundancy mass, split into 11 R |
| 1 | P | 8 | P | `U_P` |
| 2 | C | 8 | C | `U_C` |
| 3 | T | 8 | T | `U_T` |
| 4 | L | 8 | L | `U_L` |
| 5–10 | PC, PT, PL, CT, CL, TL | 8 | that pair | `S` of that pair |
| 11–14 | PCT, PCL, PTL, CTL | 4 | that triple | `S` of that triple |
| 15 | PCTL | 4 | all four | `S_PCTL` |
| 16 | user | 16 | user provider | outside the prior |

To add or drop a source subset, edit `SOURCES` or the combinations that build `MULTIS` in `src/model/blocks.py`, and keep `DEFAULT_HISTORY_WIDTHS` the same length. `surd_column_names`, `PriorDecoder`, and the checkpoint block signature follow that list. Set `output_dim` to the new history sum plus `user_dim`.

## Feature columns

`FEATURE_VERSION` is `v1` in `src/data/features.py`. Bump it when the column layout changes. `examples.pt` and checkpoints store `time_fields` and `loc_fields`; load and evaluate refuse a mismatch.

Time `[N, 6]`: 0 `hour_sin`, 1 `hour_cos`, 2 `dow_sin`, 3 `dow_cos`, 4 `log_gap_hours`, 5 `gap_valid`.

Location `[N, 8]`: 0 `x`, 1 `y`, 2 `z` (unit sphere), 3 `log_dist_km`, 4 `az_sin`, 5 `az_cos`, 6 `coord_valid`, 7 `step_valid`.

Hour is continuous. `weekday()` makes Monday 0. Haversine uses radius 6371 km. A zero move has direction 0. Latitude outside [-90, 90] or longitude outside [-180, 180] is missing (`coord_valid` 0). The first step of the stored window has `gap_valid` 0 and `step_valid` 0.

POI input ids: pad 0, unknown 1, known = output index + 2. Category ids have their own pad and unknown. User id 0 is unknown. Output row `i` is `vocab.pois[i]`, train venues sorted by venue id.

## Protocol

- History is the last `max_history` check-ins before the target. `as_of` is the last history time. `target_time` is for the cutoff and for audit.
- Reference fit (quantizer and prior): train examples with `target_time < cutoff`.
- Auxiliary loss: rows with `as_of >= cutoff`. Main cross-entropy uses every closed-set training prefix.
- A snapshot is usable when `data_cutoff`, `param_cutoff`, and `available_time` are all `<= as_of`. `SnapshotStore.latest` then picks the greatest `data_cutoff`, then `param_cutoff`, then `available_time`. A missing row or a near-zero vector is a missing user.
- `trust_row_order: false` drops a sample whose window overlaps a same-timestamp group (`n_tie_excluded`). `true` keeps `source_index` as the order inside that group.
- An OOV history POI or category becomes unknown. An OOV target is counted (`n_oov_targets`) and not emitted.
- A manifest `venue_id` that disagrees with the event is counted (`n_manifest_venue_mismatch`) and not emitted. It is left out of `n_valid_targets`. A manifest `city` that disagrees with the config raises.
- `n_valid_targets = n_target_positions - n_tie_excluded - n_manifest_venue_mismatch`. Coverage is `n_closed / n_valid_targets`.
- Exact duplicate rows are dropped. Two visits to the same POI at different times stay. The same `(user, trail)` in two splits is listed under `conflicts` and is not merged.
- Ranking groups `known_user` / `unknown_user` use the provider mask (a usable vector). For `lookup` that mask is `uid != 0`. For `gnn` it is the snapshot mask. For `none` every row is unknown.
- A head POI has train-target count at or above `head_quantile` of the positive counts.
- Rank ties break by higher score, then smaller output row. Recall@K is a hit rate. NDCG@K is `1/log2(rank+1)` on a hit and 0 otherwise. MRR is the mean of `1/rank`.

## Modules

| Edit | File | Symbol |
|---|---|---|
| Block names, widths, SURD column names | `src/model/blocks.py` | `BLOCK_NAMES`, `DEFAULT_HISTORY_WIDTHS`, `surd_column_names` |
| Source Transformer | `src/model/blocks.py` | `SourceEncoder`, `CausalEncoder`, `EncoderLayer` |
| 16 gated trajectory blocks | `src/model/blocks.py` | `InteractionBlocks` |
| User lookup / frozen graph snapshots | `src/model/users.py` | `LookupUserProvider`, `SnapshotUserProvider`, `SnapshotStore.latest` |
| Query, `W`, `b`, per-POI explanation | `src/model/recommender.py` | `encode_query`, `forward`, `explain_one` |
| Cross-entropy and SURD KL | `src/model/objectives.py` | `training_step`, `prior_loss`, `PriorDecoder` |
| Time and location layout | `src/data/features.py` | `TIME_FIELDS`, `LOC_FIELDS`, `prefix_arrays` |
| Vocab, trails, prefixes, cutoff, HF cache | `src/data/massive_steps.py` | `fit_city_vocab`, `build_split`, `resolve_cutoff`, `configure_hf_cache` |
| Quantizer, joint counts, 26-d prior | `src/data/surd.py` | `fit_four_source_quantizers`, `count_joint`, `allocate_26`, `make_26d_prior_from_marginals` |
| Top-k, rank, Recall / NDCG / MRR, mean and median rank | `src/evaluate.py` | `exact_blockwise_topk`, `true_ranks`, `ranking_metrics`, `run_ranking` |
| YAML load | `src/config.py` | `load_config` |
| All 15 cities, 4 GPUs | `scripts/run_all.py` | `CITIES`, `assign_cities`, `run_city`, `launch` |

Fixed choices in those modules: post-norm ReLU encoders, one shared position table, separate encoder weights, dropout off. `W` is `N(0, 0.02)`, `b` is 0, and `W` is separate from the POI embedding. Gate weights start at 0, so the scale is `2 * sigmoid(0) = 1`. The prior KL uses natural log. Its denominator is the number of unique eligible labels in the step, including zero-weight rows. A non-zero allocation gap is stored on the prior; the teacher row is the raw 26-vector divided by its sum.

## Prepare outputs

`scripts/prepare.py` writes one directory:

| File | Contents |
|---|---|
| `vocab.json` | Train POIs, categories, users, fingerprint |
| `examples.pt` | Per-split prefixes, feature version, time and location field names |
| `quantizer.npz` | Per-source mean, std, centers. `meta.reference_cutoff` is the cutoff |
| `prior.npz` | `raw`, `normalized`, `teacher`, `weight`, `valid`, `gap`, cutoff, column names |
| `manifest.json` | Counts, OOV, tie drops, venue mismatches, cutoff, head threshold, conflicts |
| `config.yaml` | The yaml used for that prepare |

`scripts/train.py` writes `checkpoints/best.pt` (best validation NDCG@10) and `checkpoints/last.pt`. Each stores the config, seed, vocab fingerprint, block signature, feature version, time and location field names, user mode, snapshot manifest, and prior cutoff. Evaluate refuses a mismatch. In `gnn` mode it also refuses a snapshot directory whose manifest differs from the checkpoint.

## Tests

`tests/test_contract.py` locks the spec checks:

| Test | Invariant |
|---|---|
| `test_widths` | 16 history blocks, 112 + 16 = 128, 11 multi-source names |
| `test_window_flags_and_geometry` | first-step flags, haversine, missing and out-of-range coordinates |
| `test_all_prefix_and_future_does_not_enter_history` | length-4 trail → 3 samples; the target does not enter the features |
| `test_truncated_window_clears_the_first_step` | a truncated window still zeros its own first step |
| `test_tie_exclusion_and_duplicates` | tie windows drop; exact duplicate rows drop; repeat POIs stay |
| `test_oov_history_and_padding` | unknown history ids, right padding |
| `test_manifest_reconcile` | matched / OOV / mismatch books; a foreign manifest city raises |
| `test_hand_allocation` | the hand-worked 26-d allocation |
| `test_joint_conserves_and_shrinks` | teacher sums to 1; shrinkage weight |
| `test_query_ignores_future_and_explains_logit` | 17 dots + bias = logit |
| `test_gates_start_open` | gate weights and biases are 0 |
| `test_sources_do_not_cross_and_attention_is_causal` | each encoder sees only its source; earlier steps ignore a later POI |
| `test_user_block_difference_and_unknown_user` | unknown user block is 0; logit delta is the user-block delta |
| `test_mechanism_table` | the spec's theatre / breakfast arithmetic |
| `test_prior_ignores_user_columns` | prior loss ignores `W[:, 112:]`; R shares sum to the base share |
| `test_training_step_matches_cross_entropy` | cutoff gate on the auxiliary term |
| `test_ties_and_block_topk` | block top-k matches a full sort with the same tie rule |
| `test_earlier_sample_cannot_read_later_snapshot` | cutoffs and greatest-data-cutoff selection |
| `test_synthetic_prepare_train_eval` | prepare, two train steps, evaluate |

## Run

From the repo root, with `numpy`, `pyyaml`, and `torch` (`requirements.txt`). Real Massive-STEPS also needs `datasets`. Use `python3` when `python` is not on `PATH`.

```bash
python3 scripts/run_all.py
python3 scripts/prepare.py --config configs/city.yaml --synthetic --out artifacts/synthetic
python3 scripts/train.py --config configs/city.yaml --data artifacts/synthetic --epochs 1
python3 scripts/evaluate.py --data artifacts/synthetic --ckpt artifacts/synthetic/checkpoints/best.pt --split test
python3 tests/test_contract.py
```

`scripts/run_all.py` is the all-city entry. It deals the 15 Massive-STEPS cities round-robin across GPU ids `0,1,2,3` and does not check whether a card is free. If `results/<city>/prepared/` has no vocab, examples, quantizer, prior, and manifest, that city is downloaded (`datasets.load_dataset`) and prepared. Metrics, wall time, CPU time, process RSS, and GPU memory land in `results/`. Shanghai, for example, is `results/shanghai/`.

| Path | Contents |
|---|---|
| `results/<city>/config.yaml` | City yaml: dataset id, fixed UTC offset, topk `1,5,10,20` |
| `results/<city>/prepared/` | Vocab, examples, quantizer, prior, checkpoints |
| `results/<city>/run.json` | Full metrics, timing, memory, data counts |
| `results/<city>/log.txt` | Worker stdout |
| `results/summary.csv` | One row per city, including grouped Acc/Recall/NDCG |
| `results/summary.md` | Short test-set table |
| `results/summary.json` | The run.json files together |

Acc@K in the summary is Recall@K. Each sample has one target. `--cities shanghai,tokyo` runs a subset. `--resume` skips a city whose `run.json` already says `ok`. `--reprepare` rebuilds the prepared files. `results/` is gitignored.

Downloads ignore an existing `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, or `XDG_CACHE_HOME` (including a read-only path such as `/data2/tan`). The runner sets those three HF variables to `results/hf-cache` before importing `datasets`. `scripts/prepare.py` uses the same directory. `--hf-cache PATH` or the env var `SURD_HF_CACHE` moves it. A token is optional: export `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) to raise the hub rate limit and skip the unauthenticated warning. Public Massive-STEPS datasets download without a token. Do not commit the token.

Drop `--synthetic` on `scripts/prepare.py` to download `dataset_id` / `dataset_config` from the Hugging Face hub. `artifacts/` is gitignored.

## Not in this tree

The spec names a plain output head and an older history-only model with a 28-d base as comparisons. `user_mode: none` is the 17-block model with a zero user block.
