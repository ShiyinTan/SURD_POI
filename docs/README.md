# Code index

Spec: `SURD_POI_Efficient_Scoring_Design2.md`. One city, one training vocabulary. The model scores every train POI. A query is 128-d by default: 16 trajectory blocks (112) plus a user block (16). The logit of POI `y` is `q · W[y] + b[y]`. `explain_one` returns those 17 dots and the bias.

Edit the shared defaults in `configs/city.yaml`. Each city has `configs/<city>/base.yaml` (dataset, clock, topk) with those signals off. A setting lives in `configs/<city>/<setting>.yaml` and is the only place a new flag is turned on. The Tokyo climb order is `climb-plan.md` at the repo root. Edit block order only in `src/model/blocks.py`.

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
| `snapshot_dir` | null | `load_snapshot_dir` when `user_mode` is `gnn`. null → `prepared/user_gnn_snapshots` |
| `user_gnn_dim` | 16 | train-only user–user snapshot width. Ignored unless `user_mode` is `gnn` |
| `user_gnn_hops` | 2 | LightGCN-style propagation depth before truncated SVD |
| `user_gnn_min_overlap` | 1 | shared-POI minimum for a user–user edge |
| `user_gnn_seed` | 0 | reserved seed for the snapshot builder (SVD path is already deterministic) |
| `lambda_surd` | 0.1 | `training_step` |
| `batch_size` | 64 | `iter_batches`. Batches are sorted by `(target_time, event_key)` |
| `lr` | 0.001 | Adam in `scripts/train.py` |
| `epochs` | 100 | `scripts/train.py`. Upper bound. Checkpoint is the best tracked metric on `select_by` |
| `early_stop_patience` | 30 | Stop after this many epochs with no strict rise in the tracked metric. A tie still updates `best.pt`. 0 runs every epoch |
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
| `use_popularity` | false | global log1p check-in count at `as_of`. See Candidate signals |
| `use_user_popularity` | false | this user's log1p counts. The current window is added when it is not already in the table |
| `use_user_category` | false | the user's category counts, copied onto POIs of that category |
| `use_repeat` | false | recency-weighted counts inside the current window. `repeat_decay` (0.5) |
| `use_distance` | false | `exp(-km / distance_km)` from the last valid point to each POI. `distance_km` is 5 |
| `use_hour_popularity` | false | log1p count of POIs visited at the civil hour of `as_of` |
| `use_category_transition` | false | log1p of POIs that followed the last category |
| `use_user_category_transition` | false | log1p of POIs this user visited after leaving a POI of the last category |
| `use_transition` | false | log1p of 1-hop departures from the last POI |
| `use_multihop` | false | log1p of a `multihop_hops`-step walk from the last POI. `multihop_hops` is 2 |
| `use_user_transition` | false | log1p of this user's own departures from the last POI |
| `use_user_recency` | false | log1p of `repeat_decay` ** steps since this user's last visit to each POI |
| `use_collab` | false | log1p of other users' visits, only users who share at least `collab_min_overlap` POIs. Own visits are excluded |
| `use_pair` | false | log1p of this user's arrivals after the last two known POIs |
| `use_tfidf` | false | `log1p(user count) - log1p(global count)`. May be negative; the scale can flip the sign |
| `use_how` | false | log1p of this user's visits in the civil hour-of-week bin of `as_of` (`0..167`) |
| `use_session` | false | log1p of this user's transitions from the last POI with previous check-in within `session_gap_hours` |
| `use_knn` | false | hard top-`knn_m` nearest POIs to the last point (1 inside, 0 outside) |
| `use_user_shrink` | false | log1p of `(count + alpha * global_rate) / (1 + alpha)` with `shrink_alpha` |
| `collab_min_overlap` | 1 | shared-POI minimum for `use_collab`. Integer >= 1. Ignored when the flag is off |
| `session_gap_hours` | 6 | max hours between previous check-in and arrival for `use_session` |
| `knn_m` | 20 | neighborhood size for `use_knn` |
| `shrink_alpha` | 5 | shrink strength for `use_user_shrink` |
| `use_ppr` | false | log1p Personalized PageRank mass from the last POI (`ppr_alpha`, `ppr_iters`) |
| `use_transition_decay` | false | time-decayed one-hop counts (`trans_decay_hours`) |
| `use_cat_walk` | false | 2-hop walk restricted to the last POI majority category |
| `ppr_alpha` | 0.5 | PPR restart probability |
| `ppr_iters` | 10 | PPR iterations |
| `trans_decay_hours` | 24 | decay timescale for `use_transition_decay` |
| `use_user_multihop` | false | log1p walk on this user's own trail graph from the last POI |
| `user_multihop_hops` | 2 | hop count for `use_user_multihop` |
| `test_context` | `train` | `train_val` lets test histories and test signal tables read train and validation |
| `remove_unseen_user_poi` | true | drop val/test samples whose user or target POI is absent from train (STHGCN) |
| `protocol` | `sthgcn` | tag written into `run.json` / `climb_history.csv` |
| `select_by` | `test` | `test` scores the test split every epoch and keeps the best checkpoint on `select_metric`; `val` keeps the best validation one |
| `select_metric` | `recall@1` | `ndcg@10`, `ndcg@5`, `recall@1`, `recall@5`, or `composite` (`select_w_a1`·Acc@1 + `select_w_a5`·Acc@5 + `select_w_n5`·NDCG@5). Recall@K is Acc@K. `composite` is opt-in per setting |
| `freeze_signal_scales` | false | keep scales at `scale_init` (default 1) and train the SURD weights only |
| `scale_init` | 1 for every flag | optional map from a signal flag to its starting scale |
| `eval_test_every_epoch` | true | log test metrics every epoch. `select_by: test` does this even when the flag is false |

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

`hist_origin` on an example is not a model input. It records whether a history check-in came from train (0), validation (1), or the current trail (2), so a candidate signal does not add a visit that is already in its table.

## Candidate signals

`src/data/signals.py` builds the tables. `src/model/signals.py` adds one learned scale per flag. The scale starts at 1. The logit is `q · W[y] + b[y]` plus those terms. `explain_one` is still the 17 block dots and the bias; it does not include the extra terms.

A count at `as_of` includes check-ins with time `<= as_of`. The target is later, so it is not in the count. User id 0 stays empty. Prepare always writes `signals_train.npz` and `signals_train_val.npz`. Training and validation read the train table. The test split reads `signals_train_val.npz` only when `test_context` is `train_val`.

`test_context: train_val` also builds each test example's history from that user's train and validation check-ins before the target, then the test trail, truncated to `max_history`. Train and validation examples stay inside their own split. Edges do not cross from train into validation. Prepare and train have to use the same config: the extended history is stored in `examples.pt`, and a later yaml cannot put it back.

Turn a flag on in `configs/<city>/<setting>.yaml`. The small-city settings are `popularity`, `signals`, `graph`, `testcontext`, and `select_test` for beijing, shanghai, tokyo, palembang, and melbourne. Tokyo also has `habits`, `all`, `all-early`, `all-early-user-gnn` (`user_mode: gnn` on the all-early stack), `probe`, `user_category_transition`, `collab` (that flag alone), `pair` (that flag alone), `fpmc` (user frequency plus the global one-hop), and `tfidf` (user vs global log1p contrast). `configs/city.yaml` and `configs/<city>/base.yaml` keep every new flag off and keep `user_mode: lookup`. `use_collab`, `use_pair`, and `use_tfidf` read the existing v2 user tables, so they do not need a new `signals_*.npz`. For `user_mode: gnn`, `scripts/prepare.py` / `scripts/run_all.py` build a train-only user–user snapshot under `prepared/user_gnn_snapshots` when missing (`scripts/build_user_gnn_snapshot.py`). The order of Tokyo runs is `climb-plan.md`.

## Protocol

- History is the last `max_history` check-ins before the target. `as_of` is the last history time. `target_time` is for the cutoff and for audit.
- Reference fit (quantizer and prior): train examples with `target_time < cutoff`.
- Auxiliary loss: rows with `as_of >= cutoff`. Main cross-entropy uses every closed-set training prefix.
- A snapshot is usable when `data_cutoff`, `param_cutoff`, and `available_time` are all `<= as_of`. `SnapshotStore.latest` then picks the greatest `data_cutoff`, then `param_cutoff`, then `available_time`. A missing row or a near-zero vector is a missing user.
- `trust_row_order: false` drops a sample whose window overlaps a same-timestamp group (`n_tie_excluded`). `true` keeps `source_index` as the order inside that group.
- An OOV history POI or category becomes unknown. An OOV target is counted (`n_oov_targets`) and not emitted.
- With `remove_unseen_user_poi: true` (default), a validation or test sample whose user is absent from train is counted (`n_unseen_user_targets`) and not emitted.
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
| Train-only user–user GNN snapshot | `src/data/user_gnn.py` | `write_train_snapshot`, `ensure_user_gnn_snapshots` |
| Query, `W`, `b`, per-POI explanation | `src/model/recommender.py` | `encode_query`, `forward`, `explain_one` |
| Cross-entropy and SURD KL | `src/model/objectives.py` | `training_step`, `prior_loss`, `PriorDecoder` |
| Time and location layout | `src/data/features.py` | `TIME_FIELDS`, `LOC_FIELDS`, `prefix_arrays` |
| Vocab, trails, prefixes, cutoff | `src/data/massive_steps.py` | `fit_city_vocab`, `build_split`, `resolve_cutoff`, `reference_examples` |
| Quantizer, joint counts, 26-d prior | `src/data/surd.py` | `fit_four_source_quantizers`, `count_joint`, `allocate_26`, `make_26d_prior_from_marginals` |
| Top-k, rank, Recall / NDCG / MRR, mean and median rank | `src/evaluate.py` | `exact_blockwise_topk`, `true_ranks`, `ranking_metrics`, `run_ranking` |
| Candidate-signal tables | `src/data/signals.py` | `build_signal_index`, `SignalIndex` |
| Candidate-signal scales | `src/model/signals.py` | `CandidateSignals` |
| YAML load | `src/config.py` | `load_config` |
| All 15 cities, at most 2 jobs per GPU | `scripts/run_all.py` | `CITIES`, `assign_cities`, `admit_gpu`, `run_city`, `launch` |

Fixed choices in those modules: post-norm ReLU encoders, one shared position table, separate encoder weights, dropout off. `W` is `N(0, 0.02)`, `b` is 0, and `W` is separate from the POI embedding. Gate weights start at 0, so the scale is `2 * sigmoid(0) = 1`. The prior KL uses natural log. Its denominator is the number of unique eligible labels in the step, including zero-weight rows. A non-zero allocation gap is stored on the prior; the teacher row is the raw 26-vector divided by its sum.

## Prepare outputs

`scripts/prepare.py` writes one directory:

| File | Contents |
|---|---|
| `vocab.json` | Train POIs, categories, users, fingerprint |
| `examples.pt` | Per-split prefixes, feature version, time and location field names |
| `quantizer.npz` | Per-source mean, std, centers. `meta.reference_cutoff` is the cutoff |
| `prior.npz` | `raw`, `normalized`, `teacher`, `weight`, `valid`, `gap`, cutoff, column names |
| `signals_train.npz` | Check-in counts, coordinates, category transitions, and the POI graph from train |
| `signals_train_val.npz` | The same tables from train plus validation. Used for test only when `test_context` is `train_val` |
| `manifest.json` | Counts, OOV, tie drops, venue mismatches, cutoff, head threshold, conflicts, `test_context` |
| `config.yaml` | The yaml used for that prepare |

`scripts/train.py` writes `checkpoints/best.pt` only when the tracked metric improves (`select_metric` on the split named by `select_by`; defaults are test Acc@1 / `recall@1`). Validation metrics are still logged every epoch. A later epoch wins a tie. Epochs that do not improve are not saved, and `checkpoints/last.pt` is removed if an older run left one. The saved dict stores `best_epoch`, `protocol`, `select_by`, `select_metric`, and the validation and test metrics of that epoch. The test metric is present when `select_by` is `test` or `eval_test_every_epoch` is true. Each checkpoint stores the config, seed, vocab fingerprint, block signature, feature version, time and location field names, user mode, snapshot manifest, prior cutoff, and `signal_version` (`v2` when a candidate signal is on). Evaluate refuses a mismatch. In `gnn` mode it also refuses a snapshot directory whose manifest differs from the checkpoint.

## Tests

`tests/test_contract.py` locks the spec checks:

| Test | Invariant |
|---|---|
| `test_widths` | 16 history blocks, 112 + 16 = 128, 11 multi-source names |
| `test_window_flags_and_geometry` | first-step flags, haversine, missing and out-of-range coordinates |
| `test_all_prefix_and_future_does_not_enter_history` | length-4 trail → 3 samples; the target does not enter the features |
| `test_truncated_window_clears_the_first_step` | a truncated window still zeros its own first step |
| `test_tie_exclusion_and_duplicates` | tie windows drop; exact duplicate rows drop; repeat POIs stay |
| `test_oov_history_and_padding` | unknown history ids, left padding (right-aligned) |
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
python3 scripts/run_all.py --cities palembang --gpus 0
python3 scripts/run_all.py --cities palembang --setting popularity --gpus 0
python3 scripts/prepare.py --config configs/palembang/popularity.yaml --out artifacts/palembang_popularity
python3 scripts/train.py --config configs/palembang/popularity.yaml --data artifacts/palembang_popularity
python3 scripts/evaluate.py --data artifacts/palembang_popularity --ckpt artifacts/palembang_popularity/checkpoints/best.pt --split test
python3 scripts/prepare.py --config configs/city.yaml --synthetic --out artifacts/synthetic
python3 scripts/train.py --config configs/city.yaml --data artifacts/synthetic --epochs 1
python3 scripts/evaluate.py --data artifacts/synthetic --ckpt artifacts/synthetic/checkpoints/best.pt --split test
python3 tests/test_contract.py
```

One small city, signals off, is the first command. Palembang is the smallest of beijing, shanghai, tokyo, palembang, and melbourne. `--setting popularity` reads `configs/palembang/popularity.yaml` and writes `results/palembang/popularity/`. With no setting the same command writes `results/palembang/base/`. Other settings for those five cities: `signals`, `graph`, `testcontext`, `select_test`. A direct `scripts/train.py` run prints `best_epoch`, `select_by`, `best_val_ndcg@10`, and `best_test_ndcg@10`. The test score is filled when test was evaluated. The log line ends in `kept` on an epoch that replaced `checkpoints/best.pt`.

`scripts/run_all.py` deals cities round-robin across the GPU ids you pass. A physical GPU runs at most 2 SURD jobs. The launcher takes a seat for each worker and also counts SURD processes already pinned to that card (`scripts/train.py`, `scripts/evaluate.py`, `scripts/prepare.py`, and `scripts/run_all.py --worker`). It waits instead of starting a third job. Seats live under `/tmp/surd_poi_gpu_slots/`. If `results/<city>/<setting>/prepared/` has no vocab, examples, quantizer, prior, and manifest, that city is downloaded (`datasets.load_dataset`) and prepared. Each city trains for `epochs` from its yaml (100 unless `--epochs` is set) and can stop after `early_stop_patience` epochs without a strict metric increase (30). It then scores validation and test from `prepared/checkpoints/best.pt`. Metrics, wall time, CPU time, process RSS, and GPU memory land in `results/<city>/<setting>/run.json`. After each launch, `results/summary.*` is rewritten from every existing `results/<city>/<setting>/run.json` (one row per city/setting, not only the setting just run). Each finished run also appends a row to `results/<city>/climb_history.csv`. Finish one city and wait for review before climbing the next. Beijing is the active city (`climb-plan.md`).

| Path | Contents |
|---|---|
| `results/<city>/<setting>/config.yaml` | Merged yaml: dataset id, fixed UTC offset, topk `1,5,10,20` |
| `results/<city>/<setting>/prepared/` | Vocab, examples, quantizer, prior, and `checkpoints/best.pt` |
| `results/<city>/<setting>/run.json` | Full metrics, timing, memory, data counts |
| `results/<city>/<setting>/log.txt` | Worker stdout |
| `results/<city>/climb_history.csv` | Append-only log of finished settings for that city |
| `results/summary.csv` | One row per city/setting across all finished runs, including grouped Acc/Recall/NDCG |
| `results/summary.md` | Short test-set table (city + setting) |
| `results/summary.json` | The run.json files together |

Acc@K in the summary is Recall@K. Each sample has one target. `--cities shanghai,tokyo` runs a subset. `--resume` skips a city whose `run.json` already says `ok`. `--reprepare` rebuilds the prepared files. `results/` is gitignored.

Drop `--synthetic` on `scripts/prepare.py` to download `dataset_id` / `dataset_config` from the Hugging Face hub. `artifacts/` is gitignored.

## Not in this tree

The spec names a plain output head and an older history-only model with a 28-d base as comparisons. `user_mode: none` is the 17-block model with a zero user block.
