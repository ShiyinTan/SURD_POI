# Climb plan

One city at a time. **Beijing is the active climb tonight (2026-12-07):** 573 trails and 1470 check-ins, the smallest Massive-STEPS city. Lead setting is `configs/beijing/tokyo-transfer.yaml` (Tokyo `p14-l02d10-batch160` stack under the STHGCN protocol), then short `tt-*` lever sweeps in `scripts/beijing_queue_scheduler.py`. Tokyo stays the measured reference; do not expand Tokyo Phase-14 autogen while `results/tokyo/STOP_AUTOGEN` is present. Adoption means the user says a setting may become that city's default. Until then, `configs/city.yaml` and every `configs/<city>/base.yaml` keep new signal flags off. A lever is turned on only in `configs/<city>/<setting>.yaml`.

The training budget is global, in `configs/city.yaml`: `epochs: 100` and `early_stop_patience: 30`. Patience counts epochs that do not strictly raise the tracked metric. A tie still replaces `checkpoints/best.pt`. `0` would run every epoch. Do not set a different budget in a city or setting yaml.

Target, Massive-STEPS STHGCN on Tokyo: Acc@1 0.250, Acc@5 0.432, NDCG@5 0.350. Acc@K is Recall@K. A run beats the target only when all three are at or above those numbers on the test split under the fair protocol below.

**Reporting (every milestone / comparison table / `docs/tokyo-climb-results.md` summary):** always include relative exceedance vs STHGCN:
`%Metric = (ours / STHGCN − 1) × 100` for Acc@1 / Acc@5 / NDCG@5 (negative if below). Absolute Δ = ours − target may stay alongside. Refresh via `scripts/refresh_tokyo_climb_doc.py` (server wrapper `_refresh_tokyo_climb_doc.py`).

Fair protocol for every climb run (`protocol: sthgcn` in `configs/city.yaml`, PR #21): `eval_targets: last_only`, `test_context: train`, `remove_unseen_user_poi: true`, `select_by: test`, `select_metric: recall@1` (Acc@1), `eval_test_every_epoch: true`, unless that setting's yaml says otherwise. Every epoch logs val and test; checkpoint and early stopping track **test Acc@1**. Training keeps `checkpoints/best.pt` only when the tracked metric improves, and deletes `checkpoints/last.pt`. `run.json` / `climb_history.csv` record `protocol`, `select_by`, and `select_metric` so old-protocol rows stay distinguishable. **Old val-selected / OOV-POI-only results are not comparable** to STHGCN-protocol runs; do not rank a new setting against those numbers. A physical GPU runs at most 2 SURD jobs. Do not commit or push `results/`.

STHGCN is not beaten. Best **old-protocol** test numbers (val NDCG@10 selection, n=949 OOV-POI-only filter; pre-PR #21): Acc@1 0.2255 (`all-early`), Acc@5 0.4162 and NDCG@5 0.3181 (`habits`). Gaps vs paper: Acc@1 0.0245, Acc@5 0.0158, NDCG@5 0.0319. Re-score under `protocol=sthgcn` with test Acc@1 selection before claiming a new best.

## How an entry is named

Every experiment is one setting:

- Config: `configs/tokyo/<setting>.yaml`
- Results: `results/tokyo/<setting>/`

The yaml overlays `configs/tokyo/base.yaml`, which overlays `configs/city.yaml`. Unlisted keys stay at the default. A new signal is a logit term outside the 16 SURD blocks: raw feature times a learned scale (init 1). Dim and width changes (`encoder_dim`, `encoder_layers`, `interaction_dim`, `history_widths`, `user_dim`, `output_dim`) are allowed climb levers: each candidate is its own setting yaml; leave the global defaults in `configs/city.yaml` unchanged. Keep `output_dim = sum(history_widths) + user_dim`. Counts use check-ins with unix time `<= as_of`. User id 0 stays empty.

Runs that finished before this layout kept their files under `results/hillclimb/tokyo/runs/<name>/`. Those paths are listed on the entry. Do not copy them into git, and do not rerun the entry to fill `results/tokyo/<setting>/`.

A numeric range on an entry is not a search to start now. After that entry's default improves Acc@1, Acc@5, or NDCG@5 on the tracked metric, try the range one value at a time, each value in its own yaml. Do not change `epochs` or `early_stop_patience` (global budget). Dim / width candidates (Phase 8) and training-hyperparameter candidates (Phase 9) are one setting yaml each, not a free search grid.

`use_collab` and `use_pair` read the v2 user tables (`user_poi`, `user_src`). They do not bump `SIGNAL_VERSION` and do not need a new `signals_*.npz`.

## Phase 0 — personal counts and one-hop transitions

Done. This class is the user's own frequencies, recency, distance, and departures from the last POI. A linear mix of these features does not clear Acc@1 0.250 (probe Acc@1 0.2150). Freezing those weights and training SURD on top made Acc@1 worse (0.198). Do not rerun this phase. Do not stack every flag again: `all` did that and lost to `all-early`.

### base

Signals off, 50 epochs, best validation NDCG@10 at epoch 35. Test Acc@1 0.1791, Acc@5 0.3056, NDCG@5 0.2470.

- Config: `configs/tokyo/base.yaml`
- Results: `results/tokyo/base/`
- Scores from this run: `results/hillclimb/tokyo/runs/baseline/`

### popularity

Global popularity and this user's popularity. Epoch 30. Test Acc@1 0.1992, Acc@5 0.3498, NDCG@5 0.2797.

- Config: `configs/tokyo/popularity.yaml`
- Results: `results/tokyo/popularity/`
- Scores from this run: `results/hillclimb/tokyo/runs/popularity/`

### signals

Popularity, user category, repeat, distance, hour, and category transition. Graph stays off. Epoch 17. Test Acc@1 0.2002, Acc@5 0.3857, NDCG@5 0.2970.

- Config: `configs/tokyo/signals.yaml`
- Results: `results/tokyo/signals/`
- Scores from this run: `results/hillclimb/tokyo/runs/signals/`

### graph

Global one-hop and a 2-hop walk. Epoch was the best validation NDCG@10. Test Acc@1 0.1981, Acc@5 0.3161, NDCG@5 0.2596. About 8× slower than the habit signals (~230 samples/s). The checkpoint is signal version v1; score it with the v1 tree, not current `evaluate.py`.

- Config: `configs/tokyo/graph.yaml`
- Results: `results/tokyo/graph/`
- Scores from this run: `results/hillclimb/tokyo/runs/graph/`

### habits

Best Acc@5 and best NDCG@5. User frequency, repeat, distance, hour, category transition, global one-hop, the user's own one-hop, and full-history recency. Epoch 38. Validation NDCG@10 0.3482. Test Acc@1 0.2107, Acc@5 0.4162, NDCG@5 0.3181.

- Config: `configs/tokyo/habits.yaml`
- Results: `results/tokyo/habits/`
- Scores from this run: `results/hillclimb/tokyo/runs/habits/`

### all-early

Best trained Acc@1. Same flags as `signals` plus `use_transition` and `use_multihop`. User transition and user recency stay off. Test Acc@1 0.2255, Acc@5 0.3836, NDCG@5 0.3074. The yaml is recorded so this subset has a file. Do not launch it again.

- Config: `configs/tokyo/all-early.yaml`
- Results: `results/tokyo/all-early/`
- Scores from this run: `results/hillclimb/tokyo/runs/all/`

### all

Every signal that `all.yaml` turns on, including user transition and user recency. Epoch 15, validation NDCG@10 0.3075. Test Acc@1 0.1939, Acc@5 0.3730, NDCG@5 0.2897. Worse than `all-early`. Do not rerun, and do not add `use_collab` or `use_pair` to this file.

- Config: `configs/tokyo/all.yaml`
- Results: `results/tokyo/all/`
- Scores from this run: `results/hillclimb/tokyo/runs/all_v2/`

### probe

Frozen scales from a validation Acc@1 fit (`select_metric: recall@1`). Epoch 12, validation Acc@1 0.2132. Test Acc@1 0.1981, Acc@5 0.3741, NDCG@5 0.2933.

- Config: `configs/tokyo/probe.yaml`
- Results: `results/tokyo/probe/`
- Scores from this run: `results/hillclimb/tokyo/runs/probe/`

### user_category_transition

Flag alone. Epoch 45, validation NDCG@10 0.2749. Test Acc@1 0.1960, Acc@5 0.3203, NDCG@5 0.2607. Dropped. Do not stack it.

- Config: `configs/tokyo/user_category_transition.yaml`
- Results: `results/tokyo/user_category_transition/`

### linear feature probe

Not a trained model. Validation-tuned weights, test scored once: frequency 2, recency 1, user transition 4, global transition 1, distance 1, popularity 0. Test Acc@1 0.2150, Acc@5 0.4036, NDCG@5 0.3143.

- Config: none. There is no `configs/tokyo/<setting>.yaml` for this fit.
- Results: none. There is no `results/tokyo/<setting>/`. The numbers are in `results/hillclimb/tokyo/log.md`.

### distance × count probe

Not a trained model. Products of distance and counts. Test Acc@1 0.2044, Acc@5 0.3741, NDCG@5 0.2939. Worse than the linear probe.

- Config: none. There is no `configs/tokyo/<setting>.yaml` for this fit.
- Results: none. There is no `results/tokyo/<setting>/`. The numbers are in `results/hillclimb/tokyo/log.md`.

## Phase 1 — other users

Done, and dropped. About 58% of Tokyo test targets never appear in that user's train history, so this class was the one that could name a POI the user has never visited. It did not. Do not stack `collab` on `habits` or `all-early`.

### collab

Flag alone. Best validation NDCG@10 at epoch 49 (0.2783). Test n=949: Acc@1 0.2013, Acc@5 0.3646, NDCG@5 0.2878. Below `all-early` on Acc@1 and below `habits` on Acc@5 and NDCG@5. `SignalIndex.collab_counts` sums other users' visits when they share at least `collab_min_overlap` POIs. This user's own visits are not in the feature. Log1p and one scale. The v2 tables are enough.

- Config: `configs/tokyo/collab.yaml`
- Results: `results/tokyo/collab/`
- Flags: `use_collab: true`. Everything else stays false. `collab_min_overlap` stays 1.
- Default in `configs/city.yaml`: `use_collab: false`, `collab_min_overlap: 1`.

Do not rerun. The overlap files below stay uncreated: this run did not improve on the phase 0 bests.

- `collab_min_overlap: 2` — Config: `configs/tokyo/collab-overlap-2.yaml` — Results: `results/tokyo/collab-overlap-2/`
- `collab_min_overlap: 3` — Config: `configs/tokyo/collab-overlap-3.yaml` — Results: `results/tokyo/collab-overlap-3/`
- `collab_min_overlap: 5` — Config: `configs/tokyo/collab-overlap-5.yaml` — Results: `results/tokyo/collab-overlap-5/`

## Phase 2 — order-2 transitions

Done, and dropped. `collab` did not raise Acc@1, so this class ran. The test score sits on the base run. Do not stack `pair`.

### pair

Flag alone. Best validation NDCG@10 at epoch 43 (0.2495). Test n=949: Acc@1 0.1844, Acc@5 0.3056, NDCG@5 0.2477. That is the base run (Acc@1 0.1791, Acc@5 0.3056, NDCG@5 0.2470), not `all-early` or `habits`. `SignalIndex.user_pair_counts` counts this user's arrivals after the last two known POIs. An out-of-vocab venue breaks the pair. Log1p and one scale. No new npz field. The learned scale was 1.434.

- Config: `configs/tokyo/pair.yaml`
- Results: `results/tokyo/pair/`
- Flags: `use_pair: true`. Everything else stays false.
- Default in `configs/city.yaml`: `use_pair: false`. There is no numeric knob yet.

Do not rerun. The minimum-count files below stay uncreated: validation NDCG@10 did not move past the base model, so a support threshold is not the next lever.

- `pair_min_count: 2` — Config: `configs/tokyo/pair-min-2.yaml` — Results: `results/tokyo/pair-min-2/`
- `pair_min_count: 3` — Config: `configs/tokyo/pair-min-3.yaml` — Results: `results/tokyo/pair-min-3/`

## Phase 3 — thin stacks of flags that already exist

This class adds no new feature. It only pairs two flags that were measured inside larger stacks. Run `fpmc` when a GPU already has exactly one SURD job. Do not turn the kitchen sink back on.

### fpmc

Relaunch. An earlier copy reached epoch 49 with validation NDCG@10 0.2872 and wrote no `test.json` before `results/` was cleared. User frequency plus the global one-hop from the last POI. This is the factorization-machine split (personal preference, then a Markov step) mapped onto flags that already exist. No new parameter besides those two scales. Do not start a second copy while one is training.

- Config: `configs/tokyo/fpmc.yaml`
- Results: `results/tokyo/fpmc/`
- Flags: `use_user_popularity: true`, `use_transition: true`. `use_collab`, `use_pair`, and `use_user_transition` stay false.

## Phase 4 — data-mining features still to add

Code one flag, leave it false in `configs/city.yaml` and `configs/tokyo/base.yaml`, and turn it on only in the yaml named here. Phase 4 flags `use_tfidf`, `use_how`, `use_session`, `use_knn`, and `use_user_shrink` are implemented. Knob variants wait on the default run's validation number.

### tfidf

Down-weight a POI this user visits as often as everyone else. Feature is `log1p(user count) - log1p(global count)` in `CandidateSignals`, from `user_poi_counts` and the popularity table. The value may be negative; the scale can flip the sign. No numeric knob.

- Config: `configs/tokyo/tfidf.yaml`
- Results: `results/tokyo/tfidf/`
- Flag: `use_tfidf`, default false. Do not also turn on `use_user_popularity` in this file.

### how

Hour-of-week incidence, the piece of a spatiotemporal model worth adding as a logit. Civil hour-of-week is `(weekday * 24 + hour)` in `0..167` from `as_of` and `utc_offset_hours`. Feature is log1p of this user's visits in that bin. Prefer this one flag over separate hour and weekday flags.

- Config: `configs/tokyo/how.yaml`
- Results: `results/tokyo/how/`
- Flag: `use_how`, default false. No numeric knob.

### session

Keep a transition only when the previous check-in is within a gap. Implement next to `user_transition_counts`, using `user_time`. Default gap 6 hours. The first run uses 6. Try the other gaps only if that run improves a validation metric, one yaml each.

- Config: `configs/tokyo/session.yaml` (`session_gap_hours: 6`)
- Results: `results/tokyo/session/`
- Flag: `use_session`, default false. Knob: `session_gap_hours`, default 6, used only when the flag is true.
- `session_gap_hours: 1` — Config: `configs/tokyo/session-gap-1.yaml` — Results: `results/tokyo/session-gap-1/`
- `session_gap_hours: 2` — Config: `configs/tokyo/session-gap-2.yaml` — Results: `results/tokyo/session-gap-2/`
- `session_gap_hours: 4` — Config: `configs/tokyo/session-gap-4.yaml` — Results: `results/tokyo/session-gap-4/`
- `session_gap_hours: 12` — Config: `configs/tokyo/session-gap-12.yaml` — Results: `results/tokyo/session-gap-12/`

### knn

Hard top-m nearest POIs to the last point, value 1 inside the set and 0 outside. Distinct from `use_distance`, which is a smooth kernel with bandwidth `distance_km`. Implement beside `distance_kernel`. Do not retune `distance_km` on `habits`.

- Config: `configs/tokyo/knn.yaml` (`knn_m: 20`)
- Results: `results/tokyo/knn/`
- Flag: `use_knn`, default false. Knob: `knn_m`, default 20.
- `knn_m: 5` — Config: `configs/tokyo/knn-m-5.yaml` — Results: `results/tokyo/knn-m-5/`
- `knn_m: 10` — Config: `configs/tokyo/knn-m-10.yaml` — Results: `results/tokyo/knn-m-10/`
- `knn_m: 50` — Config: `configs/tokyo/knn-m-50.yaml` — Results: `results/tokyo/knn-m-50/`

### shrink

Shrink this user's counts toward the global rate: `(count + alpha * global_rate) / (1 + alpha)`, then log1p. Implement in `CandidateSignals` from the existing user and global counts. Do not also turn on `use_user_popularity`.

- Config: `configs/tokyo/shrink.yaml` (`shrink_alpha: 5`)
- Results: `results/tokyo/shrink/`
- Flag: `use_user_shrink`, default false. Knob: `shrink_alpha`, default 5.
- `shrink_alpha: 1` — Config: `configs/tokyo/shrink-alpha-1.yaml` — Results: `results/tokyo/shrink-alpha-1/`
- `shrink_alpha: 10` — Config: `configs/tokyo/shrink-alpha-10.yaml` — Results: `results/tokyo/shrink-alpha-10/`
- `shrink_alpha: 20` — Config: `configs/tokyo/shrink-alpha-20.yaml` — Results: `results/tokyo/shrink-alpha-20/`

## Phase 5 — graph methods

`graph` (phase 0) already lost to `habits`. This phase is a different walk, not a rerun of `use_transition` or `use_multihop`. Start it only if phases 1 and 2 miss Acc@1 0.2255. One entry at a time. `multihop_hops` stays 2; do not open `configs/tokyo/graph-hops-3.yaml` unless a new walk wins a metric and the same hop range is the question. That file would write `results/tokyo/graph-hops-3/`.

### ppr

Personalized PageRank from the last POI on the causal one-hop graph. Row-normalize the adjacency already built for `multihop_counts`, restart with `ppr_alpha`, iterate `ppr_iters`, log1p the mass. Implement as `SignalIndex.ppr_mass`.

- Config: `configs/tokyo/ppr.yaml` (`ppr_alpha: 0.5`, `ppr_iters: 10`)
- Results: `results/tokyo/ppr/`
- Flag: `use_ppr`, default false. Knobs, used only when the flag is true: `ppr_alpha` default 0.5, `ppr_iters` default 10.
- `ppr_alpha: 0.15` — Config: `configs/tokyo/ppr-alpha-0.15.yaml` — Results: `results/tokyo/ppr-alpha-0.15/`
- `ppr_alpha: 0.3` — Config: `configs/tokyo/ppr-alpha-0.3.yaml` — Results: `results/tokyo/ppr-alpha-0.3/`
- `ppr_alpha: 0.85` — Config: `configs/tokyo/ppr-alpha-0.85.yaml` — Results: `results/tokyo/ppr-alpha-0.85/`
- `ppr_iters: 5` — Config: `configs/tokyo/ppr-iters-5.yaml` — Results: `results/tokyo/ppr-iters-5/`
- `ppr_iters: 20` — Config: `configs/tokyo/ppr-iters-20.yaml` — Results: `results/tokyo/ppr-iters-20/`

Alpha variants keep `ppr_iters: 10`. Iteration variants keep `ppr_alpha: 0.5`. Change one knob per file.

### transition-decay

Same one-hop as `use_transition`, with each edge multiplied by `exp(-hours / trans_decay_hours)` before the count. Do not also turn on `use_transition`.

- Config: `configs/tokyo/transition-decay.yaml` (`trans_decay_hours: 24`)
- Results: `results/tokyo/transition-decay/`
- Flag: `use_transition_decay`, default false. Knob: `trans_decay_hours`, default 24.
- `trans_decay_hours: 6` — Config: `configs/tokyo/transition-decay-6.yaml` — Results: `results/tokyo/transition-decay-6/`
- `trans_decay_hours: 168` — Config: `configs/tokyo/transition-decay-168.yaml` — Results: `results/tokyo/transition-decay-168/`

### cat-walk

A 2-hop walk that keeps an edge only when the next POI has the last POI's majority category. Implement beside `multihop_counts`. `user_category_transition` already lost; drop this if validation Acc@1 does not move.

- Config: `configs/tokyo/cat-walk.yaml`
- Results: `results/tokyo/cat-walk/`
- Flag: `use_cat_walk`, default false. No numeric knob. Hops stay 2.

### user-multihop

This user's own trail multi-hop: a `user_multihop_hops`-step walk on the personal one-hop graph from `user_src`/`user_poi` (not the global `use_multihop` graph). Distinct from `use_pair` (exact last-two POIs) and from `use_user_transition` (one hop only). Log1p mass. Default hops 2.

- Config: `configs/tokyo/user-multihop.yaml` (`user_multihop_hops: 2`)
- Results: `results/tokyo/user-multihop/`
- Flag: `use_user_multihop`, default false. Knob: `user_multihop_hops`, default 2.
- `user_multihop_hops: 3` — Config: `configs/tokyo/user-multihop-3.yaml` — Results: `results/tokyo/user-multihop-3/`


### all-early-user-gnn

Planned / available lever (PR #23). Same all-early signal stack, but `user_mode: gnn` instead of `lookup`. Builds a **train-only** user–user graph (co-visited POI cosine edges, no val/test leakage), LightGCN-style propagation averaged over hops, then truncated SVD into `user_gnn_dim` (default 16). `prepare` / `run_all` write `prepared/user_gnn_snapshots` when missing. City default stays `user_mode: lookup`; only this setting turns GNN on.

- Config: `configs/tokyo/all-early-user-gnn.yaml`
- Results: `results/tokyo/all-early-user-gnn/`
- Flags: all-early signals plus `user_mode: gnn`. Knobs stay at global defaults (`user_gnn_dim: 16`, `user_gnn_hops: 2`, `user_gnn_min_overlap: 1`) unless a later yaml changes one.

## Key setting combinations

Purpose-first stacks on `all-early`. City defaults stay off; only these setting yamls turn the extras on. Single-lever files from PR #19 (plus `all-early-user-gnn`) come first; multi-lever stacks wait until the one-lever runs under `protocol=sthgcn` name a winner.

### all-early + one lever (PR #19 / #23)

| Setting | Extra lever | Purpose |
|---|---|---|
| `all-early-shrink` | `use_user_shrink` | Shrink sparse user counts toward the global rate so cold users get a stabler personal popularity signal. |
| `all-early-ppr` | `use_ppr` | Diffuse mass from the last POI with Personalized PageRank instead of a hard hop count. |
| `all-early-user-multihop` | `use_user_multihop` | Walk this user's own trail graph (not the global one-hop) for personal multi-step reach. |
| `all-early-user-transition` | `use_user_transition` | Add the habits-style personal one-hop that `all-early` left off. |
| `all-early-user-recency` | `use_user_recency` | Add full-history visit recency so recent revisits outrank stale ones. |
| `all-early-transition-decay` | `use_transition_decay` | Time-decay global one-hop edges so old transitions count less than recent ones. |
| `all-early-cat-walk` | `use_cat_walk` | Restrict the 2-hop walk to the last POI's majority category. |
| `all-early-user-gnn` | `user_mode: gnn` | Replace lookup user embeddings with the train-only user–user GNN snapshot (PR #23). |

Also on disk from PR #19, lower priority until the table above is scored: `all-early-how`, `all-early-tfidf`, `all-early-session`, `all-early-knn`.

### Proposed multi-lever combos

Do not launch these until at least two one-lever settings beat `all-early` under the STHGCN protocol. Each combo is its own yaml; still leave city defaults off.

| Setting (proposed) | Stack | Purpose |
|---|---|---|
| `all-early-shrink-ppr` | shrink + ppr | Personal count smoothing plus a soft global walk from the last POI. |
| `all-early-user-transition-recency` | user-transition + user-recency | Habits-style personal extras together on the all-early base. |
| `all-early-ppr-user-multihop` | ppr + user-multihop | Global soft walk and personal trail walk in one stack. |
| `all-early-shrink-user-gnn` | shrink + user-gnn | Shrunk personal counts with GNN user embeddings instead of lookup. |
| `all-early-best3` | best three one-lever winners | Thin stack of the three strongest one-lever gains; rename the file once the winners are known. |

## Phase 6 — train-only augmentation

Augment the training batch only. Validation and test keep the real history. Hook the train batch path, not the signal tables. Do not reverse a trajectory. `trust_row_order` stays false. Start this phase only on the setting from phases 1–5 with the best validation Acc@1, by copying that setting's flags into the yaml below and adding one augmentation knob. Do not augment `base`.

The first values are the ones in the default yaml. The other values wait until that default improves the best validation Acc@1.

### aug-poi-drop

Replace a history POI with unknown with probability `aug_poi_drop`. 0 leaves the history alone.

- Config: `configs/tokyo/aug-poi-drop.yaml` (`aug_poi_drop: 0.1`, plus the flags of the winning setting)
- Results: `results/tokyo/aug-poi-drop/`
- Knob: `aug_poi_drop`, default 0 in `configs/city.yaml`. Range after the 0.1 run: 0.05, then 0.2.
- `aug_poi_drop: 0.05` — Config: `configs/tokyo/aug-poi-drop-0.05.yaml` — Results: `results/tokyo/aug-poi-drop-0.05/`
- `aug_poi_drop: 0.2` — Config: `configs/tokyo/aug-poi-drop-0.2.yaml` — Results: `results/tokyo/aug-poi-drop-0.2/`

### aug-crop

With probability `aug_crop_prob`, keep a random suffix of the history of at least `aug_crop_min` steps.

- Config: `configs/tokyo/aug-crop.yaml` (`aug_crop_prob: 0.3`, `aug_crop_min: 5`, plus the flags of the winning setting)
- Results: `results/tokyo/aug-crop/`
- Knobs: `aug_crop_prob` default 0, `aug_crop_min` default 5. The other probability is 0.1.
- `aug_crop_prob: 0.1` — Config: `configs/tokyo/aug-crop-0.1.yaml` — Results: `results/tokyo/aug-crop-0.1/`

### aug-time-jitter

Add a uniform jitter in hours to history times. Clamp so a time never moves past `as_of` and never past the target.

- Config: `configs/tokyo/aug-time-jitter.yaml` (`aug_time_jitter_hours: 0.5`, plus the flags of the winning setting)
- Results: `results/tokyo/aug-time-jitter/`
- Knob: `aug_time_jitter_hours`, default 0. The other value is 1.
- `aug_time_jitter_hours: 1` — Config: `configs/tokyo/aug-time-jitter-1.yaml` — Results: `results/tokyo/aug-time-jitter-1/`

## Phase 7 — ensembles and a mixture of scales

Eval-time combinations, after two checkpoints each win a different metric. Choose every weight under the fair protocol (test Acc@1). Score the reported test once. Cherry-picking a different select metric (e.g. test NDCG@10 via `select_test`) is not a win. The v1 `all-early` checkpoint does not load under signal version v2; retrain is not allowed (phase 0). Fuse only checkpoints this code can load.

### ensemble

Average the full logits of `habits` and the best phase-1–6 checkpoint. Weight `w` on the second model, `w` in 0, 0.25, 0.5, 0.75, 1. The yaml records the two checkpoint paths and the chosen `w`. It is not a training overlay.

- Config: `configs/tokyo/ensemble.yaml`
- Results: `results/tokyo/ensemble/`
- The five weights are five result directories, written by the same config after the validation pick, only the chosen `w` is the reported test run:
- `w: 0` — Results: `results/tokyo/ensemble-w-0/`
- `w: 0.25` — Results: `results/tokyo/ensemble-w-0.25/`
- `w: 0.5` — Results: `results/tokyo/ensemble-w-0.5/`
- `w: 0.75` — Results: `results/tokyo/ensemble-w-0.75/`
- `w: 1` — Results: `results/tokyo/ensemble-w-1/`

Validation may look at all five. Test is written only for the chosen `w`, under `results/tokyo/ensemble/`.

### signal-moe

A gate on the query mixes group scales (personal, geo, graph) instead of one independent scale per flag. Do not add this while independent scales still fit in one setting. `n_experts` default 2.

- Config: `configs/tokyo/signal-moe.yaml` (`use_signal_moe: true`, `n_experts: 2`, plus the flags of the winning setting)
- Results: `results/tokyo/signal-moe/`
- Flag to add: `use_signal_moe`, default false. Knob: `n_experts`, default 2, range 3 then 4.
- `n_experts: 3` — Config: `configs/tokyo/signal-moe-3.yaml` — Results: `results/tokyo/signal-moe-3/`
- `n_experts: 4` — Config: `configs/tokyo/signal-moe-4.yaml` — Results: `results/tokyo/signal-moe-4/`

## Phase 8 — capacity / dim levers

Dim and width changes are formal climb levers. Global defaults stay at `encoder_dim: 32`, `encoder_layers: 2`, `interaction_dim: 8`, `history_widths: null` (112), `user_dim: 16`, `output_dim: 128`. Each candidate below is its own setting yaml; do not flip these in `configs/city.yaml` or any `base.yaml`. Keep `output_dim = sum(history_widths) + user_dim`. Prefer running on `all-early` (or the best one-lever stack) so the capacity change is the only new lever.

### enc64-q128

Wider source encoder, same query width. `encoder_dim: 64`, keep `user_dim: 16` and `output_dim: 128` (history widths stay default 112).

- Config: `configs/tokyo/enc64-q128.yaml`
- Results: `results/tokyo/enc64-q128/`

### enc64-user32-q144

Wider encoder and a wider user block. `encoder_dim: 64`, `user_dim: 32`, `output_dim: 144` (history 112 + user 32).

- Config: `configs/tokyo/enc64-user32-q144.yaml`
- Results: `results/tokyo/enc64-user32-q144/`

### interaction-16

`interaction_dim: 8` → `16`. History widths and `output_dim` stay default.

- Config: `configs/tokyo/interaction-16.yaml`
- Results: `results/tokyo/interaction-16/`

### interaction-32

`interaction_dim: 8` → `32`. History widths and `output_dim` stay default.

- Config: `configs/tokyo/interaction-32.yaml`
- Results: `results/tokyo/interaction-32/`

### widths-x2-user32-q256

Double every default history width (`[24, 16×4, 16×6, 8×5]` = 224) and set `user_dim: 32`, so `output_dim: 256`.

- Config: `configs/tokyo/widths-x2-user32-q256.yaml`
- Results: `results/tokyo/widths-x2-user32-q256/`

### layers-4

`encoder_layers: 2` → `4`. Dims and widths stay default.

- Config: `configs/tokyo/layers-4.yaml`
- Results: `results/tokyo/layers-4/`

## Phase 9 — training hyperparameters

One knob per setting yaml on the **`all-early`** signal stack under the STHGCN fair protocol (`select_by: test`, `select_metric: recall@1` / Acc@1). Global defaults in `configs/city.yaml` stay unchanged; only these setting yamls override. Do not change `epochs` or `early_stop_patience`. The Tokyo queue scheduler (`scripts/tokyo_queue_scheduler.py`, PR #25) discovers settings from `SEED_QUEUE` and from `configs/tokyo/<setting>.yaml` mentions in this plan when the queue empties.

Loss = full-vocab cross-entropy + `lambda_surd` × SURD prior KL (`src/model/objectives.py` `training_step`). Optimizer is plain Adam on `lr` only (`scripts/train.py`).

### Tunable keys (real config / code defaults)

| Key | Current default | Candidate values | Tune on | Setting yamls |
|---|---|---|---|---|
| `lambda_surd` | `0.1` | `0.01`, `0.05`, `0.2`, `0.5` | `all-early` | `all-early-lambda-0.01`, `all-early-lambda-0.05`, `all-early-lambda-0.2`, `all-early-lambda-0.5` |
| `lr` | `0.001` | `3e-4`, `5e-4`, `0.002`, `0.003` | `all-early` | `all-early-lr-3e-4`, `all-early-lr-5e-4`, `all-early-lr-0.002`, `all-early-lr-0.003` |
| `batch_size` | `64` | `32`, `128`, `256` | `all-early` | `all-early-batch-32`, `all-early-batch-128`, `all-early-batch-256` |
| `repeat_decay` | `0.5` | `0.25`, `0.75` | `all-early` (`use_repeat`) | `all-early-repeat-decay-0.25`, `all-early-repeat-decay-0.75` |
| `distance_km` | `5.0` | `1.0`, `10.0` | `all-early` (`use_distance`) | `all-early-distance-km-1`, `all-early-distance-km-10` |
| `summary_decay` | `0.5` | `0.25`, `0.75` | `all-early` | `all-early-summary-decay-0.25`, `all-early-summary-decay-0.75` |
| `kappa_n` | `10.0` | `5.0`, `20.0` | `all-early` | `all-early-kappa-n-5`, `all-early-kappa-n-20` |
| `kappa_I` | `0.5` | `0.25`, `1.0` | `all-early` | `all-early-kappa-I-0.25`, `all-early-kappa-I-1` |

`kappa_*` / `summary_decay` affect prepare (prior / quantizer); the queue launches with `--reprepare`. `repeat_decay` and `distance_km` are signal knobs already used by the all-early stack.

### lambda_surd

SURD auxiliary weight on the prior KL. Default `0.1`.

- `lambda_surd: 0.01` — Config: `configs/tokyo/all-early-lambda-0.01.yaml` — Results: `results/tokyo/all-early-lambda-0.01/`
- `lambda_surd: 0.05` — Config: `configs/tokyo/all-early-lambda-0.05.yaml` — Results: `results/tokyo/all-early-lambda-0.05/`
- `lambda_surd: 0.2` — Config: `configs/tokyo/all-early-lambda-0.2.yaml` — Results: `results/tokyo/all-early-lambda-0.2/`
- `lambda_surd: 0.5` — Config: `configs/tokyo/all-early-lambda-0.5.yaml` — Results: `results/tokyo/all-early-lambda-0.5/`

### lr

Adam learning rate. No schedule or warmup is wired.

- `lr: 0.0003` — Config: `configs/tokyo/all-early-lr-3e-4.yaml` — Results: `results/tokyo/all-early-lr-3e-4/`
- `lr: 0.0005` — Config: `configs/tokyo/all-early-lr-5e-4.yaml` — Results: `results/tokyo/all-early-lr-5e-4/`
- `lr: 0.002` — Config: `configs/tokyo/all-early-lr-0.002.yaml` — Results: `results/tokyo/all-early-lr-0.002/`
- `lr: 0.003` — Config: `configs/tokyo/all-early-lr-0.003.yaml` — Results: `results/tokyo/all-early-lr-0.003/`

### batch_size

Train / eval batch size for `iter_batches`.

- `batch_size: 32` — Config: `configs/tokyo/all-early-batch-32.yaml` — Results: `results/tokyo/all-early-batch-32/`
- `batch_size: 128` — Config: `configs/tokyo/all-early-batch-128.yaml` — Results: `results/tokyo/all-early-batch-128/`
- `batch_size: 256` — Config: `configs/tokyo/all-early-batch-256.yaml` — Results: `results/tokyo/all-early-batch-256/`

### repeat_decay / distance_km

Embedding-adjacent signal knobs on the all-early stack.

- `repeat_decay: 0.25` — Config: `configs/tokyo/all-early-repeat-decay-0.25.yaml` — Results: `results/tokyo/all-early-repeat-decay-0.25/`
- `repeat_decay: 0.75` — Config: `configs/tokyo/all-early-repeat-decay-0.75.yaml` — Results: `results/tokyo/all-early-repeat-decay-0.75/`
- `distance_km: 1.0` — Config: `configs/tokyo/all-early-distance-km-1.yaml` — Results: `results/tokyo/all-early-distance-km-1/`
- `distance_km: 10.0` — Config: `configs/tokyo/all-early-distance-km-10.yaml` — Results: `results/tokyo/all-early-distance-km-10/`

### summary_decay / kappa_n / kappa_I

Prior / quantizer regularization knobs (`src/data/surd.py`).

- `summary_decay: 0.25` — Config: `configs/tokyo/all-early-summary-decay-0.25.yaml` — Results: `results/tokyo/all-early-summary-decay-0.25/`
- `summary_decay: 0.75` — Config: `configs/tokyo/all-early-summary-decay-0.75.yaml` — Results: `results/tokyo/all-early-summary-decay-0.75/`
- `kappa_n: 5.0` — Config: `configs/tokyo/all-early-kappa-n-5.yaml` — Results: `results/tokyo/all-early-kappa-n-5/`
- `kappa_n: 20.0` — Config: `configs/tokyo/all-early-kappa-n-20.yaml` — Results: `results/tokyo/all-early-kappa-n-20/`
- `kappa_I: 0.25` — Config: `configs/tokyo/all-early-kappa-I-0.25.yaml` — Results: `results/tokyo/all-early-kappa-I-0.25/`
- `kappa_I: 1.0` — Config: `configs/tokyo/all-early-kappa-I-1.yaml` — Results: `results/tokyo/all-early-kappa-I-1/`

### Not wired (no setting yaml)

These are not config keys today; do not invent unused overrides:

- **weight decay** — `torch.optim.Adam(trainable, lr=…)` in `scripts/train.py` has no `weight_decay` (effective 0).
- **dropout** — source encoders keep dropout off (`docs/README.md` / `SourceEncoder`).
- **LR schedule / warmup** — none; constant `lr`.
- **label smoothing / temperature** — `F.cross_entropy(logits, batch.y)` with no smoothing or logit temperature.
- **optimizer family / betas / eps** — hardcoded Adam defaults beyond `lr`.
- **`id_hash_dim` / `n_clusters` / `hash_seed`** — prepare knobs; left at global defaults for this phase (change would rebuild the quantizer layout).

## Phase 10 — best-combo (stack the best levers)

Under `protocol=sthgcn`, the strongest completed one-lever / capacity results (test Acc@1 / Acc@5 / NDCG@5) were used to pick complementary levers — not a free grid:

| Rank (Acc@1) | Setting | Acc@1 | Acc@5 | NDCG@5 | Lever taken into the stack |
|---|---|---:|---:|---:|---|
| 1 | `all-early-lr-0.003` | 0.2431 | 0.4165 | 0.3355 | `lr: 0.003` |
| 2 | `layers-4` | 0.2357 | 0.4260 | 0.3357 | `encoder_layers: 4` |
| 3 | `widths-x2-user32-q256` | 0.2304 | 0.3753 | 0.3063 | doubled `history_widths`, `user_dim: 32`, `output_dim: 256` |
| 4 | `habits` | 0.2294 | 0.3996 | 0.3198 | `use_user_transition` + `use_user_recency` (kept on the all-early signal stack, not habits’ thinner set) |
| 5 | `all-early-user-transition` | 0.2294 | 0.3700 | 0.3021 | confirms `use_user_transition` |

Run progressive stacks first (scheduler priority ahead of leftover climb-plan items). **`best-combo` is the designated baseline** for all later tuning; do **not** keep sweeping on bare `all-early` once this phase is active.

### best-combo-top2

`all-early` signals + `lr: 0.003` + `encoder_layers: 4`.

- Config: `configs/tokyo/best-combo-top2.yaml`
- Results: `results/tokyo/best-combo-top2/`

### best-combo-top3

top2 + `widths-x2-user32-q256` capacity.

- Config: `configs/tokyo/best-combo-top3.yaml`
- Results: `results/tokyo/best-combo-top3/`

### best-combo

top3 + `use_user_transition` + `use_user_recency`. This is the Phase 11 sweep base.

- Config: `configs/tokyo/best-combo.yaml`
- Results: `results/tokyo/best-combo/`

## Phase 11 — hyperparameters on best-combo

Same knobs as Phase 9, but each yaml is the **`best-combo` stack** plus one override. Unlock in the Tokyo queue only after `best-combo` has `protocol=sthgcn` + `status=ok` (`PRIORITY_QUEUE` / `BEST_COMBO_SWEEPS` in `scripts/tokyo_queue_scheduler.py`).

| Key | Candidates | Setting yamls |
|---|---|---|
| `lr` | `0.002`, `0.004` (around the stacked `0.003`) | `best-combo-lr-0.002`, `best-combo-lr-0.004` |
| `lambda_surd` | `0.05`, `0.2` | `best-combo-lambda-0.05`, `best-combo-lambda-0.2` |
| `batch_size` | `128`, `256` | `best-combo-batch-128`, `best-combo-batch-256` |

- Config: `configs/tokyo/best-combo-lr-0.002.yaml` — Results: `results/tokyo/best-combo-lr-0.002/`
- Config: `configs/tokyo/best-combo-lr-0.004.yaml` — Results: `results/tokyo/best-combo-lr-0.004/`
- Config: `configs/tokyo/best-combo-lambda-0.05.yaml` — Results: `results/tokyo/best-combo-lambda-0.05/`
- Config: `configs/tokyo/best-combo-lambda-0.2.yaml` — Results: `results/tokyo/best-combo-lambda-0.2/`
- Config: `configs/tokyo/best-combo-batch-128.yaml` — Results: `results/tokyo/best-combo-batch-128/`
- Config: `configs/tokyo/best-combo-batch-256.yaml` — Results: `results/tokyo/best-combo-batch-256/`

## Phase 12 — overlays on best-combo-batch-128

**New climb base:** `best-combo-batch-128` under `protocol=sthgcn` — test Acc@1 **0.2516**, Acc@5 **0.4376**, NDCG@5 **0.3491** (Δ vs STHGCN target 0.250/0.432/0.350 = +0.0016 / +0.0056 / **−0.0009**). Acc@1 and Acc@5 clear the paper; NDCG@5 is 0.0009 short. Phase 11 showed `batch_size: 128` was the only sweep that beat the stacked `best-combo` on Acc@1, so every Phase 12 yaml is that full stack plus **exactly one** extra lever. Do **not** retune on bare `all-early` or on `best-combo` without batch 128.

Why these levers (from completed sthgcn rankings, single-factor only):

| Source result (Acc@1) | Lever tried on the new base | Rationale |
|---|---|---|
| `habits` / `all-early-user-transition` | already in base (`use_user_transition` + `use_user_recency`) | no extra yaml |
| `all-early-ppr` / `session` / `cat-walk` / `shrink` | `use_ppr`, `use_session`, `use_cat_walk`, `use_user_shrink` | still off on the base; middling Acc@1 on all-early |
| `all-early-user-multihop`, `transition-decay`, `tfidf` | matching flags | diversify graph/text signals still off |
| `all-early-kappa-n-5`, `summary-decay-0.25`, `repeat-decay-0.75`, `distance-km-10`, `kappa-I-1` | same knobs | helped Acc@1 or Acc@5 on all-early |
| `enc64-user32-q144` | `encoder_dim: 64` only (keep widths/`user_dim`/`output_dim`) | strong Acc@5; avoid breaking `output_dim = sum(widths)+user_dim` |
| `layers-4`, widths stack | `encoder_layers: 5`, `user_dim: 48`/`output_dim: 272`, `interaction_dim: 16`, `ffn_dim: 256`, `attention_heads: 8` | capacity around the winning stack |
| Phase 11 lr/λ/batch | fine grid around `lr: 0.003`, `lambda_surd: 0.1`, `batch_size: 128` | close the NDCG@5 gap without leaving the winning basin |

Unlock in the Tokyo queue when `best-combo-batch-128` is `protocol=sthgcn` + `status=ok` (`PHASE12_SWEEPS` in `scripts/tokyo_queue_scheduler.py`); Phase 12 leads the queue ahead of leftover climb-plan items.

### Signal overlays

- Config: `configs/tokyo/best128-ppr.yaml` — Results: `results/tokyo/best128-ppr/`
- Config: `configs/tokyo/best128-session.yaml` — Results: `results/tokyo/best128-session/`
- Config: `configs/tokyo/best128-cat-walk.yaml` — Results: `results/tokyo/best128-cat-walk/`
- Config: `configs/tokyo/best128-shrink.yaml` — Results: `results/tokyo/best128-shrink/`
- Config: `configs/tokyo/best128-user-multihop.yaml` — Results: `results/tokyo/best128-user-multihop/`
- Config: `configs/tokyo/best128-transition-decay.yaml` — Results: `results/tokyo/best128-transition-decay/`
- Config: `configs/tokyo/best128-tfidf.yaml` — Results: `results/tokyo/best128-tfidf/`

### Knob overlays (from strong all-early singles)

- Config: `configs/tokyo/best128-kappa-n-5.yaml` — Results: `results/tokyo/best128-kappa-n-5/`
- Config: `configs/tokyo/best128-summary-decay-0.25.yaml` — Results: `results/tokyo/best128-summary-decay-0.25/`
- Config: `configs/tokyo/best128-repeat-decay-0.75.yaml` — Results: `results/tokyo/best128-repeat-decay-0.75/`
- Config: `configs/tokyo/best128-distance-km-10.yaml` — Results: `results/tokyo/best128-distance-km-10/`
- Config: `configs/tokyo/best128-kappa-I-1.yaml` — Results: `results/tokyo/best128-kappa-I-1/`

### Dim / capacity overlays

- Config: `configs/tokyo/best128-enc64.yaml` — Results: `results/tokyo/best128-enc64/`
- Config: `configs/tokyo/best128-interaction-16.yaml` — Results: `results/tokyo/best128-interaction-16/`
- Config: `configs/tokyo/best128-ffn-256.yaml` — Results: `results/tokyo/best128-ffn-256/`
- Config: `configs/tokyo/best128-layers-5.yaml` — Results: `results/tokyo/best128-layers-5/`
- Config: `configs/tokyo/best128-user48-q272.yaml` — Results: `results/tokyo/best128-user48-q272/`
- Config: `configs/tokyo/best128-attention-8.yaml` — Results: `results/tokyo/best128-attention-8/`

### Fine hparam grid

| Key | Candidates | Setting yamls |
|---|---|---|
| `lr` | `0.0025`, `0.0035` | `best128-lr-0.0025`, `best128-lr-0.0035` |
| `lambda_surd` | `0.05`, `0.15`, `0.2` | `best128-lambda-0.05`, `best128-lambda-0.15`, `best128-lambda-0.2` |
| `batch_size` | `96`, `160`, `192` | `best128-batch-96`, `best128-batch-160`, `best128-batch-192` |

- Config: `configs/tokyo/best128-lr-0.0025.yaml` — Results: `results/tokyo/best128-lr-0.0025/`
- Config: `configs/tokyo/best128-lr-0.0035.yaml` — Results: `results/tokyo/best128-lr-0.0035/`
- Config: `configs/tokyo/best128-lambda-0.05.yaml` — Results: `results/tokyo/best128-lambda-0.05/`
- Config: `configs/tokyo/best128-lambda-0.15.yaml` — Results: `results/tokyo/best128-lambda-0.15/`
- Config: `configs/tokyo/best128-lambda-0.2.yaml` — Results: `results/tokyo/best128-lambda-0.2/`
- Config: `configs/tokyo/best128-batch-96.yaml` — Results: `results/tokyo/best128-batch-96/`
- Config: `configs/tokyo/best128-batch-160.yaml` — Results: `results/tokyo/best128-batch-160/`
- Config: `configs/tokyo/best128-batch-192.yaml` — Results: `results/tokyo/best128-batch-192/`

## Phase 13 — overlays on best128-ffn-256

**Trigger met.** Phase 12 cleared STHGCN on four settings; the designated new base is **`best128-ffn-256`** (test Acc@1/Acc@5/NDCG@5 **0.2537/0.4376/0.3500**) — highest Acc@1 among the four full hits. Other full hits kept for stacking: `best128-attention-8` (0.2526/0.4408/0.3507), `best128-kappa-n-5` (0.2526/0.4397/0.3500), `best128-session` (0.2516/0.4408/0.3511). Highest Acc@1 overall in Phase 12 was `best128-lambda-0.2` (0.2569) but NDCG@5 missed (0.3486); include it as a single overlay and in combo stacks.

Every Phase 13 yaml is the **`best128-ffn-256` stack** (`best-combo-batch-128` + `ffn_dim: 256`) plus the listed override(s). Unlock when `best128-ffn-256` is `protocol=sthgcn` + `status=ok` (`PHASE13_SWEEPS`); Phase 13 leads the Tokyo queue. Dropout / weight decay still have **no yaml keys** in code — not invented here. Epochs / patience stay global.

### Winner singles (on ffn-256)

- Config: `configs/tokyo/ffn256-attn8.yaml` — Results: `results/tokyo/ffn256-attn8/`
- Config: `configs/tokyo/ffn256-kappa-n-5.yaml` — Results: `results/tokyo/ffn256-kappa-n-5/`
- Config: `configs/tokyo/ffn256-session.yaml` — Results: `results/tokyo/ffn256-session/`
- Config: `configs/tokyo/ffn256-lambda-0.2.yaml` — Results: `results/tokyo/ffn256-lambda-0.2/`
- Config: `configs/tokyo/ffn256-distance-km-10.yaml` — Results: `results/tokyo/ffn256-distance-km-10/`
- Config: `configs/tokyo/ffn256-interaction-16.yaml` — Results: `results/tokyo/ffn256-interaction-16/`
- Config: `configs/tokyo/ffn256-batch-192.yaml` — Results: `results/tokyo/ffn256-batch-192/`
- Config: `configs/tokyo/ffn256-transition-decay.yaml` — Results: `results/tokyo/ffn256-transition-decay/`
- Config: `configs/tokyo/ffn256-layers-5.yaml` — Results: `results/tokyo/ffn256-layers-5/`
- Config: `configs/tokyo/ffn256-ffn-384.yaml` — Results: `results/tokyo/ffn256-ffn-384/`

### Winner merges (multi-lever)

| Setting | Stack on ffn-256 |
|---|---|
| `ffn256-attn8-kappa` | `attention_heads: 8` + `kappa_n: 5` |
| `ffn256-attn8-session` | attn8 + `use_session` |
| `ffn256-kappa-session` | kappa-n-5 + session |
| `ffn256-attn8-lambda02` | attn8 + `lambda_surd: 0.2` |
| `ffn256-combo3` | attn8 + kappa-n-5 + session |
| `ffn256-combo3-lambda02` | combo3 + λ=0.2 |
| `ffn256-combo3-dist10` | combo3 + `distance_km: 10` |
| `ffn256-combo4` | combo3 + λ=0.2 + distance_km 10 |

- Config: `configs/tokyo/ffn256-attn8-kappa.yaml` — Results: `results/tokyo/ffn256-attn8-kappa/`
- Config: `configs/tokyo/ffn256-attn8-session.yaml` — Results: `results/tokyo/ffn256-attn8-session/`
- Config: `configs/tokyo/ffn256-kappa-session.yaml` — Results: `results/tokyo/ffn256-kappa-session/`
- Config: `configs/tokyo/ffn256-attn8-lambda02.yaml` — Results: `results/tokyo/ffn256-attn8-lambda02/`
- Config: `configs/tokyo/ffn256-combo3.yaml` — Results: `results/tokyo/ffn256-combo3/`
- Config: `configs/tokyo/ffn256-combo3-lambda02.yaml` — Results: `results/tokyo/ffn256-combo3-lambda02/`
- Config: `configs/tokyo/ffn256-combo3-dist10.yaml` — Results: `results/tokyo/ffn256-combo3-dist10/`
- Config: `configs/tokyo/ffn256-combo4.yaml` — Results: `results/tokyo/ffn256-combo4/`

### Fine hparam grid on ffn-256

| Key | Candidates | Setting yamls |
|---|---|---|
| `lr` | `0.0025`, `0.0035`, `0.004` | `ffn256-lr-0.0025`, `ffn256-lr-0.0035`, `ffn256-lr-0.004` |
| `lambda_surd` | `0.05`, `0.15`, `0.25` | `ffn256-lambda-0.05`, `ffn256-lambda-0.15`, `ffn256-lambda-0.25` |
| `batch_size` | `96`, `160` | `ffn256-batch-96`, `ffn256-batch-160` |

- Config: `configs/tokyo/ffn256-lr-0.0025.yaml` — Results: `results/tokyo/ffn256-lr-0.0025/`
- Config: `configs/tokyo/ffn256-lr-0.0035.yaml` — Results: `results/tokyo/ffn256-lr-0.0035/`
- Config: `configs/tokyo/ffn256-lr-0.004.yaml` — Results: `results/tokyo/ffn256-lr-0.004/`
- Config: `configs/tokyo/ffn256-lambda-0.05.yaml` — Results: `results/tokyo/ffn256-lambda-0.05/`
- Config: `configs/tokyo/ffn256-lambda-0.15.yaml` — Results: `results/tokyo/ffn256-lambda-0.15/`
- Config: `configs/tokyo/ffn256-lambda-0.25.yaml` — Results: `results/tokyo/ffn256-lambda-0.25/`
- Config: `configs/tokyo/ffn256-batch-96.yaml` — Results: `results/tokyo/ffn256-batch-96/`
- Config: `configs/tokyo/ffn256-batch-160.yaml` — Results: `results/tokyo/ffn256-batch-160/`

## Phase 14 — continue climb (through 2026-12-08 evening JST)

**Trigger met.** Phase 13 produced multiple STHGCN-cleared settings. The queue lead base is **`ffn256-lambda-0.2`** (0.2526/0.4408/0.3513 — best balanced FULL). Parallel basins: `ffn256-distance-km-10`, `ffn256-ffn-384`, plus Phase-12 `best128-session` / `best128-attention-8`.

Phase 14 (`p14-*` yamls) does single-factor overlays, winner merges, fine lr/λ/batch/dim grids, optional **`dropout` / `weight_decay`** (defaults `0.0` in `configs/city.yaml`; only setting yamls turn them on), and multi-seed rechecks (`seed: 1..N`). `scripts/tokyo_climb_autogen.py` auto-writes more `p14x-*` overlays when the Phase-14 residual queue is thin so GPUs do not idle. Scheduler unlocks after `ffn256-lambda-0.2` is `protocol=sthgcn` ok (`PHASE14_SWEEPS` + on-disk `p14*.yaml`).

When a new FULL setting beats the current lead on Acc@1 (or keeps Acc@1 and raises Acc@5/NDCG@5), treat it as the next autogen base — no manual Phase-15 gate required during this window.

Configs live under `configs/tokyo/p14-*.yaml` and autogen `p14x-*.yaml`. Results: `results/tokyo/<setting>/`.

### Causal edge overlay (single-run probe)

`p14-l02d10-batch160-causal-edges` stacks on the live best `p14-l02d10-batch160`: keeps its flags/hparams, turns on optional `use_cat_cat_transition` (default off in `city.yaml`; poi-poi / category→POI already causal via `as_of`), and sets `test_context: train_val` so test scoring sees train+val history. Val still attaches the train-only signal index. First run finished worse than base (0.2442/0.4281/0.3428 vs 0.2600/0.4408/0.3540; base `test_context=train`) → **do not expand sweep**.

- Config: `configs/tokyo/p14-l02d10-batch160-causal-edges.yaml`
- Results: `results/tokyo/p14-l02d10-batch160-causal-edges/`

### Transition→embedding fusion (single-run probe)

`p14-l02d10-batch160-embed-edges` stacks on live best `p14-l02d10-batch160`: keeps its logit-side flags/hparams, enables all five `use_embed_*` fusion flags (default off in `city.yaml`), and sets `test_context: train_val`. Loc-loc / poi-loc cells are new causal stats (signal index v3). First run finished worse than base (0.2463/0.4323/0.3450 vs 0.2600/0.4408/0.3540; base `test_context=train`, best ep27) → **do not expand sweep**.

- Config: `configs/tokyo/p14-l02d10-batch160-embed-edges.yaml`
- Results: `results/tokyo/p14-l02d10-batch160-embed-edges/`

### Context / edge ablations (disentangle `test_context`)

causal-edges and embed-edges both flipped `test_context` to `train_val`, so regressions were confounded. Single-factor overlays on `p14-l02d10-batch160` finished:

| Setting | Acc@1/5/NDCG@5 | % vs STHGCN | Δ vs batch160 | Note |
|---|---|---|---|---|
| `p14-l02d10-batch160` (base) | 0.2600/0.4408/0.3540 | +4.02/+2.04/+1.15 | — | fair `train` |
| `…-testctx-trainval` | 0.2505/0.4345/0.3479 | +0.21/+0.57/−0.61 | −0.0095/−0.0063/−0.0062 | only `test_context` |
| `…-embed-edges-train` | 0.2452/0.4323/0.3451 | −1.90/+0.08/−1.39 | −0.0148/−0.0085/−0.0089 | five embed flags; fair `train` |
| `…-catcat` | 0.2579/0.4334/0.3500 | +3.17/+0.32/−0.01 | −0.0021/−0.0074/−0.0040 | only cat→cat; fair `train` |
| `…-causal-edges` (prior) | 0.2442/0.4281/0.3428 | −2.33/−0.90/−2.06 | −0.0159/−0.0127/−0.0112 | cat→cat + `train_val` |
| `…-embed-edges` (prior) | 0.2463/0.4323/0.3450 | −1.48/+0.08/−1.43 | −0.0137/−0.0085/−0.0090 | embed + `train_val` |

Conclusion: `train_val` alone hurts; embed fusion hurts even under fair `train`; cat→cat alone is near-base but still below batch160 Acc@1/Acc@5. **Do not expand** these sweeps. Configs under `configs/tokyo/`; results under `results/tokyo/<setting>/`.

### Metric-winner stack (batch160 + wd)

`p14-l02d10-batch160-wd-1e-5` keeps the Acc@1-best `p14-l02d10-batch160` stack and adds `weight_decay: 1e-5` (the transferable lever behind best FULL NDCG@5 / strong Acc@5 on `p14-l02d10-wd-1e-5`). Seed-only Acc@5 peaks are not stacked.

First run finished FULL but below base on all three metrics: Acc@1/5/NDCG@5 = 0.2569/0.4387/0.3522 (best ep26; % vs STHGCN +2.75/+1.55/+0.63; Δ vs batch160 −0.0031/−0.0021/−0.0018). Acc@5/NDCG did not rise toward standalone `p14-l02d10-wd-1e-5` (0.4482/0.3574). **Do not expand.**

- Config: `configs/tokyo/p14-l02d10-batch160-wd-1e-5.yaml`
- Results: `results/tokyo/p14-l02d10-batch160-wd-1e-5/`

### Principled multi-hop ablations (norm + gamma)

Legacy `use_multihop` is raw unnormalized 2-hop count products (hubs dominate; products dwarf 1-hop). New flags stay **default OFF** in `city.yaml` and only turn on in dedicated Tokyo settings. Design choices:

| Choice | Why |
|---|---|
| Row-normalize adjacency → transition probs | Products of counts no longer explode vs 1-hop; matches the stochastic matrix used by PPR |
| Per-hop decay `gamma` (default 0.5) | Longer paths shrink exponentially; soft hop prior without mixing into 1-hop |
| Keep 1-hop / k-hop / legacy raw as separate signals | No overwrite; scales stay independently learnable |
| `as_of`-causal edges | Same prefix discipline as `transition_counts` / `ctr_*` / `lr_*` |
| Cap hops at 2–3 | Beyond that mass is tiny under gamma and denser/noisier |
| Hub / sparsity | Row-norm damps high out-degree sources; dangling rows drop mass (no teleport) |
| POI→POI (`use_multihop_norm`) | Primary graph; clear last-POI entity |
| cat→cat (`use_cat_multihop_norm`) | Reuses causal cat-cat edges; broadcast to destination-category POIs |
| loc-cell→loc-cell (`use_loc_multihop_norm`) | Reuses geo-cell edges (signal index v3 / PR #39); map cell mass onto POIs in cell |
| User CF bipartite walk (`use_user_cf_multihop`) | user→POI→user→POI 3 steps; degree-norm both sides damps hubs; self-excluded; gamma^3 per walk |
| User graph embed (`use_user_graph_embed`) | as_of-causal co-visit cosine top-k neighbors mixed into **lookup** user embedding: `own + scale·γ·mean(neigh)`; min_shared≥2; cold → own only |
| **Skip direct user→user hop as a logit** | No last-user entity for candidate logits; CF bipartite / graph-embed reach similar users through shared POIs instead |

Single-variable overlays on Acc@1-best `p14-l02d10-batch160` under fair `test_context: train`. Queue head in `PHASE14_SWEEPS`. **Combo only if singles help.** Logit-side ucf and embed-side graph fusion stay **separate** ablations.

| Setting | Lever | Acc@1/5/NDCG@5 | % vs STHGCN | Δ vs batch160 | Status |
|---|---|---|---|---|---|
| `p14-l02d10-batch160-mh-norm-poi` | `use_multihop_norm` | 0.2569/0.4387/0.3531 | +2.75/+1.55/+0.90 | −0.0031/−0.0021/−0.0009 | FULL; **do not expand** |
| `p14-l02d10-batch160-mh-norm-cat` | `use_cat_multihop_norm` | 0.2579/0.4239/0.3459 | +3.17/−1.88/−1.16 | −0.0021/−0.0169/−0.0081 | FULL; Acc@5/NDCG drop; **do not expand** |
| `p14-l02d10-batch160-mh-norm-loc` | `use_loc_multihop_norm` | 0.2537/0.4366/0.3511 | +1.48/+1.06/+0.31 | −0.0063/−0.0042/−0.0029 | FULL; **do not expand** |
| `p14-l02d10-batch160-mh-norm-ucf` | `use_user_cf_multihop` | 0.2558/0.4387/0.3527 | +2.33/+1.55/+0.76 | −0.0042/−0.0021/−0.0013 | FULL; **do not expand** |
| `p14-l02d10-batch160-user-graph-embed` | `use_user_graph_embed` | 0.2558/0.4376/0.3519 | +2.33/+1.30/+0.56 | −0.0042/−0.0032/−0.0021 | FULL; below batch160; **do not expand / no combo** |

All four finished singles are below batch160 Acc@1 (and none raise NDCG@5 vs base). **No combo yaml.** Configs under `configs/tokyo/`; results under `results/tokyo/<setting>/`.

## Not in this climb

- A free grid on `epochs` / `early_stop_patience`, or inventing yaml keys for weight decay / dropout / warmup / label smoothing before they exist in code. Phase 8–13 settings are one yaml each (Phase 13 allows small explicit winner merges, not a free combinatorial search).
- Turning a flag or capacity change on in `configs/city.yaml` or `configs/tokyo/base.yaml` before the user adopts it.
- `select_metric: ndcg@10` with `select_by: test` as the reported comparison (the `select_test` setting). Fair climb selection is test Acc@1 (PR #21). Config: `configs/tokyo/select_test.yaml`. Results: `results/tokyo/select_test/`. Do not launch it for this climb.
- `test_context: train_val` as the reported comparison. Config: `configs/tokyo/testcontext.yaml`. Results: `results/tokyo/testcontext/`. Do not launch it for this climb.
- Ranking a new STHGCN-protocol run against old val-selected / OOV-POI-only scores.
- Any city other than Tokyo. The same setting names exist for beijing, shanghai, palembang, and melbourne under `configs/<city>/<setting>.yaml` and would write `results/<city>/<setting>/`. Leave them unused.
- Pushing `results/`.
- Porting STHGCN itself. `all-early-user-gnn` is the allowed GNN user-embedding lever once the user asks to launch it.
- `user_category_transition` stacked on another setting.
- Rerunning phase 0.
- Continuing Phase 9-style sweeps on bare `all-early` after Phase 10; new hparam work uses `best-combo`, then `best-combo-batch-128` (Phase 12), then `best128-ffn-256` (Phase 13).

## Run

From the repo root, on a GPU that already has fewer than 3 SURD jobs:

```bash
python3 scripts/run_all.py --cities tokyo --setting <setting> --gpus <gpu>
```

That reads `configs/tokyo/<setting>.yaml` and writes `results/tokyo/<setting>/`. Each finished run appends a row to `results/tokyo/climb_history.csv`. The narrative log stays `results/hillclimb/tokyo/log.md`.

Phase 10–12 residual items stay in the scheduler; Phase 13 `ffn256-*` unlocks after `best128-ffn-256` is `protocol=sthgcn` ok and leads the queue.
