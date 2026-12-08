# Beijing info gap: STHGCN vs SURD (feature / graph inventory)

Asia/Tokyo 2026-12-08. Audit only + queue of cheapest default-off overlays. Sources: Massive-STEPS STHGCN fork notes in `docs/beijing-gap-analysis.md` (`w11wo/Spatio-Temporal-Hypergraph-Model` preprocess), SURD `src/data/features.py`, `src/data/signals.py`, `src/model/*`, Beijing climb history.

**Live Acc@1-best (sthgcn protocol, n=88):** `tt-l015-b96-ig-catcat-l01` **0.4318 / 0.5568 / 0.4964** → **% vs STHGCN (0.453 / 0.640 / 0.552) = −4.7% / −13.0% / −10.1%**.  
Prior: `ig-catcat` 0.4205/0.5682/0.4966 (−7.2/−11.2/−10.0).

---

## 0) How STHGCN builds the hypergraph (fork evidence)

Path on lab: `Massive-STEPS/Spatio-Temporal-Hypergraph-Model/` (STD Beijing via `preprocess_std`).

### (a) Static all-split graph + temporal edge order + sample-time filters

1. **Concat train+val+test** into one `df` (`preprocess_main.preprocess_std` L122–130; NYC twin L21–27).
2. **POI/user LabelEncoders fit on train only** (`preprocess_std` L155–160); OOV → padding. Traj IDs encoded on **full** `df` (L153).
3. `ignore_first` / `only_keep_last` retag SplitTag for **metrics** (`preprocess_fn.py` L40–68) but rows stay in `df`.
4. `remove_unseen_user_poi` (`preprocess_fn.py` L71–95): filters val/test **metric** CSVs; **`preprocess_result["sample"] = df` (full unfiltered)** → written as `sample.csv` (`preprocess_main.preprocess` L219–221).
5. **One-shot static HG** from that file: `generate_hypergraph_from_file(sample_file, …)` (`preprocess_main` L226–228) → `ci2traj_pyg_data.pt` + `traj2traj_pyg_data.pt`.
6. **Not “train-only graph.”** All trajs/check-ins in `sample.csv` are nodes/incidence (`generate_hypergraph_from_file` L42–81; `LBSNDataset.read` loads `sample.csv` + both `.pt`).
7. **traj2traj edges are time-ordered at build:** keep edge only if `end_time[source] <= start_time[target]` (`generate_traj2traj_data` L245–248: `mask_2`). Also distinct traj; intra vs inter-user variants.
8. **At NeighborSampler time (not rebuild):**
   - Query node = `query_pseudo_session_trajectory_id` (previous traj) (`lbsn_dataset.get_node_id` L90–93; set in `ignore_first` via `.shift()`).
   - `max_time` = `last_checkin_epoch_time` (previous check-in) (`get_max_time` L95–98).
   - **ci2traj for query:** keep check-ins with `edge_t <= max_time` (`sampler.NeighborSampler.sample` L186–207) — **target check-in itself is excluded** from the query traj’s visible check-ins.
   - **traj2traj “leakage” filter** via Jaccard on remaining POIs (`filter_traj2traj_with_leakage` L247+; comment L209).
9. **Implication:** Graph is **built once from all splits**, not “only trajs before query.” Temporal constraints apply on **edges** and **sampling**, so later-ending trajs are not direct predecessors — but **val/test-period trajs that finished earlier still sit in the graph** and can be collaborative neighbors. That is **transductive over the full timeline**, not a train-only inductive index. Model comment acknowledges time-filter on ci2traj (`sthgcn.py` L69).

### (b) SURD graphs/signals

- Signal tables: `as_of`-causal (`signals.py`; `_prefix` / `searchsorted(..., side="right")`). Target is after `as_of`.
- Prepare builds `signals_train.npz`, `signals_train_val.npz`, and (when opted in) **`signals_causal_all.npz`** from train+val+test with per-row split codes (`SIGNAL_VERSION` v4).
- `test_context` (`city.yaml` / `config.py`): **`train` | `train_val` | `causal_all`** (default remains **`train`**).
  - `train`: test history = that test trail’s prefix; test attaches train signal index.
  - `train_val`: test history = same-user train+val check-ins with `time < target` **plus** trail prefix; test signals → `signals_train_val.npz`.
  - `causal_all` (**default off**): all sources (transition/multihop, cat/loc, user CF/graph, history, popularity/stats) index train+val+test; each sample queries with `as_of = target_unix - 1` (target + later check-ins excluded). History merge uses the same time policy.
- Sub-flags for `causal_all`:
  - `causal_train_val_mode: include_all` (preferred): on **test** targets, **all train+val rows are always visible** even if some timestamps ≥ target (covers per-user / non-global chrono edges where a train/val traj ends after a test target), **plus** earlier test-period rows (other users in signals; same-user in history) under the time rule.
  - `causal_train_val_mode: strict_time`: every source gated by time ≤ as_of / history `time < target` (TV rows after the target stay hidden).
  - `causal_apply_to_train: false` by default; if true, train/val targets also widen history from the causal_all pool (still strict_time — early train targets still under-use later train data under the time rule).
- Splits: Massive-STEPS Beijing is typically **global-chronological** (train then val then test by time), so under that layout `include_all` ≈ `strict_time` for train+val visibility. If any train/val trajectory ends after a test target time, `include_all` still exposes that TV row to the test sample; `strict_time` hides it.
- `remove_unseen_user_poi` / closed-test coverage (88 targets) unchanged; OOV venues still filtered for metrics. Target itself never enters history or as_of window.

### (c) Variants vs STHGCN numbers

| Variant | Leak target? | Uses other users’ val/test trajs? | Comparable to published STHGCN? |
|---|---|---|---|
| SURD `test_context=train` (default) | No (as_of) | No | Fair inductive; **stricter** than STHGCN HG |
| SURD `test_context=train_val` | No (as_of; context `time < target`) | No (same-user only) | Still stricter; **not** STHGCN-equivalent |
| SURD `test_context=causal_all` (`signals_causal_all.npz` + as_of) | No (`as_of=target_unix-1`) | Yes (time-prefix; `include_all` forces full TV) | **Closer** to STHGCN; **not** strictly comparable to train-only; still ≠ static full `sample.csv` HG |
| Copy STHGCN: static HG on full `sample.csv` | Target blocked on query ci2traj; residual traj2traj risk mitigated by Jaccard filter | Yes | **Matches their recipe**; not a fair SURD default |

### (d) Recommendation + queue

- **Do not** turn city defaults into full-split static HG; `causal_all` stays **opt-in only**.
- **Implemented (PR #52, branch `cursor/causal-all-context-ce90`):** `test_context: causal_all` + `causal_train_val_mode` + unit tests (`tests/test_causal_all_context.py`).
- **Comparability label (required on results / settings notes):** *not strictly comparable to train-only protocol; closer to STHGCN static all-trajectory graph*.
- **Beijing GPU3 (2026-12-08 JST):** first `causal_all` wave finished (`causal_apply_to_train: false`). **Label: not strictly comparable to train-only; closer to STHGCN static all-trajectory graph.**
  - `…-catcat-l01-causal-all-include`: **0.3409 / 0.5227 / 0.4385** → **−24.7% / −18.3% / −20.6%** vs STHGCN
  - `…-catcat-l01-causal-all-strict`: **0.3636 / 0.5455 / 0.4638** → **−19.7% / −14.8% / −16.0%**
  - `…-core-l2-b96-causal-all-include`: **0.3523 / 0.5341 / 0.4466** → **−22.2% / −16.5% / −19.1%**
- **Diagnosis (why weaker than train-only):**
  1. All first-wave yamls had **`causal_apply_to_train: false`** → train/val **history** stayed trail-prefix while test history was widened (history mismatch).
  2. Signal **NPZ was already shared**: `resolve_signal_kind` attaches `signals_causal_all.npz` to train/val/test whenever `test_context=causal_all` (not a train-npz vs test-all-split table split).
  3. **Scale drift (measured on BJ prepared tables):** causal_all 1364 events vs train 1044. Mid-train `as_of` popularity event-mass ratio vs train-only: **strict ≈1.17×**, **include_all ≈1.73×** (BJ is *not* perfectly global-chrono — some val/test times fall inside the train window). Late `as_of`: strict≈include (full table). Features stay `log1p(count)` × learned scale (no extra L1/row-norm on popularity/catcat).
  4. Follow-ups queued: **matched** `*-apply` (`causal_apply_to_train: true`, include+strict, catcat+core, seeds) and **sanity** `…-causal-all-sanity-train` (`causal_index_scope: train`, `causal_widen_history: false`) expecting ≈0.4318.
- Live Acc@1-best under **train-only** protocol remains `ig-catcat-l01` **0.4318 / 0.5568 / 0.4964** → **−4.7% / −13.0% / −10.1%** vs STHGCN (still the fair climb leader).
- Prior `train_val` only: `core-l2-testctx-trainval` Acc@1 **0.3977** (−12.2%); `b96-testctx` **0.4091** (−9.7%).

---

## 1) Item-by-item inventory

| Information | STHGCN | SURD (Beijing lean / core) | Gap? | Legit under `test_context=train`? | Expected benefit (tiny BJ) | Cheap to add? | Existing ablations |
|---|---|---|---|---|---|---|---|
| **POI id embed** | Yes (train LabelEncoder; OOV→pad) | Yes (`P` encoder) | — | Yes | Baseline | — | Always on |
| **Category id** | Yes (venue category) | Yes (`C` encoder + majority POI cat) | — | Yes | Medium | — | `use_user_category`, `use_category_transition` |
| **Lat / lon** | Yes (geo deltas on traj–traj edges) | Yes (L block: unit-sphere xyz + step km/az) | Weaker geo **relations** | Yes (coords are train-visible) | Medium–high on BJ | Signals already: `use_distance`, `use_loc_multihop_norm`, embed loc | Tokyo `distance_*`; BJ core keeps `use_distance` |
| **Timestamps** | Yes (time deltas on edges) | Yes (gap hours in time feats) | — | Yes | Medium | — | Always on |
| **Time-of-day / weekday** | Yes (temporal edge attrs / hour bins in recipe) | Yes (hour/dow sin-cos in feats); optional `use_hour_popularity` | Soft: no dedicated hour-bin **edge** | Yes | Low–medium on BJ | Flag already exists | Tokyo hour; BJ core has hour **off** |
| **User id** | Yes | Yes (`user_mode: lookup` default) | — | Yes | High | — | `user_mode: gnn` (E4) |
| **Trajectory / session structure** | **First-class**: check-in→traj hyperedges; traj is a node type | Trail = ordered history window (`max_history=50`); no traj node | **Missing traj entity** | Partial: can build traj ids from **train** trails only | High in STHGCN; medium if train-only | Medium (new graph type) | `use_session`; session sweeps mixed |
| **Geo / time / transition hyperedges** | **Core**: traj↔traj via shared POIs + geo/time deltas | No hyperedges; approximate via logit signals (`use_transition`, multihop, distance) | **Structural miss** | Train-only edges: yes. **Full-split edges: no** (STHGCN `sample.csv` = train+val+test) | High (their main inductive bias) | Cheap *signal* approx already; true HG expensive | `use_transition` **IG ran → Acc@1 0.4205**; multihop hurt BJ |
| **User–trajectory–POI hypergraph** | Multi-level incidence | Optional `use_user_graph_embed` / `user_mode: gnn` (user–POI, train-only) | Partial proxy | Yes if train-only | Medium | Cheap flags | **IG usergraph Acc@1 0.4091** (= b96, no lift); E4 usergnn queued |
| **Spatial–temporal relations** | Fused in hypergraph transformer edge attrs | Separate: L/time feats + optional signals; no joint ST edge message-passing | Weaker fusion | Yes for feats/signals | Medium | Embed fusion flags exist, default off | Tokyo embed-* mostly flat/hurt; not BJ priority |
| **Category hierarchy** | Flat category (Massive-STEPS) | Flat `venue_category_id` | Neither has deep hierarchy | Yes | Low (data has no tree) | N/A | — |
| **History length / context** | Sees city-wide HG **including test-period trajs** + session path | Test history = **that trail’s prefix only** under `test_context=train` (BJ hist mean ~1.5) | **Severe on BJ** | `train` = fair inductive; `train_val` lengthens same-user history only | High for Acc@1 personalization | Cheap: `test_context: train_val` | **E3 queued** (core-l2 ± b96 testctx) |
| **Negative sampling** | Model/recipe-specific (full / sampled) | Full train-vocab softmax | Not a “missing info” gap | Yes | Low vs STHGCN gap | — | Protocol aligned for ranking metrics |

### Graph propagation

| | STHGCN | SURD |
|---|---|---|
| Mechanism | Hypergraph conv / transformer over ci↔traj and traj↔traj | Causal Transformer on trail tokens + optional **logit-side** candidate signals / embed fusion / user-graph embed |
| Collaborative path | Message passing across users via shared-POI traj edges | Counts / transitions / CF walks aggregated as biases or small embeds |
| Leakage surface | **`generate_hypergraph_from_file(sample.csv)` on full unfiltered df** → val/test trajs in graph | Graphs/signals built from train (or train_val) snapshot only |

---

## 2) What we lack vs what we use less well

**Truly missing (or only via transductive full-history HG):**

1. **Traj–traj hyperedges spanning val/test period** — not legitimate under fair `test_context=train`. Explains a chunk of the published gap; diagnose with E5 (train-only STHGCN rebuild).
2. **Traj as an explicit node / incidence structure** — legitimate if built from train trails only; we never materialize it.
3. **Joint geo+time edge attributes inside a message-passing layer** — we split into features + sparse signals.

**Present but used less well on Beijing:**

1. **Transition / multihop / dense CF signals** — help Tokyo; most overfit on 644 targets (gap doc §5). Exception: **single** `use_transition` or `use_cat_cat_transition` on b96 just hit **0.4205**.
2. **User collaborative graph** — `use_user_graph_embed` did not beat b96 on first try (0.4091); `user_mode: gnn` still running (E4).
3. **Hour-of-week popularity** — off in core; cheap; likely small.
4. **History context** — inductive prefix is short; `train_val` is the only cheap lengthening that stays user-local.

**Not the bottleneck:** POI/cat/user ids, basic time/latlon encoding, full-vocab ranking protocol, category hierarchy (absent in data for both).

---

## 3) Ranked missing / underused items

| Rank | Item | Why ranked here | Action |
|---:|---|---|---|
| **1** | Transductive traj–traj HG (test trajs in `sample.csv`) | Structural + code-backed; BJ short trails amplify | E5 offline; do **not** copy into SURD defaults |
| **2** | Short test history under `test_context=train` | BJ hist ~1.5; personalization starved | E3 `train_val` (queued) |
| **3** | Train-only transition / cat→cat structure | Closest cheap proxy to HG transitions; **already +Acc@1 to 0.4205** | Keep as own settings; seed/λ neighbors |
| **4** | Capacity / overfit vs collaborative signals | Dense signals hurt; lean core + selective one-flag helps | b96 multi-seed + neighbors (queued) |
| **5** | User–POI graph (`gnn` / user_graph_embed) | Legitimate collab without test trajs; first IG flat | E4 + later revisit |
| **6** | Explicit train-only traj hypergraph | Faithful STHGCN-shaped inductive prior | Expensive; defer |
| **7** | Hour / ST embed fusion | Minor residual | Optional hour IG yaml |

---

## 4) Concrete default-off additions (city.yaml untouched)

Cheapest 2–3 already queued / completed on GPU3:

| # | Setting | Flag(s) | Status (2026-12-08 ~12:15 JST) | Acc@1 / Acc@5 / NDCG@5 | % vs STHGCN |
|---|---|---|---|---:|---:|
| IG1 | `tt-l015-b96-ig-transition` | `use_transition: true` | **done** | 0.4205 / 0.5568 / 0.4927 | **−7.2 / −13.0 / −10.7** |
| IG2 | `tt-l015-b96-ig-catcat` | `use_cat_cat_transition: true` | **done (Acc@1-best)** | **0.4205 / 0.5682 / 0.4966** | **−7.2 / −11.2 / −10.0** |
| IG3 | `tt-l015-b96-ig-usergraph` | `use_user_graph_embed: true` | done | 0.4091 / 0.5227 / 0.4698 | −9.7 / −18.3 / −14.9 |

Follow-ups (own yamls, still default-off):

- `tt-l015-b96-ig-transition-catcat` — combine the two lifts
- `tt-l015-b96-ig-catcat-seed{1,2}`, `…-l01` — stability / λ
- `tt-l015-b96-ig-hour` — hour popularity only
- E3/E4 already in Beijing scheduler SWEEPS: testctx-trainval, usergnn (±b96)

**Do not** enable these in `configs/beijing/base.yaml` / global city defaults.

---

## 5) Headline answer

Beijing lags STHGCN less because we “forgot POI/cat/time features,” and more because **STHGCN’s hypergraph propagates over a full-split trajectory graph we refuse under train-only context**, while our trail model sees **very short test prefixes** on a **tiny** city. The cheapest inductive proxies (one transition-style signal on the b96 core) already moved Acc@1 from 0.409 → **0.420** (−7.2% vs STHGCN); closing the rest fairly needs train_val context, multi-seed means, and an honest train-only STHGCN re-eval—not copying test trajs into our graph.
