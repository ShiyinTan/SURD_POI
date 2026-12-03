# Climb plan

One city at a time. Tokyo is first. Do not start another city's climb until this one is adopted. Adoption means the user says a setting may become that city's default. Until then, `configs/city.yaml` and every `configs/<city>/base.yaml` keep new flags off. A lever is turned on only in `configs/<city>/<setting>.yaml`.

Target, Massive-STEPS STHGCN on Tokyo: Acc@1 0.250, Acc@5 0.432, NDCG@5 0.350. Acc@K is Recall@K. A run beats the target only when all three are at or above those numbers on the test split, with `test_context: train` and `select_by: val`. `select_by: test` is not a win.

Fair protocol for every climb run: `eval_targets: last_only`, `test_context: train`, `select_by: val`, `select_metric: ndcg@10` unless a setting says otherwise. Results go to `results/<city>/<setting>/`. Training keeps `checkpoints/best.pt` only when the tracked metric improves, and deletes `checkpoints/last.pt`. A physical GPU runs at most 2 SURD jobs. Do not commit or push `results/`.

## Already measured (do not rerun)

Tokyo test, n=949. Checkpoint is best validation NDCG@10 unless noted. These jobs started before the `results/<city>/<setting>/` layout, so the files are under `results/hillclimb/tokyo/runs/`.

| setting | Acc@1 | Acc@5 | NDCG@5 | note |
|---|---:|---:|---:|---|
| base, 50 epochs | 0.1791 | 0.3056 | 0.2470 | signals off, epoch 35 |
| popularity | 0.1992 | 0.3498 | 0.2797 | epoch 30 |
| signals | 0.2002 | 0.3857 | 0.2970 | epoch 17 |
| graph | 0.1981 | 0.3161 | 0.2596 | transition and multihop only |
| habits | 0.2107 | 0.4162 | 0.3181 | best Acc@5 and NDCG@5, epoch 38 |
| probe | 0.1981 | 0.3741 | 0.2933 | frozen scales, best validation Acc@1, epoch 12 |
| all (without user transition or recency) | 0.2255 | 0.3836 | 0.3074 | best trained Acc@1 so far |
| all (every signal) | 0.1939 | 0.3730 | 0.2897 | epoch 15, `runs/all_v2` |
| user_category_transition | 0.1960 | 0.3203 | 0.2607 | flag alone, epoch 45, `results/tokyo/user_category_transition/` |
| linear feature probe | 0.2150 | 0.4036 | 0.3143 | not a trained model |
| distance × count probe | 0.2044 | 0.3741 | 0.2939 | worse than the linear probe |

A linear mix of the current features does not clear Acc@1 0.250. Freezing those weights and training the SURD weights on top made Acc@1 worse (0.198). Do not retune `lr`, `epochs`, `repeat_decay`, or `distance_km` instead of adding a signal.

## In order

1. **`all`** — done. Every current signal, including user transition and full-history recency. Files: `results/hillclimb/tokyo/runs/all_v2/`. Best validation NDCG@10 was epoch 15 (0.3075). Test Acc@1 0.1939, Acc@5 0.3730, NDCG@5 0.2897. Worse than the earlier `all` run that omitted user transition and recency. Do not rerun the kitchen sink. STHGCN is not beaten.

2. **`user_category_transition`** — done, and dropped. Flag alone in `configs/tokyo/user_category_transition.yaml`. Files: `results/tokyo/user_category_transition/`. Best validation NDCG@10 at epoch 45 (0.2749). Test Acc@1 0.1960, Acc@5 0.3203, NDCG@5 0.2607. It does not beat Acc@1 0.2255 or Acc@5 0.4162. Do not stack it.

3. **`collab`** — next. New flag, off everywhere except `configs/tokyo/collab.yaml`. Score POIs visited by users who share this user's POIs. About 58% of Tokyo test targets never appear in that user's train history, so another personal-count feature cannot hit them. Run this alone first. Write `results/tokyo/collab/`.

4. **`pair`** — new flag, off everywhere except `configs/tokyo/pair.yaml`. Order-2 transition from the last two known POIs. Run only if `collab` does not raise Acc@1. Tokyo has 2494 POIs and 9691 user visits, so many pairs will be empty. Drop the lever if the validation Acc@1 does not move.

## Not in this climb

- Hyperparameter search.
- Turning a flag on in `configs/city.yaml` or `configs/tokyo/base.yaml` before the user adopts it.
- `select_test` / `testcontext` as the reported comparison. Those settings exist for the five small cities and stay unused here.
- Any city other than Tokyo.
- Pushing `results/`.

## Run

From the repo root, on a GPU that already has fewer than 2 SURD jobs:

```bash
python3 scripts/run_all.py --cities tokyo --setting <setting> --gpus <gpu>
```

That reads `configs/tokyo/<setting>.yaml` and writes `results/tokyo/<setting>/`. The narrative log stays `results/hillclimb/tokyo/log.md`.
