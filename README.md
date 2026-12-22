# SURD_POI

The default [PPT-17 Dynamic configuration](configs/global/ppt17.yaml) runs a standalone neural model on one device. The output contains every POI in the STHGCN training dictionary. Each query generates sixteen signed coefficients, shared across the full dictionary. There is no retrieval stage.

## Quick start

Use Linux, Python 3.12, OpenMP and curl. Beijing is included. The `ppt17` environment installs only the neural dependencies. The `ppt` environment adds LightGBM for comparisons and fusion. For CPU choose `cpu` instead of `cuda` and activate the corresponding `-cpu` environment.

```bash
bash scripts/setup_replay.sh cuda ppt17
source .venv-ppt17-cu126/bin/activate
python scripts/train.py --cities beijing --offline --device cuda:0 --out artifacts/bj17
python scripts/evaluate.py --checkpoint artifacts/bj17 --device cuda:0
```

For comparisons, the following commands score all models on the same test queries and replay the standalone neural branch of a joint checkpoint.

```bash
bash scripts/setup_replay.sh cuda ppt
source .venv-ppt-cu126/bin/activate
python scripts/train.py --model ppt17_compare --cities beijing tokyo bandung --device cuda:0 --out artifacts/iso --ablate
python scripts/train.py --model ppt17_compare --history all_target --cities beijing tokyo bandung --device cuda:0 --out artifacts/all
python scripts/summarize_ppt17.py artifacts/iso artifacts/all --out artifacts/paired.csv
python scripts/evaluate.py --model ppt17_dynamic --checkpoint artifacts/iso --city tokyo --device cuda:0
python scripts/audit_ppt17.py --cities beijing tokyo bandung
```

Both train.py and run_all.py train all 15 cities sequentially by default. Use `--cities` to select a subset. The auto setting chooses cuda:0 if available and CPU otherwise. An explicit CUDA device fails if unavailable. Missing files under replay_data are fetched from pinned Massive-STEPS revisions. Use `--offline` for local files, `--raw DIR` for an existing directory, `--check` for a preflight and `--resume` with the same command and output directory to reuse completed cities.

## Model and protocol

- The city XAttn-PPT profiles keep P/C/T/L streams, 11 pair and higher-order interactions, the base and four unique blocks, user embedding and both 26-component SURD routers. Query residuals and a same-step Q/K sigmoid gate preserve information even for one observed check-in.
- The MLP sees the routed trajectory, gated user vector, log of one plus the untruncated prefix length and the singleton indicator. Its last layer starts at zero. Each output modifies a learned global coefficient. The logit is the sum of a learned positive scale times the standardized bilateral PPT score and the weighted statistics. Feature order and initialization are in the model profile. The original seven features retain continuous values, same-category uses a binary match and the other eight use the tree's sparse codes.
- `--model` accepts ppt17_original (seven signals), ppt17_gated (seven with query repair), ppt17_static (global coefficients), ppt17_dynamic, ppt17_fusion (dynamic, one tree and their sum) and ppt17_compare (all six results). The tree fits one city-specific histogram of all positives and negatives. Equal vectors share multiplicity weights with each negative weighted by 1/(V-1). The tree uses CPU. No tree training or imports are needed in standalone Dynamic.
- STHGCN membership is fixed from Train after skipping user and trail starts. Evaluation uses valid trajectory terminals with eligible users and labels. Previously unobserved but eligible POIs retain an output column. This is an offline model with a fixed train vocabulary.
- Default train_isolated uses Train for training, Train plus validation for validation and all splits for test. The all_target control allows all splits at every stage. Historical features always require timestamps strictly before the target second. Trajectory encoding uses up to 50 steps. SURD uses the last fully released snapshot, starting at 256 eligible transitions and growing by a factor of 1.5. Both protocols use the Train category dictionary for the encoder.
- Training uses chronological batches, eight epochs, full cross-entropy and SURD regularization. Validation selects epochs and then the optional positive tree coefficient by Acc@1 + Acc@5 + NDCG@5. Test metrics are computed after selection. `--ablate` additionally masks the 11 interaction blocks of the primary neural branch at inference.
- Each run contains run.json and metrics.csv. Each completed city contains filter.json, model_config.json, report.json, predictions.npz and, for training, best.pt. The arrays include exact ranks and top five raw Train ID indices per branch. Dynamic saves per-query weights and their feature order. Ties prefer lower Train IDs. The summary script checks test identities before comparing protocols and reports paired Top-1 gains and losses on overall, singleton and multi-step queries.

## Optional two-stage control

Choose `--model ppt17_warm` for a neural-only alternative. This fits Static, freezes the validation-selected weights including both routers and all 16 global coefficients, and trains only the new residual MLP for two chronological passes at learning rate 0.0005. Validation selects one of these two passes. The checkpoint and predictions include both Static and the refined Dynamic branch. The latter can be extracted with `scripts/evaluate.py --model ppt17_dynamic --checkpoint RUN`. The six-way comparison continues to use end-to-end Dynamic.

## Earlier interfaces

Explicit `--config configs/global/ppt_lgbm.yaml` runs the original gated seven-signal hybrid. Use `--config configs/global/ppt.yaml` for its ungated control. These retain the previous all_target implementation.
The earlier shortlist experiment is available with --config configs/global/attention.yaml or run_all.py --setting joint. It needs the replay environment with LightGBM, C++17 and Python headers. One frozen all_target tree selects up to 32 candidates for a SURD-XAttn residual. The legacy PPT + Depart + Tree + Pref fusion remains a separate experiment in src/city_branch/fusion.py.

```bash
bash scripts/setup_replay.sh cuda
source .venv-replay-cu126/bin/activate
python scripts/train.py --config configs/global/attention.yaml --cities beijing --out artifacts/bj_joint
python scripts/train.py --config configs/global/ppt.yaml --cities beijing --out artifacts/bj_ppt
python scripts/compare_ppt_pool.py --checkpoint artifacts/bj_ppt/beijing/best.pt --pool artifacts/bj_joint/beijing/predictions.npz
```

This optional diagnostic compares the neural branch alone with and without the saved shortlist mask. It checks query order and labels. It ignores tree logits from both models.

## Other interfaces

- [Frozen replay](docs/replay-zh.md) and [history experiments](docs/global-history.md) use scripts/global_history.py with the earlier evaluation cohort.
- The original city pipeline remains available via scripts/run_all.py --setting base or another named city profile. For prepared data use scripts/train.py --data DIR and scripts/evaluate.py --data DIR --ckpt FILE.
- See [the code map](docs/README.md) and [original full-vocabulary design](SURD_POI_Efficient_Scoring_Design2.md).
