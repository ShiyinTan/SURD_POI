# SURD_POI

For the 15-city split-independent history experiment, see the [GPU and CPU replay guide](docs/replay-zh.md). It uses `scripts/global_history.py` with `configs/global/replay.yaml` for frozen inference and `configs/global/train.yaml` for fitting.

Next-POI scoring with a per-venue SURD prior. The method is specified in `SURD_POI_Efficient_Scoring_Design2.md`. The code map is `docs/README.md`.

One small city, with signals left off. A physical GPU runs at most 2 SURD jobs.

```bash
python3 scripts/run_all.py --cities palembang --gpus 0
```

Popularity for that city only, in `configs/palembang/popularity.yaml`. The run lands in `results/palembang/popularity/`.

```bash
python3 scripts/run_all.py --cities palembang --setting popularity --gpus 0
```
