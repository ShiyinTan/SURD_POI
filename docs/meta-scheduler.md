# Meta-scheduler

Coordinates per-city climb queues (Tokyo / Beijing / future). **Default OFF.**

- Config (live-reloaded): [`configs/meta_scheduler.yaml`](../configs/meta_scheduler.yaml)
- CLI: `python scripts/meta_scheduler.py {status,dry-run,once,run}`
- Hook: Tokyo `fill_once` calls `city_may_launch` (no-op when disabled)
- Tests: `python -m unittest tests.test_meta_scheduler -v`

Full usage notes live in the agent store doc `docs/meta-scheduler-usage.md` for this run.
