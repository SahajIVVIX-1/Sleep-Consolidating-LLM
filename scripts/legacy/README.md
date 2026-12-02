# scripts/legacy: Phase 1 snapshot (not runnable on the current code)

These four files are the Phase 1 runner, kept for the record:

| file | what it did |
|---|---|
| `pipeline_phase1.py` | one day and one night end to end, plus all evaluations (was `src/sleepllm/pipeline.py`) |
| `run_phase1.py` | the full cycle |
| `run_day.py` / `run_night.py` | the day half and the night half on their own |

**Why they are here and not fixed.** Later phases replaced the dream generator (`dream.dream()` became
`dream.make_dreams()` with a `DreamState`), the config (`dream.kinds` was removed) and the replay buffer
(`ReplayBuffer()` now needs an old-skill list). `scripts/run_pilot.py` implements the same cycle with all of that, so
repairing the old runner would only duplicate it, and a repair could not be checked without running a night.

**What to use instead**

| you want | run |
|---|---|
| one day and one night, with the same evaluations as Phase 1 | `python scripts/run_pilot.py --days 1 --arms naive --set out_dir=results/mine` |
| the day half only (extract notes) | the shared stage of `run_pilot.py` (`sleepllm.pilot.shared_stage`) |
| the exact Phase 1 numbers in `results/phase1/` | check out commit `bf61d7b`, where these scripts ran against the code they were written for |

Note: `run_pilot.py --arms naive` uses the current answer-first dream generator, so its numbers will not match
`results/phase1/metrics.json` exactly (that run used the first, naive generator; see `LOG.md`, Phase 2 Step A).
