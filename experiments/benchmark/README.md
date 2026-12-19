# Benchmark

Runs every policy through every eval env and turns the results into flat tables and plots.

```bash
cp experiments/benchmark/policies.example.yaml policies.yaml          # list your checkpoints
uv run experiments/benchmark/run.py policies.yaml --dry-run           # what is missing
CUDA_VISIBLE_DEVICES=0 uv run experiments/benchmark/run.py policies.yaml
uv run experiments/benchmark/plot.py logs/benchmark/v1                # any machine, no Isaac Lab
```

```
policies.yaml ─┐
suite.py ──────┴─> run.py ──> logs/benchmark/v1/<condition>/<method>-s<train seed>-<checkpoint hash>-e<eval seed>.json
                     │                         │
                 oamt-eval                results.py ──> plot.py ──> report-<robot>/*.csv, *.png
```

| file | what it does |
|---|---|
| `suite.py` | the conditions: a name, a task and its `oamt-eval` arguments; `VERSION` |
| `run.py` | one `oamt-eval` process and one file per (condition, policy); skips the files that exist |
| `results.py` | loads the files as rows: `episodes`, `segments` (tracking), `curve` (speed error by distance) |
| `plot.py` | the figures; everything in them is a filter and a group-by of those tables |

One policy takes about 35 min on an RTX 5090 without sand: 25 s per tiles eval, 45 s per strip, arena or tracking eval,
100 s per paths eval and 135 s for the course. Sand comes last because it takes about 40 min more; skip it by stopping
the run.

Every episode has these fields, measured in `oamt-eval` (`shared_records`) unless the env measures them itself:
`outcome` (strips, paths, tracking, course), `time_s` (course) and the tracking errors (paths, against the path's own
command).

| field | meaning |
|---|---|
| `outcome` | the termination that ended the episode |
| `success` | crossed the strip, finished the path, profile or course, or lasted the whole episode (tiles, arena) |
| `fell` | the env's `fell` termination; on the tiles, which have none, any failure |
| `time_s`, `return` | length and return; the return is 0 where the env has no rewards |
| `lin_vel_error_mps`, `yaw_rate_error_radps` | mean tracking error over the episode |

An env's own fields (`pit_cot`, `cross_track_m`, ...) sit next to them. If an env measures a shared field itself (the
paths do), its value stays.

## Changing it

- **A condition:** add it to `conditions()` in `suite.py`. A new env whose success isn't a `crossed`, `done` or
  `time_out` termination also goes in `SUCCESS_TERMS` (`src/oamt/cli/eval.py`).
- **A metric:** add it to the env's episode record, or for every env to the `shared_records` call; it becomes a column.
- **A field about a policy** (adapted ground, real steps): add it to the manifest. It becomes a column, also of evals
  that already ran.
- **An older RMA checkpoint** whose encoder lacks today's inputs: export it once by hand without them and `run.py`
  uses that file. Before #55:
  `uv run oamt-eval export <checkpoint> --overrides env.observations.env_factors.friction=null`.
- **Anything that changes scores:** raise `VERSION`. `run.py` notices changed condition arguments, not a changed
  physics or env.

## What it covers

The conditions of `experiments/benchmark.py`, `strip_suite.py` and `material_suite.py`, which stay as they are, except
the blocks, gravel (slow, and tells little) and three of `strip_suite.py`'s: firm sand (here: the softer `sand`), the
narrower flat strip and the 0.25 m/s crossings.

## Limits

- The intervals show the evaluation's noise, and the training seeds' when there are several. With few seeds they are
  too narrow, and with one they say nothing about another training run.
- No interval means that all episodes agreed, not certainty: 0 falls in 64 still fits a true rate of 5%, 0 in sand's 8
  one of 30%.
- The course scores 0 from the first failed pit on: compare `pits_cleared` too.
- The tracking errors run to the episode's end, so a policy that falls early can look accurate: read them next to
  `fell`.
- Arena success means staying up and inside, not reaching targets (#71's `targets_reached`).
- Sand has 8 crossings at 0.5 m/s in a narrower pit and no arena: don't compare it with the other strips.
