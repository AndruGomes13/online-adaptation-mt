# Benchmark

Runs every policy through every eval env and turns the results into flat tables and plots.

```bash
cp experiments/benchmark/policies.example.yaml policies.yaml          # list your checkpoints
uv run experiments/benchmark/run.py policies.yaml --dry-run           # what is missing
CUDA_VISIBLE_DEVICES=0 uv run experiments/benchmark/run.py policies.yaml
uv run experiments/benchmark/plot.py logs/benchmark/v3                # any machine, no Isaac Lab
# --baseline <method>: differences to it in slab.csv; --show <method>, repeated: the methods in the figures (10 at most)
```

```
policies.yaml ─┐
suite.py ──────┴─> run.py ──> logs/benchmark/v3/<condition>/<method>-s<train seed>-<checkpoint hash>-e<eval seed>.json
                     │                         │
                 oamt-eval                results.py ──> plot.py ──> report-<robot>/*.csv, *.png
```

| file | what it does |
|---|---|
| `suite.py` | the conditions: a name, a task and its `oamt-eval` arguments; `VERSION` |
| `run.py` | one `oamt-eval` process and one file per (condition, policy); skips the files that exist |
| `results.py` | loads the files as rows: `episodes`, `segments` (tracking), `curve` (speed error by distance) |
| `plot.py` | the figures; everything in them is a filter and a group-by of those tables |

One policy takes about 50 min on an RTX 5090 without sand: 25 s per tiles eval, 45 s per strip, arena or tracking eval,
75 s per slab eval, 100 s per paths eval and 135 s for the course. Sand comes last because it takes about 40 min more; skip it by stopping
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
| `lin_vel_error_mps`, `yaw_rate_error_radps` | mean tracking error over the episode's finite samples |
| `distance_m` | distance walked along the commands |
| `energy_per_weight_m` | joint energy over the robot's weight; its sum over the sum of `distance_m` is the cost of transport (COT) |
| `foot_slip_m` | distance the loaded feet slide, summed over the feet; needs a contact sensor: tiles and tracking tests |

Divide sums, not episodes: a robot that barely moved has no meaningful COT of its own, and leaving it out flatters the
policies that get stuck.

## Friction

The tracking test on a rigid slab of friction `<mu>`, in three families:

- `friction_<mu>`: on PhysX, where the policies trained.
- `pushed_<mu>`: the same with a push of up to 1 m/s in x and in y every 2 s; the training's are up to 0.5 m/s.
- `newton_<mu>`: on Newton, like the other grounds. A difference between policies that only Newton shows comes from the
  change of simulator, not from the friction. Newton's sliding contact is exact on the ice (0.1) and a compromise at
  0.2 to 0.4, and its feet slip far less than PhysX's at 0.6 (`src/oamt/terrain/mujoco_contacts.py`): take conclusions
  there from PhysX.

`slab.png` shows each policy against the slab's friction, and `slab.csv` adds intervals and the difference to a
`--baseline`. A policy tuned on Newton has adapted to Newton as well, so test it on both simulators.

On the slab `success` only says that the robot stayed up and inside to the end, so nearly everyone succeeds. In the
order to read them: falls, steady speed error (does it reach the speed), steady yaw rate error (does it turn as told),
response time (how fast, at most 2 s), then COT and foot slip (at what cost). A command the run didn't finish counts as
standing still, so falling early never helps the speed error or the response time. It can help the yaw rate error: a
straight walk asks for no turning, and standing still does none. COT includes the standing between walks, and leaves out
the profile that only turns on the spot. Under pushes there is no response time: every run is pushed 1 s into its first
command. The training reward is not among the metrics: it is mostly joint accelerations, and as it's negative for a bad
policy, falling early improves it.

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

Every eval env but gravel (slow, and tells little). `tiles.csv` has the rough tiles and the blocks tile by tile.
`strip_suite.py` and `material_suite.py` stay as they are; this covers their conditions except three of
`strip_suite.py`'s: firm sand (here: the softer `sand`), the narrower flat strip and the 0.25 m/s crossings.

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
