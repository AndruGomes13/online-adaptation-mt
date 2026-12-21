# Learning on the fly in the arena

[Learning on the Fly](https://arxiv.org/abs/2508.21065) for the ANYmal-D of this repo. One robot walks for 10 s in an
arena (`oamt.arena`, Isaac Lab on Newton), NablaEngine learns the ground from its log, PPO adapts the policy in Nabla,
and the robot goes on with the new policy. Three rounds.

The start policy is trained on Isaac Lab's rough terrain with random friction on the feet, nothing softer. The arena's
grounds are the test only: the loop sees them through the robot's log and never reads their parameters.

## Method

- `sim.py`: the arena's robot in Nabla, from the model Newton exports, with the same motor network. In the air it
  follows Isaac Lab's robot to ~4% of the change in joint speed per step.
- `contact.py`: the learned ground. A floor (height, friction, softness) and a network that only resists the motion of
  two points of each leg, so it cannot drive the robot. Fitted through the engine's gradients over two control steps,
  from a hard and from a soft start; the one that replays held-out parts of the log best is kept.
- `train.py`: PPO on 2048 simulated robots, pulled toward the start policy, with random pushes.
- `sensors.py`: noisy, late readings of the robot's state, and the log with their delay undone.
- `adapt.py`: the loop. The robot gets an adapted policy only if the learned simulator predicts more targets (by 2
  standard errors) and no more than 2 points more falls; it needs no extra robot data.

## Results (2026-12-17)

Targets reached per 20 s episode in the arena, start policy → after rounds 1 / 2 / 3; falls, start → round 3, in
parentheses. 256 episodes, and one run unless it says otherwise. The standard error is 0.03-0.08; the same policy
evaluated again moved by up to 0.16. `*`: the check rejected the new policy, so the one before is evaluated again.
No robot left the arena.

**Ice:** every ice number below except [Ice with the fix](#ice-with-the-fix) is from Newton's ice before that fix,
where sliding feet were lifted off the ice. It made the ice far easier (the start policy fell 2% of the time, not
50%), so those rows are wrong.

Frozen RMA and privileged PPO on these evaluations, the loop from a stronger start, and the "what the gain comes
from" row rerun on the corrected ice: [docs/headroom/m.md](../../docs/headroom/m.md).

### Noisy, late readings

The case nearest to a real robot (`--readings shifted --height feet`). The policy and the log get the noise of Isaac
Lab's training and slow errors of the velocity (0.05 m/s), tilt (0.01 rad) and height (1 cm), all 20 ms late. The
height is over the feet that stand, so the robot cannot tell that it sinks. The loop finds the delay as the one the
simulator follows best, undoes it in the log, and trains the policy with it and with those errors. The motor network's
memory, which no sensor reads, is run again on the joints' readings.

| ground | height over the standing feet | height over the surface |
|---|---|---|
| mud, 3 runs | 1.16 → 1.46 / 1.80 / 1.91 (0% → 1%) | 1.13 → 1.53 / 1.98 / 2.08 (1% → 1%) |
| snow, 3 runs | 1.99 → 2.53 / 2.71 / 2.82 (1% → 1%) | 1.95 → 2.53 / 2.87 / 3.04 (1% → 2%) |
| ice (before the fix) | 1.37 → 1.94 / 2.00 / 1.98* (2% → 3%) | 1.49 → 1.98 / 2.13 / 2.08* (2% → 2%) |
| memory foam | 2.37 → 2.83 / 3.45 / 3.39* (9% → 0%) | 2.37 → 2.63 / 2.95 / 2.86* (9% → 6%) |
| foam | 3.07 → 3.75 / 3.88 / 3.85* (7% → 4%) | 3.14 → 2.89 / 3.49 / 3.56 (7% → 2%) |

Each run on mud and snow has its own recordings and training seed. After round 3:

| ground | height | run 1 / 2 / 3 | standard deviation |
|---|---|---|---|
| mud | feet | 1.80 / 2.17 / 1.77 | 0.22 |
| mud | surface | 2.03 / 2.44 / 1.78 | 0.34 |
| snow | feet | 2.84 / 2.82 / 2.80 | 0.02 |
| snow | surface | 3.05 / 3.05 / 3.02 | 0.02 |

- Every run ends above the start policy, on every ground, and falls stay at 4% or less with the height over the feet.
- Not knowing how deep it stands costs the robot ~0.2 targets on snow. On mud any cost is within the spread between
  runs; on the other grounds there is one run each, and no sign of a cost. The fit makes up for it with a higher floor:
  on mud ~1-2 cm above the standing feet, where it was ~3 cm below the surface.
- The delay was found in all 54 rounds. These runs searched for it on a smoothed log; without smoothing, as in the code
  now, it was found in all 36 of the logs tried.
  In round 1 on sunken ground the margin is thin (the next delay's error is 0-1% larger, with the height over the
  surface), as the simulator still has a rigid floor at the surface.

Two other ways to take the same readings, height over the surface:

| ground | as they are (`raw`) | log also smoothed (removed, in 2377292) |
|---|---|---|
| mud | 1.15 → 2.37 / 2.53* / 2.47* (0% → 4%) | 1.11 → 1.81 / 1.75* / 1.75 (0% → 2%) |
| snow | 1.91 → 2.88 / 2.96 / 3.12* (2% → 5%) | 1.95 → 2.60 / 2.70 / 2.73* (1% → 2%) |
| ice (before the fix) | 1.43 → 1.96 / 2.06 / 1.95* (1% → 11%) | 1.40 → 2.04 / 1.94* / 1.73 (1% → 0%) |
| memory foam | 2.30 → 3.36 / 2.99 / 2.93* (6% → 17%) | 2.37 → 2.58 / 2.37* / 2.59 (7% → 21%) |
| foam | 3.07 → 3.48 / 3.42* / 3.68 (7% → 11%) | 3.05 → 3.09 / 3.27 / 3.16* (5% → 7%) |

- `raw` learns faster but falls more: 4-17% after round 3, against 2-6%.
- Smoothing blurs the foot impacts, and after round 3 reaches fewer targets than no smoothing on every ground.
- The delay costs the start policy more than the noise: on ice (before the fix) 1.90 targets with the noise alone, 1.50 at 20 ms, 1.17 at
  40 ms (11% falls).

### What the gain comes from

With the exact state in the log and no delay:

| ground | learned ground | its floor only | friction only | nothing fitted | another ground's logs |
|---|---|---|---|---|---|
| mud | 0.97 → 2.62 / 2.39* / 2.45* (0% → 0%) | 0.98 → 1.16 / 1.12* / 1.21* (0% → 0%) | 1.01 → 0.98* / 0.91* / 1.00* (0% → 0%) | 1.05 → 0.97* / 0.95* / 0.43 (0% → 0%) | 1.00 → 0.53 / 0.45 / 0.44* (0% → 0%) |
| snow | 1.82 → 3.26 / 3.20* / 2.73 (0% → 1%) | 1.88 → 2.50 / 2.59 / 2.68* (0% → 0%) | 1.79 → 1.76* / 1.70* / 1.76* (0% → 0%) | 1.70 → 1.81* / 1.74* / 1.76* (0% → 0%) | - |
| memory foam | 2.47 → 3.49 / 3.53* / 3.53* (2% → 1%) | 2.43 → 3.03 / 2.93* / 3.05* (2% → 4%) | 2.39 → 2.41* / 2.36* / 1.53 (1% → 7%) | 2.43 → 2.43* / 2.48* / 2.46* (2% → 2%) | - |
| ice (before the fix) | 1.95 → 2.58 / 2.20 / 2.21* (1% → 0%) | 1.86 → 2.43 / 2.41* / 2.36* (1% → 0%) | 1.84 → 2.35 / 2.31 / 2.36* (0% → 0%) | 1.88 → 1.86* / 1.89* / 1.96* (0% → 0%) | 1.93 → 1.84 / 1.78* / 1.80* (0% → 1%) |
| foam | 3.14 → 3.16 / 3.20* / 3.18* (0% → 0%) | 3.20 → 3.52 / 4.06 / 3.91* (1% → 3%) | 3.15 → 3.09* / 3.05 / 3.25* (2% → 5%) | 3.14 → 3.28* / 3.26* / 3.34* (0% → 0%) | - |

- It is the ground that is learned: with nothing fitted, or from another ground's logs, the policy does not improve.
- The network is needed on mud, and reaches more on memory foam. On snow it is ahead until round 3. On ice (before the fix) the
  friction is enough, and on foam the floor alone does better.
- Most of the gain comes in round 1; later rounds can also lose some (snow, ice).
- The check is only as good as the simulator. It kept worse policies off the robot (mud `raw` 1.61 against 2.53), but
  passed some that were worse too (snow, round 3), and cannot tell that the logs are from the wrong ground.

### Ice with the fix

Newton lifted feet that slide on low-friction ground off it. `oamt.terrain.mujoco_contacts.slippery_shapes_like_physx`
now gives the ice a small friction gain, as on the branch `benchmark-friction`. The realistic case, one run:

| | targets | falls |
|---|---|---|
| start | 1.73 | 50% |
| round 1 | 1.94 | 38% |
| round 2* / 3* (round 1's policy again) | 2.00 / 2.04 | 44% / 38% |

- Round 1 cuts the falls by about a tenth; rounds 2 and 3 found no better policy.
- The learned ground makes this ice far too easy: in Nabla the start policy falls 7% of the time (0.3% after round 1),
  in the arena 50%. The fitted friction is 0.14.

### Grounds it was not designed on

The code as of b1ba1e2 (the method unchanged since), realistic case, one run each.

- **Water** (`oamt.grounds.water`): 3.51 → 3.24 / 3.89 / 3.93* (3% → 0%). A mild test: the start policy already walks
  well there.
- **Deep sand** (`sand.py`): particles (`oamt.grounds.sand`, implicit MPM) 15 cm deep, in a 4 m arena with 3 cm
  voxels (6 m and 2 cm elsewhere), as each env holds ~0.8 million particles. The loop's robot data and its
  evaluations are single episodes, so its own scores are rough; it accepted rounds 1 and 2 and rejected round 3. Scored
  afterwards over 48 episodes (8 batches of 6, the same seeds for both policies):

| | targets | standard error over batches | falls |
|---|---|---|---|
| start | 2.00 | 0.15 | 1 of 48 |
| round 3 | 4.25 | 0.20 | 0 of 48 |

- On sand the adapted policy reaches twice the targets; it does better in each of the 8 batches (by 0.8-3.5).

On `rough-base` (5ced240), one round on mud gave 0.95 → 2.19 (1.6% falls), with the code before its review (4d6ed47).

## Limits

- Simulation only, with one kind of noise, and a delay that does not change. The steering command still comes from the
  exact position.
- The grounds' parameters are never read, but the model was designed on mud, snow, ice and the foams (the point up the
  shank, the soft start). Water and sand, which it was not designed on, have one run each, and sand a smaller arena.
- On the fixed ice the learned ground predicts far fewer falls than the arena has.
- One run for most numbers; on mud, runs differ by up to 0.7 targets.
- The height over the feet assumes flat ground.
- On all grounds but ice, the fitted friction ends at its upper bound (1.35) or close to it.
- The floor has MuJoCo's pyramidal friction cone, the arena's contacts the elliptic one with `impratio` 100: Nabla's
  robots have less grip diagonally.
- The arena's mud pushes on the foot body's centre of mass (`oamt.grounds.base.push`), ~15 cm up the shank, not on the
  foot. The learned ground has a point there for that reason.

## Running

```bash
# Linux, NVIDIA GPU, CUDA 12.9 nvcc; after `uv sync`, NablaEngine from its checkout, without its MuJoCo pin:
uv pip install --no-deps -e path/to/NablaEngine
python experiments/isaac_lotf/adapt.py mud path/to/model_1499.pt runs/mud --num-envs 256
python experiments/isaac_lotf/adapt.py mud path/to/model_1499.pt runs/mud_noisy --readings shifted --height feet
python experiments/isaac_lotf/adapt.py mud path/to/model_1499.pt runs/mud_wrong --logs-from runs/ice   # control
python experiments/isaac_lotf/check.py runs/ice    # does the simulated robot move as the arena's?
python experiments/isaac_lotf/sand.py adapt sand path/to/model_1499.pt runs/sand --num-envs 1 --readings shifted --height feet
python experiments/isaac_lotf/sand.py score runs/sand/model_3.pt sand.json --num-envs 6 --batches 4 --seed 100  # needs the start policy's params/ beside it
```

A round takes about 2 minutes on an RTX 4070 Ti (50-77 s to fit, 55 s to adapt), with the arena's evaluation on top.
