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
- `adapt.py`: the loop. The robot gets an adapted policy only if the learned simulator predicts more targets and no
  more than 2 points more falls; it needs no extra robot data.

## Results (2026-12-16)

Before the fixes of a code review (see Limits); to be rerun.

Targets reached per 20 s episode in the arena, start policy → after rounds 1 / 2 / 3; falls after round 3 in
parentheses. 256 episodes, one seed. The standard error is 0.03-0.08; the same policy evaluated again moved by up to
0.16. `*`: the check rejected the new policy, so the one before is evaluated again.

| ground | learned ground | another ground's logs | fitted friction only† | nothing fitted† |
|---|---|---|---|---|
| ice | 1.91 → 2.52 / 2.29 / 2.34* (0%) | 1.94 → 1.91 / 1.67 / 1.61* (7%) | 1.91 → 2.42 / 2.46 / 2.61 (0%) | 1.87 → 1.98 / 1.90 / 1.84 (9%) |
| mud | 0.94 → 1.75 / 2.45 / 2.44* (3%) | 0.94 → 0.41 / 0.38 / 0.35* (1%) | 0.97 → 0.66 / 0.32 / 0.52 (11%) | 0.96 → 0.52 / 0.47 / 0.61 (2%) |
| snow | 1.70 → 3.38 / 3.50* / 3.54* (1%) | 1.86 → 1.02 / 0.96* / 0.97 (0%) | 1.85 → 0.80 / 0.69 / 0.80 (2%) | 1.80 → 0.84 / 0.61 / 0.81 (3%) |
| memory foam | 2.41 → 3.55 / 3.75 / 3.70* (0%) | - | 2.42 → 1.67 / 1.38 / 0.91 (31%) | 2.42 → 1.65 / 0.94 / 1.12 (19%) |
| foam | 3.21 → 3.08 / 3.66 / 3.51* (2%) | - | - | - |

† from 24fe087, without the check.

- The learned ground improves the start policy on all five grounds, foam only slightly. Round 3 adds nothing.
- It is the ground that is learned: with another ground's logs, the same method makes the policy worse.
- On ice, fitting the friction alone is at least as good. On mud, snow and memory foam it makes the policy worse.
- The check rejected two snow policies that were worse in the arena (2.95 and 2.80 against ~3.5); its other rejections
  made little difference, and it let one worse ice policy through (round 2). It cannot tell that the logs are from the
  wrong ground: there the simulator is wrong, and so is its judgement.
- On `rough-base` (5ced240), one round on mud gives 0.95 → 2.19 (1.6% falls).

**Without the soft start and the check** (24fe087), the learned ground did much worse on everything but ice:

| ground | learned ground, hard start only |
|---|---|
| ice | 1.96 → 2.43 / 2.65 / 2.65 (1%) |
| mud | 1.02 → 1.18 / 1.05 / 1.45 (1%) |
| snow | 1.73 → 1.60 / 1.37 / 1.60 (0%) |
| memory foam | 2.45 → 2.71 / 1.05 / 1.79 (5%) |
| foam | 3.09 → 0.23 / 0.24 / 0.25 (7%) |

Two runs that differ in the log recorded can differ a lot: that version gave 1.60 on snow here and 2.56 in an earlier
run of 128 episodes; round 1 on mud gave 1.45, 1.75 and 2.19 in three runs of the present one.

## Noisy, late readings

`--readings raw` and `cleaned` (`sensors.py`): the policy and the log get the noise of Isaac Lab's training, slow
errors of the velocity (0.05 m/s), tilt (0.01 rad) and height (1 cm), all 20 ms late. The motor network's memory, which
no sensor reads, is run again on the joints' readings. `raw` takes the readings as they are. `cleaned` smooths the log,
finds the delay as the one the simulator follows best, and trains the policy with that delay and those errors.

Targets per episode, start → rounds 1 / 2 / 3, and falls, start → round 3; as above, one seed:

| ground | exact log, no delay | raw | cleaned |
|---|---|---|---|
| ice | 1.91 → 2.52 / 2.29 / 2.34* (0% → 0%) | 1.39 → 1.80 / 1.86 / 1.95 (1% → 8%) | 1.40 → 1.86 / 1.88 / 1.64 (2% → 0%) |
| mud | 0.94 → 1.75 / 2.45 / 2.44* (0% → 3%) | 1.07 → 1.84 / 2.22 / 2.38 (1% → 5%) | 1.21 → 1.14 / 1.05* / 1.39 (0% → 2%) |
| snow | 1.70 → 3.38 / 3.50* / 3.54* (0% → 1%) | 1.99 → 3.22 / 3.15 / 3.09 (0% → 11%) | 2.00 → 2.33 / 2.36* / 2.51 (2% → 1%) |
| memory foam | 2.41 → 3.55 / 3.75 / 3.70* (2% → 0%) | 2.32 → 2.75 / 3.16 / 3.44 (9% → 12%) | 2.42 → 2.64 / 2.77 / 2.65* (9% → 7%) |
| foam | 3.21 → 3.08 / 3.66 / 3.51* (0% → 2%) | 3.12 → 3.79 / 3.71 / 3.58* (7% → 27%) | 3.04 → 3.29 / 3.58 / 3.55* (7% → 3%) |

- Adaptation still helps: more targets than the start policy on every ground, both ways. Cleaned gains little on mud.
- `raw` gains more targets but falls more, up to 27% on foam. `cleaned` keeps falls at or below the start policy's,
  within noise, and gains less. Neither is as good as an exact log without delay, except for targets on foam.
- `raw`'s simulator does not see those falls coming (it predicts 0-1%), so the check lets them through.
- The delay was found in all 15 rounds. Against the true state on ice, the smoothed log has a third of the tilt error
  (0.014 rad, readings 0.039), but twice the joint speed error (1.8 rad/s, readings 0.9): it blurs the foot impacts. `cleaned` changes the log and the training at once, so which of them costs targets is open.
- The delay costs the start policy more than the noise: on ice 1.90 targets with the noise alone, 1.50 at 20 ms, 1.17 at
  40 ms (11% falls).

## Limits

- The tables are from before a code review. Since then: the check compares the same 2048 simulated episodes and wants a
  gain of 2 standard errors (it was 512, others, any gain); a rejected policy's optimizer state is dropped too; the
  stepping reward works on a fitted floor above 2 mm (six of the noisy rounds were trained without it); robots that
  leave the arena are counted, and end the episode in Nabla too.
- The floor has MuJoCo's pyramidal friction cone, the arena's contacts the elliptic one with `impratio` 100: Nabla's
  robots have less grip diagonally.
- The grounds' parameters are never read, but the model was designed on these grounds (the point up the shank, the soft
  start). A ground it was not designed on is still to be tried.

- Simulation only. Height is read from the undisturbed ground to ~1 cm; a real robot may not know how deep it stands.
- One seed, and a large spread between runs (above).
- The arena's mud pushes on the foot body's centre of mass (`oamt.grounds.base.push`), ~15 cm up the shank, not on the
  foot. The learned ground has a point there for that reason.

## Running

```bash
# Linux, NVIDIA GPU, CUDA 12.9 nvcc; after `uv sync`, NablaEngine from its checkout, without its MuJoCo pin:
uv pip install --no-deps -e path/to/NablaEngine
python experiments/isaac_lotf/adapt.py mud path/to/model_1499.pt runs/mud --num-envs 256
python experiments/isaac_lotf/adapt.py mud path/to/model_1499.pt runs/mud_wrong --logs-from runs/ice   # control
python experiments/isaac_lotf/check.py runs/ice    # does the simulated robot move as the arena's?
```

A round takes about 2 minutes on an RTX 4070 Ti (50-77 s to fit, 55 s to adapt), with the arena's evaluation on top.
