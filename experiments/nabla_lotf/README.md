# Learning on the fly through NablaEngine

A feasibility test of [Learning on the Fly](https://arxiv.org/abs/2508.21065) for a legged robot: walk for a few
seconds on an unknown ground, fit the simulator's ground to the log, adapt the policy in it, repeat. ANYmal C in
[NablaEngine](https://github.com/sailab-ai/NablaEngine) (906577d). The "real" robot is a MuJoCo C model that differs
on purpose (`real.py`): elliptic cones, a 1 ms step, weaker servos, joint friction, 3 kg more, its own foam and mud.

## Results (2026-12-16, RTX 5090)

One training seed, 64 walks of 10 s per cell. Falls; the tracking score in parentheses (1 is perfect, 0 after a fall).

| policy | robot data | training | ice | foam | mud |
|---|---|---|---|---|---|
| flat, not adapted | 0 | 0 | 100% (0.05) | 50% (0.58) | 66% (0.48) |
| adapted, ground not fitted | 5 s | 10 s | 100% (0.04) | 39% (0.70) | 45% (0.61) |
| adapted, first-order | 5 s | 10 s | 0% (0.93) | 12% (0.79) | 19% (0.77) |
| adapted, PPO | 5 s | 10 s | 0% (0.94) | 12% (0.88) | 12% (0.88) |
| adapted, first-order, 3 rounds | 15 s | 30 s | 0% (0.96) | 12% (0.70) | 5% (0.80) |
| adapted, PPO, 3 rounds | 15 s | 30 s | 0% (0.96) | 38% (0.68) | 5% (0.93) |
| randomized, not adapted | 0 | 0 | 0% (0.93) | 12% (0.84) | 17% (0.77) |
| randomized, first-order, 3 rounds | 15 s | 30 s | 0% (0.97) | 0% (0.72) | 12% (0.65) |

Ice, one round, by training time (5 s of data; first-order on 1024 worlds, PPO on 4096):

| | 1 s | 2.5 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|
| first-order | 100% (0.06) | 77% (0.27) | 34% (0.64) | 0% (0.93) | 0% (0.95) |
| PPO | 100% (0.09) | 72% (0.29) | 27% (0.69) | 0% (0.94) | 0% (0.96) |

With 10 s of first-order training, 1 s of robot data gives 0% falls (0.86) and 2 s 0% (0.93).

- Foam and mud move by more than 10 points between rounds and reruns. Their fits end on the search bounds: no ground
  of the simulator reproduces them.
- The flat policy falls 7 times in its 5 s of data on ice, once in 1 s.
- The robot's state is read without noise or delay.

## A learned residual instead of a fitted ground

`residual.py`, the ground's parameters never fitted unless stated. `velocity` is the paper's residual: a correction of
every velocity after the step. `contact` takes the place of the friction: a force on each foot from that leg's state,
over a floor with almost none (0.02), fitted through the engine's gradients (8 s per round). PPO, 4096 worlds, one
seed; falls (score) after round 1 (5 s of data, 10 s of policy training) and round 3 (15 s, 30 s).

| simulator | ice, 1 | ice, 3 | foam, 1 | foam, 3 | mud, 1 | mud, 3 |
|---|---|---|---|---|---|---|
| nominal | 100% (0.07) | 92% (0.17) | 25% (0.78) | 50% (0.70) | 41% (0.64) | 38% (0.69) |
| fitted ground | 0% (0.94) | 0% (0.96) | 12% (0.88) | 38% (0.68) | 12% (0.88) | 5% (0.93) |
| `velocity` | 64% (0.35) | 50% (0.46) | 0% (0.89) | 0% (0.82) | 2% (0.83) | 0% (0.91) |
| `velocity`, shuffled targets (control) | 95% (0.14) | 67% (0.34) | 12% (0.84) | 0% (0.85) | 12% (0.86) | 0% (0.92) |
| `velocity`, 30 s of data per round | 67% (0.33) | 22% (0.68) | 12% (0.88) | 0% (0.94) | 12% (0.86) | 0% (0.92) |
| fitted ground + `velocity` | 3% (0.83) | 0% (0.96) | 12% (0.86) | 62% (0.45) | 0% (0.94) | 12% (0.86) |
| **`contact`** | 31% (0.61) | 0% (0.86) | 0% (0.96) | 0% (0.97) | 0% (0.95) | 2% (0.96) |
| `contact` without its network (control) | 42% (0.52) | 0% (0.81) | 80% (0.50) | 75% (0.27) | 55% (0.46) | 75% (0.28) |
| `contact`, data from flat ground (control) | 98% (0.08) | 100% (0.10) | 50% (0.56) | 38% (0.68) | 50% (0.58) | 38% (0.68) |

- `contact` keeps the flat ground at 0% falls too (0.99). On ice its frictionless floor does most of the work.
- The shuffled control does as well as `velocity` on foam and mud: most of that gain is robustness to disturbances.
- `forecast.py`: on ice, 5 s of data leave `velocity` worse than no residual under a policy that can walk there (base
  velocity error after 0.2 s: 0.55 m/s, nominal 0.43, fitted ground 0.13).

## Running

```bash
# Linux, NVIDIA GPU, CUDA 12.8 nvcc on PATH; NablaEngine installed from its checkout with the torch extra
python speed.py
python pretrain.py flat.pt --seconds 180
python pretrain.py wide.pt --seconds 300 --randomize
python evaluate.py flat.pt wide.pt
python adapt.py flat.pt out.json --grounds ice foam mud            # --how ppo, --ground-model nominal, contact, ...
python forecast.py flat.pt runs                                   # runs/ppo-<ground>.pt: policies adapted to each
```

`step(kinematics=True)` gives gradients that change from call to call on ANYmal C, Go2 and Spot (non-finite with the
`xfrc` parameter; the G1 is fine), so `sim.py` computes the feet itself.
