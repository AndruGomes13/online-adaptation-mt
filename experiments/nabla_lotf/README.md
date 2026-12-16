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

## Running

```bash
# Linux, NVIDIA GPU, CUDA 12.8 nvcc on PATH; NablaEngine installed from its checkout with the torch extra
python speed.py
python pretrain.py flat.pt --seconds 180
python pretrain.py wide.pt --seconds 300 --randomize
python evaluate.py flat.pt wide.pt
python adapt.py flat.pt out.json --grounds ice foam mud            # --how ppo, --ground-model nominal
```

`step(kinematics=True)` gives gradients that change from call to call on ANYmal C, Go2 and Spot (non-finite with the
`xfrc` parameter; the G1 is fine), so `sim.py` computes the feet itself.
