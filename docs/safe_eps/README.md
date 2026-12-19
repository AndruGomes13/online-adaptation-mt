# Safe online adaptation of a robustness budget ε

The handoff's workstreams on this repo's ANYmal-D stack. ε ∈ [0, 1] is a physical budget: the largest external force on the base, ε × 200 N (about 0.4 of the robot's weight).

| file | what |
|---|---|
| `novelty_check.md` | Workstream 0: related work and a verdict per direction |
| `FINDINGS.md` | all results, one section per workstream |
| `ws3_analysis.md` | Workstream 3: which long-run bound survives the rare-event mechanism and probing |
| `hardware_protocol.md` | the handoff's hardware demos: procedure, and the sim scenario that rehearses each |
| `hardware_plan.md` | a hardware validation plan: order, sample sizes, pass criteria, what would overturn each result |

## Code

- `src/oamt/safe_eps/disturbance.py`: the ε command term. It draws ε, runs the push process (shoves of 0.1–0.3 s, gusts of 1–3 s, straight-down loads of 2–6 s, magnitude U(0.5, 1) × level × 200 N, one at a time after exponential gaps with a rate of 0.5/s) and applies the force to the base.
- `src/oamt/safe_eps/tasks.py`: `Oamt-Eps-Rough-AnymalD` (training: the random-friction privileged rough task with ε, Isaac Lab's own pushes off); `-Adversarial-` (pushes at the full level, sideways along the sway); `-FixedFriction-` (trains on Newton too). Evaluation grounds: `Oamt-Eps-Eval-{Flat,Rough,Soft,Slippery,Heavy,Lane}-AnymalD` and `Oamt-Eps-Arena-{Foam,Snow,Mud,Ice}-AnymalD` (Newton).
- `src/oamt/safe_eps/observer.py`, `signals.py`: the momentum observer of the external force, and the margin (tilt and base height above the feet).
- `src/oamt/safe_eps/tuner.py`: the tuners: fixed, conformal (ACI), the rare-event variant (CUSUM split plus floor), probing, binary (GRAM-like), the empirical-Bernstein UCB bandit (Zeng & Dixit-like) and the oracle. It is plain torch, with tests in `tests/test_safe_eps.py` that run on macOS.
- `src/oamt/safe_eps/lane.py`: the regime lane (rigid, soft, slippery, rigid, ramp, plateau).
- `experiments/safe_eps/`: `sweep.py` (ε × level × ground), `cost_eval.py` (power and COT without disturbance), `scenarios.py` (tuners in closed loop, energy logged; `--family` switches between fixed-ε policies), `safety_head.py` (monotone against plain risk head), the `analyze_*.py` scripts and the `run_*.sh` queues.

## Reproduce

```bash
# training: conditioned, and fixed ε at 0, 0.25, 0.5, 0.75, 1 (one seed, 1500 iterations each)
uv run oamt-train --task Oamt-Eps-Rough-AnymalD --num_envs 4096 --seed 42 --run_name cond physics=ovphysx
uv run oamt-train --task Oamt-Eps-Rough-AnymalD --num_envs 4096 --seed 42 --run_name fix050 physics=ovphysx env.commands.eps.eps_range=[0.5,0.5]
# Workstream 1: sweeps (PhysX grounds, then Newton), label=ckpt for conditioned, label=ckpt@eps for fixed
bash experiments/safe_eps/run_sweeps.sh 0 logs/res/sweep physx cond=<cond>.pt fix0=<fix000>.pt@0.0 ...
bash experiments/safe_eps/run_sweeps.sh 1 logs/res/sweep newton cond=<cond>.pt fix0=<fix000>.pt@0.0 ...
# Workstreams 2-4
bash experiments/safe_eps/run_scenarios.sh 0 <cond>.pt <fix100>.pt logs/res/scenarios
# analysis (any machine; matplotlib is not a project dependency)
uv run --no-project --with matplotlib --with numpy python experiments/safe_eps/analyze_sweep.py out flat=flat.csv rough=rough.csv ...
uv run --no-project --with matplotlib --with numpy python experiments/safe_eps/analyze_scenarios.py out logs/res/scenarios/ws2 ...
uv run --no-project --with torch --with numpy python experiments/safe_eps/safety_head.py out rough_states.npz rough.csv
```
