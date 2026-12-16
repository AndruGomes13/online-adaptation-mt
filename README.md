# online-adaptation-mt

Online adaptation of legged-robot policies with learned world models, on Isaac Lab 3 (PhysX and Newton from one task config).

```bash
uv sync                      # Python 3.12, Isaac Lab 3.0.0 (kitless PhysX), rsl_rl 6
uv run pre-commit install
export OMNI_KIT_ACCEPT_EULA=YES
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD --num_envs 4096 --max_iterations 2000
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD physics=newton_mjwarp --video --viz newton_rtx
uv run oamt-play --task Oamt-Velocity-Flat-AnymalD --checkpoint logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
uv run oamt-eval Oamt-Velocity-Flat-AnymalD ppo=logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
# RWM (upstream v2.0): phase 1 PPO with the world model fitted alongside; phase 2 a policy from scratch in imagination
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-WorldModel --num_envs 4096
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-Imagination --checkpoint <phase1>/model_1999.pt
# RWM-U online: both phases with an ensemble (2000 windows per member fit 32 GB), phase 2 with an uncertainty penalty. Evaluate phase-2 policies through any task but Imagination
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-WorldModel --num_envs 4096 agent.algorithm.world_model_cfg.model.ensemble_size=5 agent.algorithm.world_model_cfg.batch_size=2000
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-Imagination --checkpoint <phase1>/model_1999.pt agent.algorithm.world_model_cfg.model.ensemble_size=5 agent.algorithm.world_model_cfg.batch_size=2000 agent.algorithm.uncertainty_penalty_weight=-0.02
# RWM-U offline (as upstream): record one robot under a policy, then train from scratch on the data with that fixed ensemble (also -G1-)
uv run oamt-rwm record Oamt-Velocity-Flat-AnymalD-WorldModel <phase1>/model_1999.pt logs/rwm_data/anymal_d
uv run oamt-rwm offline Oamt-Velocity-Flat-AnymalD-Imagination logs/rwm_data/anymal_d <phase1>/model_1999.pt
# G1 (flat, Newton MuJoCo-Warp as upstream): Oamt-Velocity-Flat-G1 (PPO), -G1-WorldModel and -G1-Imagination as above
uv run oamt-train --task Oamt-Velocity-Flat-G1-WorldModel --num_envs 4096
uv run oamt-train --task Oamt-Velocity-Flat-G1-Imagination --checkpoint <phase1>/model_1999.pt
# RWM and RWM-U on the Mixed terrain, on the benchmark PPO runner (networks, iterations); phase 2 has one real env per terrain column
uv run oamt-train --task Oamt-Bench-Mixed-Rwm-AnymalD --num_envs 4096 physics=ovphysx
uv run oamt-train --task Oamt-Bench-Mixed-Rwm-Imagination-AnymalD --checkpoint <phase1>/model_1499.pt physics=ovphysx
uv run oamt-train --task Oamt-Bench-Mixed-RwmU-AnymalD --num_envs 4096 physics=ovphysx
uv run oamt-train --task Oamt-Bench-Mixed-RwmU-Imagination-AnymalD --checkpoint <phase1>/model_1499.pt physics=ovphysx
# Benchmark grounds: Oamt-Bench-{Flat,Compliant,Compliant-Hard,Compliant-Soft,Rough,Mixed}-AnymalD; eval on one stiffness
uv run oamt-train --task Oamt-Bench-Compliant-AnymalD --num_envs 4096 physics=ovphysx
uv run oamt-eval Oamt-Bench-Compliant-Hard-AnymalD dr=<run>/model_1499.pt --overrides "env.scene.terrain.stiffness=[2500.0]" --overrides "env.scene.terrain.damping=[106.0]"
# Blind on flat ground with Mixed's stiffness and friction variation, no height differences (also -G1), with symmetry
uv run oamt-train --task Oamt-Bench-Flat-Varied-Sym-AnymalD --num_envs 4096 physics=ovphysx
# Strip crossing (no pit, an empty pit or a ground: sand, gravel, snow, ...), the benchmark suite and the material suite
uv run oamt-strip run <run>/model_1499.pt out.json --overrides env.strip.ground=sand --overrides env.strip.pit_depth=0.2
uv run experiments/strip_suite.py <run>/model_1499.pt ppo_flat
uv run experiments/material_suite.py <run>/model_1499.pt ppo_flat
# Mixed benchmark: tiles (PhysX and Newton), material and long strips, course; RMA through its export
uv run experiments/mixed_benchmark.py ppo=<ppo>/model_1499.pt rma=<rma phase 2>/model_999.pt rwm=<rwm phase 2>/model_1499.pt
# One task per material, its material-suite strip: Oamt-Strip-{Gravel,Foam,MemoryFoam,Ice,Water,Snow,Mud}-AnymalD
uv run oamt-eval Oamt-Strip-Snow-AnymalD dev=<run>/model_1499.pt --num-envs 4 --episodes-per-env 1
# All policies in one rollout, 96 envs each (the task's per-env setup must repeat every 96 envs)
uv run oamt-eval Oamt-Strip-Snow-AnymalD a=<run>/model_1499.pt b=<other>/model_1499.pt --num-envs 96 --episodes-per-env 1 --batch
# Long strip, 8 m pit at 1 m/s: entry, steady-state (Crossing/steady_*) and, in oamt-strip run's JSON, the speed error by distance
uv run oamt-eval Oamt-Strip-Long-Water-AnymalD a=<run>/model_1499.pt b=<other>/model_1499.pt --num-envs 4 --episodes-per-env 1
uv run oamt-strip run <run>/model_1499.pt water.json --task Oamt-Strip-Long-Water-AnymalD --speeds 1.0 --repeats 4 --num-envs 4
# Quick sand check (~12 min): 20 s of 2 envs that reset on their own; its falls count falls, veers and blow-ups
uv run oamt-eval Oamt-Strip-AnymalD dev=<run>/model_1499.pt --physics newton_mjwarp --num-envs 2 --episodes-per-env 1 --overrides env.strip.ground=firm_sand --overrides env.strip.pit_depth=0.2 --overrides "env.commands.base_velocity.speeds=[0.5,1.0]" --overrides env.strip.max_time=15
# Course: several grounds in a row, each in its own pit (default foam, memory foam, ice, water, snow and mud; pick with "env.course.grounds=['foam','ice']")
uv run oamt-eval Oamt-Course-AnymalD dev=<run>/model_1499.pt --physics newton_mjwarp --num-envs 4 --episodes-per-env 1
# Arena: a 6 m square of one ground, the robot walking to random points in it in any direction (G1: forward only)
# Oamt-Arena-{Gravel,Foam,MemoryFoam,Ice,Water,Snow,Mud}-{AnymalD,G1}; the ground resets every episode
uv run oamt-eval Oamt-Arena-Snow-AnymalD ppo=<run>/model_1499.pt --num-envs 32 --episodes-per-env 2
# The arena as a place to learn (also -G1; Newton grounds): -WorldModel adds the contact sensor, rewards and world-model groups back;
# record a policy there, one CSV per episode
uv run oamt-rwm record Oamt-Arena-Snow-AnymalD-WorldModel <run>/model_1499.pt logs/rwm_data/arena_snow --num-envs 64 --num-steps 3000
# How well a world model forecasts a dataset (relative error of 1-, 50- and 400-step autoregressive forecasts)
uv run oamt-rwm forecast Oamt-Arena-Snow-AnymalD-WorldModel logs/rwm_data/arena_snow <rwmu phase1>/model_1499.pt
# RWM-U's phase 1 on varied flat ground (also -G1), a start for the adaptation below
uv run oamt-train --task Oamt-Bench-Flat-Varied-RwmU-AnymalD --num_envs 4096 physics=ovphysx
# Adapt an RWM-U phase-1 checkpoint (Mixed or Flat-Varied; the G1: Flat-Varied) to one ground: world model fitted to the arena's steps, policy updated on them
# and in imagination, paying 2000 for a fall and held near the policy it starts from (agent.algorithm.anchor_weight)
uv run oamt-train --task Oamt-Arena-Snow-AnymalD-Adapt --num_envs 16 --checkpoint <rwmu phase1>/model_1499.pt
# Arena paths: from the centre, squares and circles turning left and right, and the square walked facing +x (sideways and
# backward); pure pursuit that stops and turns at the corners. Per run: done/fell/left/stuck, time over nominal,
# cross-track on straights and turns, speed, and the yaw drift on straights (the policy's own turning). Perfect tracking
# takes 1.15 x nominal on average (the square at 1 m/s 1.42, for its corners); only the runs done count in it
uv run oamt-eval Oamt-Arena-Paths-Ice-AnymalD ppo=<run>/model_1499.pt --episodes-per-env 1
# Arena tracking: open-loop command profiles from the centre (turning in place, circles each way at 0.5 and 1 m/s,
# start/stop, backward, sideways); per segment completed the steady speed and yaw-rate errors, and the response
# time to its step (2 s if it never responds, none if the robot is already there, as a stuck one told to stop).
# Both also as -G1, which walks forward only: the paths it faces along and the profiles without backward or sideways
uv run oamt-eval Oamt-Arena-Tracking-Ice-AnymalD ppo=<run>/model_1499.pt --episodes-per-env 1
# RMA on the compliant ground: phase 1 (PPO + env-factor encoder), phase 2 (adaptation module on the frozen actor)
uv run oamt-train --task Oamt-Bench-Compliant-Rma-AnymalD --num_envs 4096 physics=ovphysx
uv run oamt-train --task Oamt-Bench-Compliant-Rma-Adapt-AnymalD --num_envs 4096 --checkpoint <phase1>/model_1499.pt physics=ovphysx
# RMA on the Mixed terrain: the env factors add a height patch, the critic a height scan
uv run oamt-train --task Oamt-Bench-Mixed-Rma-AnymalD --num_envs 4096 physics=ovphysx
uv run oamt-train --task Oamt-Bench-Mixed-Rma-Adapt-AnymalD --num_envs 4096 --checkpoint <phase1>/model_1499.pt physics=ovphysx
# G1 on Mixed (Isaac Lab's G1 rough task, blind, on PhysX): PPO and RMA, 5000 iterations as Isaac Lab trains the G1
uv run oamt-train --task Oamt-Bench-Mixed-G1 --num_envs 4096
uv run oamt-train --task Oamt-Bench-Mixed-Rma-G1 --num_envs 4096
uv run oamt-train --task Oamt-Bench-Mixed-Rma-Adapt-G1 --num_envs 4096 --checkpoint <phase1>/model_4999.pt
# G1 evals: every -AnymalD tiles, strip and course task also exists as -G1 (the soil carves under its flat soles)
uv run experiments/mixed_benchmark.py ppo=<ppo>/model_4999.pt rma=<rma phase 2>/model_999.pt --robot G1
# Evaluate RMA through a TorchScript export: phase 2 reads only policy and history, so it also runs on the strips and course
uv run oamt-eval export <phase2>/model_999.pt  # writes <phase2>/exported/model_999.pt
uv run oamt-eval Oamt-Strip-Ice-AnymalD rma=<phase2>/exported/model_999.pt ppo=<ppo>/model_1499.pt --num-envs 4 --episodes-per-env 1
# Render a policy as a path-traced mp4, the camera following robot 0
uv run oamt-render Oamt-Strip-Long-Mud-AnymalD <phase2>/exported/model_999.pt logs/renders/long_mud.mp4
uv run oamt-render Oamt-Bench-Mixed-Tiles-AnymalD <ppo>/model_1499.pt logs/renders/tiles.mp4 --num-envs 800 --physics ovphysx --eye -4 -5 3.5
# Perceptive G1 on Mixed: the policy also reads a 187-point height map (`perception` group) that sees the soil's carved
# surface on the strips and course; oamt-render draws it (cubes + top-down inset), --no-perception-noise without noise
uv run oamt-train --task Oamt-Bench-Mixed-Perceptive-G1 --num_envs 4096
uv run oamt-render Oamt-Strip-Snow-G1 <perceptive>/model_4999.pt logs/renders/snow_perception.mp4 --no-perception-noise
# 3D-RFT sand on PhysX: calibrate against Newton MPM sand (record on Newton, fit the replay)
uv run oamt-calibrate record logs/sand/newton_mu0.6.json --friction 0.6
uv run oamt-calibrate fit assets/sand/newton_g1_mu0.6.json
# Mixed tiles: fall rate and tracking error per terrain type, stiffness and friction; under each backend, the sim-to-sim check.
# "slippery mu=0.60" is a control: the eval robot's friction is 0.6 too, so it matches "not slippery".
uv run oamt-eval Oamt-Bench-Mixed-Tiles-AnymalD ppo=<run>/model_1499.pt --episodes-per-env 1 --physics ovphysx --output logs/tiles/ovphysx.json
uv run oamt-eval Oamt-Bench-Mixed-Tiles-AnymalD ppo=<run>/model_1499.pt --episodes-per-env 1 --physics newton_mjwarp --output logs/tiles/newton.json
```
