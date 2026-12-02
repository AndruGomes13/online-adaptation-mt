# online-adaptation-mt

Online adaptation of legged-robot policies with learned world models, on Isaac Lab 3 (PhysX and Newton from one task config).

```bash
uv sync                      # Python 3.12, Isaac Lab 3.0.0 (kitless PhysX), rsl_rl 6
uv run pre-commit install
export OMNI_KIT_ACCEPT_EULA=YES
uv run oamt-train --task Isaac-Velocity-Flat-AnymalD --num_envs 4096 --max_iterations 2000 physics=ovphysx
uv run oamt-train --task Isaac-Velocity-Flat-AnymalD physics=newton_mjwarp --video --viz newton_rtx
uv run oamt-play --task Isaac-Velocity-Flat-AnymalD --checkpoint logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
uv run oamt-eval --task Isaac-Velocity-Flat-AnymalD --policies ppo=logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
```
