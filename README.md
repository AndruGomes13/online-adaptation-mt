# online-adaptation-mt

Online adaptation of legged-robot policies with learned world models, on Isaac Lab 3 (PhysX and Newton from one task config).

```bash
uv sync                      # Python 3.12, Isaac Lab 3.0.0 (kitless PhysX), rsl_rl 6
uv run pre-commit install
export OMNI_KIT_ACCEPT_EULA=YES
uv run oamt-train --task Isaac-Velocity-Flat-AnymalD --num_envs 4096 --max_iterations 2000 physics=ovphysx
uv run oamt-train --task Isaac-Velocity-Flat-AnymalD physics=newton_mjwarp --video --viz newton_rtx
uv run oamt-play --task Isaac-Velocity-Flat-AnymalD --checkpoint logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
uv run oamt-eval Isaac-Velocity-Flat-AnymalD ppo=logs/rsl_rl/anymal_d_flat/<run>/model_1999.pt
# RWM: pretrain policy + dynamics ensemble, then fine-tune the policy in imagination (RWM-U: uncertainty penalty < 0)
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-Pretrain --num_envs 4096 --max_iterations 2000 agent.system_dynamics.ensemble_size=5
uv run oamt-train --task Oamt-Velocity-Flat-AnymalD-Finetune --max_iterations 2000 --checkpoint <pretrain>/model_1999.pt agent.system_dynamics.ensemble_size=5 agent.imagination.uncertainty_penalty_weight=-1.0
```
