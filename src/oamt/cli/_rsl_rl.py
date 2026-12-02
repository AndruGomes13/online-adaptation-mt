"""Runner creation by class name, as Isaac Lab main does; 3.0.0's factory hard-codes the two stock runners."""

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import resolve_callable


def create_rsl_rl_runner(
    env: VecEnv, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None = None
) -> OnPolicyRunner:
    runner = resolve_callable(agent_cfg.class_name)(
        env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device
    )
    assert isinstance(runner, OnPolicyRunner)
    return runner
