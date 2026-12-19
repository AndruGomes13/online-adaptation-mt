from pathlib import Path
p = Path("src/oamt/tasks/__init__.py"); s = p.read_text()
if "Oamt-EpsDR-Rough-AnymalD" not in s:
    s += '''

gym.register(  # CHECK PATCH: eps as a DR-range scale
    id="Oamt-EpsDR-Rough-AnymalD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "default_agent": "rsl_rl",
        "env_cfg_entry_point": "oamt.safe_eps.dr:EpsDRRoughEnvCfg",
        "rsl_rl_cfg_entry_point": "oamt.safe_eps.tasks:EpsPPORunnerCfg",
    },
)
'''
    p.write_text(s)
print("registered")
