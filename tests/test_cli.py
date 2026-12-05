"""The CLIs refuse config overrides that would set an undeclared field."""

import pytest
from isaaclab.utils import configclass

from oamt.cli._rsl_rl import check_overrides


@configclass
class _StripCfg:
    pit_length: float = 2.0


@configclass
class _EnvCfg:
    strip: _StripCfg = _StripCfg()
    params: dict[str, int] = {"a": 1}


def test_check_overrides_refuses_undeclared_fields_only() -> None:
    env = _EnvCfg()
    ok = ["physics=newton_mjwarp", "env.strip.pit_length=3.0", "--env.params.b=2", "agent.seed=1"]
    check_overrides(env, None, ok)
    with pytest.raises(ValueError, match="pit_lenght"):
        check_overrides(env, None, ["env.strip.pit_lenght=3.0"])
    env.strip.pit_lenght = 3.0  # ty: ignore[missing-attribute]  # as Isaac Lab leaves it
    with pytest.raises(ValueError, match="pit_lenght"):
        check_overrides(env, None, ["env.strip.pit_lenght=3.0"])
