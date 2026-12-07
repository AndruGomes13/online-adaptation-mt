"""The CLIs refuse config overrides that would set an undeclared field."""

from dataclasses import MISSING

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
    env, agent = _EnvCfg(), _StripCfg()
    ok = [
        "physics=newton_mjwarp",
        "env.strip.pit_length=3.0",
        "env.params.b=2",
        "agent.pit_length=1.0",
        "+env.x=1",
    ]
    check_overrides(env, agent, ok)
    for bad in ("env.strip.pit_lenght=3.0", "agent.pit_lenght=1.0"):
        with pytest.raises(ValueError, match="pit_lenght"):
            check_overrides(env, agent, [bad])
    env.strip = None  # ty: ignore[invalid-assignment]  # a later override replaced it
    check_overrides(env, agent, ["env.strip.pit_length=3.0", "env.strip=null"])
    env.strip = MISSING  # ty: ignore[invalid-assignment]  # as a config leaves an unset field
    with pytest.raises(ValueError, match="unset config"):
        check_overrides(env, agent, ["env.strip.pit_length=3.0"])
