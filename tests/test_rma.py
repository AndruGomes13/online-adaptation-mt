"""Simulator-free RMA checks on a toy vectorized env: the actor uses the latent, and phase 2 recovers it."""

import copy
from pathlib import Path
from typing import cast

import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from tensordict import TensorDict

from oamt.rma.models import RMAActor, RMAStudent

NUM_ENVS, NUM_POLICY_OBS, NUM_FACTORS, NUM_ACTIONS = 64, 10, 3, 4
HISTORY, NUM_HISTORY_OBS = 50, 6
OBS_GROUPS = {
    "actor": ["policy"],
    "critic": ["policy", "env_factors"],
    "env_factors": ["env_factors"],
}
ACTOR_CFG = {
    "class_name": "oamt.rma.models:RMAActor",
    "hidden_dims": [32, 32],
    "activation": "elu",
    "obs_normalization": False,
    "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
    "latent_dim": 8,
    "encoder_hidden_dims": [32, 16],
    "latent_activation": "tanh",
}


class ToyEnv:
    """Hidden per-env factors f; the history is noise with mean f, so phi can recover f (and z) from it."""

    def __init__(self, num_envs: int = NUM_ENVS) -> None:
        self.num_envs, self.num_actions, self.device = num_envs, NUM_ACTIONS, "cpu"
        self.max_episode_length = 20
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.cfg = None
        self.factors = torch.rand(num_envs, NUM_FACTORS) * 2 - 1

    def get_observations(self) -> TensorDict:
        history = 0.1 * torch.randn(self.num_envs, HISTORY, NUM_HISTORY_OBS)
        history[..., :NUM_FACTORS] += self.factors[:, None, :]
        return TensorDict(
            {
                "policy": torch.randn(self.num_envs, NUM_POLICY_OBS),
                "env_factors": self.factors.clone(),
                "history": history,
            },
            batch_size=[self.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
        assert actions.shape == (self.num_envs, NUM_ACTIONS)
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= self.max_episode_length
        self.episode_length_buf[dones] = 0
        self.factors[dones] = torch.rand(int(dones.sum()), NUM_FACTORS) * 2 - 1
        extras = {"time_outs": dones.clone(), "log": {}}
        return self.get_observations(), -actions.square().mean(dim=1), dones.float(), extras


def _phase1_cfg() -> dict[str, object]:
    return {
        "num_steps_per_env": 8,
        "save_interval": 1000,
        "logger": "tensorboard",
        "obs_groups": copy.deepcopy(OBS_GROUPS),
        "actor": copy.deepcopy(ACTOR_CFG),
        "critic": {"class_name": "MLPModel", "hidden_dims": [32, 32], "activation": "elu"},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "learning_rate": 1e-3,
        },
    }


def _phase2_cfg() -> dict[str, object]:
    cfg = _phase1_cfg()
    cast(dict[str, list[str]], cfg["obs_groups"]).update(
        student=["policy"], teacher=["policy"], history=["history"]
    )
    cfg["student"] = {
        "class_name": "oamt.rma.models:RMAStudent",
        "latent_dim": 8,
        "latent_activation": "tanh",
    }
    cfg["teacher"] = cfg.pop("actor")
    cfg.pop("critic")
    cfg["algorithm"] = {
        "class_name": "oamt.rma.adaptation:RMAAdaptation",
        "num_learning_epochs": 2,
        "num_mini_batches": 4,
        "learning_rate": 1e-3,
        "gradient_length": 1,
        "max_grad_norm": 1.0,
    }
    return cfg


def test_actor_uses_the_latent() -> None:
    obs = ToyEnv().get_observations()
    actor = RMAActor(
        obs,
        OBS_GROUPS,
        "actor",
        NUM_ACTIONS,
        hidden_dims=[32, 32],
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
        latent_dim=8,
        encoder_hidden_dims=[32, 16],
    )
    actor.update_normalization(obs)
    torch.testing.assert_close(actor.env_factor_normalizer.mean, obs["env_factors"].mean(dim=0))
    z = actor.encode(obs)
    torch.testing.assert_close(actor(obs), actor(obs, latent=z))
    assert not torch.allclose(actor(obs), actor(obs, latent=torch.zeros_like(z)))
    # the encoder is trained through the actor (PPO surrogate)
    actor(obs, stochastic_output=True)
    actor.output_mean.sum().backward()
    assert actor.encoder[0].weight.grad.abs().sum() > 0


def test_phase2_learns_and_round_trips(tmp_path: Path) -> None:
    torch.manual_seed(0)
    OnPolicyRunner(ToyEnv(), _phase1_cfg(), log_dir=str(tmp_path / "base"), device="cpu").learn(2)
    base_path = tmp_path / "base" / "model_1.pt"
    runner = DistillationRunner(
        ToyEnv(), _phase2_cfg(), log_dir=str(tmp_path / "adapt"), device="cpu"
    )
    runner.load(str(base_path))
    assert runner.current_learning_iteration is None  # a phase-1 checkpoint fills the teacher only
    runner.learn(30)
    student = runner.alg.student.eval()
    assert isinstance(student, RMAStudent)

    # phi recovers z = mu(e) from the history far better than the constant mean prediction
    obs = ToyEnv().get_observations()
    with torch.no_grad():
        z = student.teacher.encode(obs)
        error = (student.estimate(obs) - z).square().mean()
    assert error < 0.1 * z.var(dim=0).mean()

    # phase 2 leaves the base actor untouched
    base = torch.load(base_path, weights_only=False)["actor_state_dict"]
    for name, value in student.teacher.state_dict().items():
        torch.testing.assert_close(base[name], value)

    # a phase-2 checkpoint restores both networks and the deployed controller acts on z_hat
    restored = DistillationRunner(
        ToyEnv(), _phase2_cfg(), log_dir=str(tmp_path / "restored"), device="cpu"
    )
    restored.load(str(tmp_path / "adapt" / "model_29.pt"))
    with torch.no_grad():
        expected = student.teacher(obs, latent=student.estimate(obs))
        torch.testing.assert_close(restored.alg.student.eval()(obs), expected)


def test_exports_script_and_match_the_models() -> None:
    obs = ToyEnv().get_observations()
    cfg = {k: v for k, v in ACTOR_CFG.items() if k != "class_name"}
    actor = RMAActor(obs, OBS_GROUPS, "actor", NUM_ACTIONS, **cfg).eval()
    groups = {**OBS_GROUPS, "student": ["policy"], "teacher": ["policy"], "history": ["history"]}
    student = RMAStudent(obs, groups, "student", NUM_ACTIONS, latent_dim=8).eval()
    student.bind_teacher(actor)
    with torch.no_grad():
        for model, exported, inputs in (
            (actor, actor.as_jit(), (obs["policy"], obs["env_factors"])),
            (student, student.as_jit(), (obs["policy"], obs["history"])),
        ):
            scripted = torch.jit.script(exported)
            torch.testing.assert_close(scripted(*inputs), model(obs))
            assert len(exported.get_dummy_inputs()) == len(exported.input_names)
