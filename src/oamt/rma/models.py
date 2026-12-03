"""Rapid Motor Adaptation (Kumar et al., RSS 2021) on rsl_rl 6 models.

Observation sets: `actor` (policy obs), `env_factors` (privileged e_t, the encoder input) and, in phase 2,
`history` (one group of shape (num_envs, time, features), oldest step first, the adaptation module input).
Upstream: robotic_world_model `rsl_rl_rwm/rsl_rl/modules/rma.py` (master, #7).
"""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict
from torch import nn


class RMAActor(MLPModel):
    """Phase 1 actor: the MLP gets [policy obs, z] with the extrinsics z = mu(env_factors).

    `forward(..., latent=z_hat)` replaces mu(e), which is how the phase-2 student drives it.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        latent_dim: int = 8,
        encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        latent_activation: str | None = "tanh",
        activation: str = "elu",
        **kwargs: object,
    ) -> None:
        self.latent_dim = latent_dim
        self.env_factor_groups = obs_groups["env_factors"]
        num_env_factors = sum(obs[group].shape[-1] for group in self.env_factor_groups)
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)  # type: ignore[arg-type]
        self.latent_activation = latent_activation
        self.num_env_factors = num_env_factors
        self.env_factor_normalizer: EmpiricalNormalization | nn.Identity = (
            EmpiricalNormalization(num_env_factors) if self.obs_normalization else nn.Identity()
        )
        self.encoder = MLP(
            num_env_factors, latent_dim, encoder_hidden_dims, activation, latent_activation
        )
        self._latent: torch.Tensor | None = None

    def encode(self, obs: TensorDict) -> torch.Tensor:
        """The extrinsics z = mu(e)."""
        env_factors = torch.cat([obs[group] for group in self.env_factor_groups], dim=-1)
        return self.encoder(self.env_factor_normalizer(env_factors))

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._latent = latent
        try:
            return super().forward(obs, masks, hidden_state, stochastic_output)
        finally:
            self._latent = None

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        policy_obs = super().get_latent(obs, masks, hidden_state)
        return torch.cat(
            [policy_obs, self.encode(obs) if self._latent is None else self._latent], dim=-1
        )

    def update_normalization(self, obs: TensorDict) -> None:
        super().update_normalization(obs)
        if isinstance(self.env_factor_normalizer, EmpiricalNormalization):
            self.env_factor_normalizer.update(
                torch.cat([obs[g] for g in self.env_factor_groups], dim=-1)
            )

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.latent_dim

    def as_jit(self) -> nn.Module:
        return _TorchRMAActor(self)

    def as_onnx(self) -> nn.Module:
        return _TorchRMAActor(self)


class _TorchRMAActor(nn.Module):
    """Export of `RMAActor` taking (policy obs, env factors), scriptable like rsl_rl's own exports."""

    is_recurrent: bool = False

    def __init__(self, model: RMAActor) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.env_factor_normalizer = copy.deepcopy(model.env_factor_normalizer)
        self.encoder = copy.deepcopy(model.encoder)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output: nn.Module = (
            model.distribution.as_deterministic_output_module()
            if model.distribution is not None
            else nn.Identity()
        )
        self.input_size = model.obs_dim
        self.num_env_factors = model.num_env_factors
        self.input_names = ["obs", "env_factors"]
        self.output_names = ["actions"]

    def forward(self, obs: torch.Tensor, env_factors: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(self.env_factor_normalizer(env_factors))
        return self.deterministic_output(
            self.mlp(torch.cat([self.obs_normalizer(obs), latent], dim=-1))
        )

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.input_size), torch.zeros(1, self.num_env_factors)


class AdaptationModule(nn.Module):
    """phi: history -> z_hat. Paper architecture (Sec. IV-B) plus running input normalization; needs >= 40 steps."""

    def __init__(
        self,
        num_obs: int,
        history_length: int,
        latent_dim: int,
        latent_activation: str | None = "tanh",
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.num_obs = num_obs
        self.history_length = history_length
        self.obs_normalizer = EmpiricalNormalization(num_obs)
        self.embed = MLP(num_obs, 32, [32], activation, last_activation=activation)
        self.conv = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=8, stride=4),
            resolve_nn_activation(activation),
            nn.Conv1d(32, 32, kernel_size=5, stride=1),
            resolve_nn_activation(activation),
            nn.Conv1d(32, 32, kernel_size=5, stride=1),
            resolve_nn_activation(activation),
            nn.Flatten(),
        )
        with torch.no_grad():
            num_features = self.conv(torch.zeros(1, 32, history_length)).shape[-1]
        head: list[nn.Module] = [nn.Linear(num_features, latent_dim)]
        if latent_activation is not None:
            head.append(resolve_nn_activation(latent_activation))
        self.head = nn.Sequential(*head)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        x = self.embed(self.obs_normalizer(history))  # (N, time, 32)
        return self.head(self.conv(x.transpose(1, 2)))

    def update_normalization(self, history: torch.Tensor) -> None:
        self.obs_normalizer.update(history.reshape(-1, self.num_obs))


class RMAStudent(nn.Module):
    """Phase 2 student: the adaptation module, acting through the frozen phase-1 actor with z_hat = phi(history).

    The actor is the algorithm's teacher, bound by `RMAAdaptation` and not owned here, so the student's parameters
    and checkpoint hold phi alone.
    """

    is_recurrent: bool = False
    distribution: None = None
    teacher: RMAActor

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        latent_dim: int = 8,
        latent_activation: str | None = "tanh",
        activation: str = "elu",
        **kwargs: object,
    ) -> None:
        super().__init__()
        if len(obs_groups.get("history", [])) != 1:
            raise ValueError(
                f"Expected one 'history' observation group, got {obs_groups.get('history')}."
            )
        self.history_group = obs_groups["history"][0]
        _, history_length, num_obs = obs[self.history_group].shape
        self.latent_dim, self.latent_activation = latent_dim, latent_activation
        self.phi = AdaptationModule(
            num_obs, history_length, latent_dim, latent_activation, activation
        )

    def bind_teacher(self, teacher: RMAActor) -> None:
        if (teacher.latent_dim, teacher.latent_activation) != (
            self.latent_dim,
            self.latent_activation,
        ):
            raise ValueError("The adaptation module's latent must match the phase-1 actor's.")
        object.__setattr__(self, "teacher", teacher)  # plain attribute, not a registered submodule

    def to(self, device: str | torch.device) -> RMAStudent:
        if hasattr(self, "teacher"):  # the bound actor moves with the student
            self.teacher.to(device)
        super().to(device)
        return self

    def estimate(self, obs: TensorDict) -> torch.Tensor:
        """z_hat = phi(history)."""
        return self.phi(obs[self.history_group])

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        return self.teacher(obs, latent=self.estimate(obs))

    def update_normalization(self, obs: TensorDict) -> None:
        self.phi.update_normalization(obs[self.history_group])

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        pass

    def get_hidden_state(self) -> HiddenState:
        return None

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        pass

    def as_jit(self) -> nn.Module:
        return _TorchRMAStudent(self)

    def as_onnx(self) -> nn.Module:
        return _TorchRMAStudent(self)


class _TorchRMAStudent(nn.Module):
    """Export of `RMAStudent` taking (policy obs, history): phi, then the frozen actor's MLP."""

    is_recurrent: bool = False

    def __init__(self, model: RMAStudent) -> None:
        super().__init__()
        actor = _TorchRMAActor(model.teacher)
        self.phi = copy.deepcopy(model.phi)
        self.obs_normalizer = actor.obs_normalizer
        self.mlp = actor.mlp
        self.deterministic_output = actor.deterministic_output
        self.input_size = actor.input_size
        self.history_shape = (model.phi.history_length, model.phi.num_obs)
        self.input_names = ["obs", "history"]
        self.output_names = ["actions"]

    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        latent = self.phi(history)
        return self.deterministic_output(
            self.mlp(torch.cat([self.obs_normalizer(obs), latent], dim=-1))
        )

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.input_size), torch.zeros(1, *self.history_shape)
