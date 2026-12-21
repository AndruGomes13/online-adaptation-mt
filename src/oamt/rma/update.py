"""A small update on top of a trained RMA controller, learned with PPO.

`RMAUpdate` is the deployed phase-2 controller (adaptation module phi, then the phase-1 actor's MLP) as one PPO actor:
actions = mlp([obs, gain * phi(history) + offset]) + action_offset. Its `arm` picks what PPO may change; with the gain
at one and both offsets at zero it is the start controller. `UpdatePPO` loads a phase-2 checkpoint into it, keeps a
copy of that start (to pull toward, and to erase the update) and gives a fresh critic time before the first step.
"""

from __future__ import annotations

import copy

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import HiddenState
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn

from oamt.rma.models import AdaptationModule

# arm -> the parameters PPO trains, by prefix of their name
ARMS: dict[str, tuple[str, ...]] = {
    "frozen": (),  # not "none": Hydra reads that override as None
    "latent_offset": ("latent_offset",),
    "latent_affine": ("latent_gain", "latent_offset"),
    "action_bias": (
        "action_offset",
    ),  # the same function class as the bias of the actor's last layer
    "adaptation_module": ("phi.",),
    "full_actor": ("phi.", "mlp.", "distribution."),
}


class RMAUpdate(MLPModel):
    """The RMA student as a PPO actor with an erasable update; reads `actor` (policy obs) and one `history` group."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        arm: str = "frozen",
        latent_dim: int = 8,
        latent_activation: str | None = "tanh",
        activation: str = "elu",
        encoder_hidden_dims: tuple[int, ...]
        | list[int] = (),  # the teacher's; the encoder is not deployed
        **kwargs: object,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}, expected one of {sorted(ARMS)}.")
        if len(obs_groups.get("history", [])) != 1:
            raise ValueError(
                f"Expected one 'history' observation group, got {obs_groups.get('history')}."
            )
        self.latent_dim = latent_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)  # type: ignore[arg-type]
        if self.distribution is None or self.distribution.input_dim != output_dim:
            raise ValueError("RMAUpdate needs a distribution whose mean is the MLP's output.")
        self.arm = arm
        self.history_group = obs_groups["history"][0]
        _, history_length, num_obs = obs[self.history_group].shape
        self.phi = AdaptationModule(
            num_obs, history_length, latent_dim, latent_activation, activation
        )
        self.latent_gain = nn.Parameter(torch.ones(latent_dim))
        self.latent_offset = nn.Parameter(torch.zeros(latent_dim))
        self.action_offset = nn.Parameter(torch.zeros(output_dim))
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(ARMS[arm]) if ARMS[arm] else False)
        self._start: dict[str, torch.Tensor] | None = None

    def trainable(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def load_start(self, checkpoint: dict[str, dict[str, torch.Tensor]]) -> None:
        """Take phi and the actor's MLP from an RMA phase-2 checkpoint, drop any update, and remember that start."""
        teacher = {
            name: value
            for name, value in checkpoint["teacher_state_dict"].items()
            if not name.startswith(("encoder.", "env_factor_normalizer."))
        }
        update = {
            "latent_gain": torch.ones(self.latent_dim),
            "latent_offset": torch.zeros(self.latent_dim),
            "action_offset": torch.zeros_like(self.action_offset),
        }
        self.load_state_dict({**teacher, **checkpoint["student_state_dict"], **update})
        self.mark_start()

    def mark_start(self, state: dict[str, torch.Tensor] | None = None) -> None:
        """Remember `state` (default: the current one) as what `erase` goes back to."""
        state = self.state_dict() if state is None else state
        self._start = {name: value.detach().clone() for name, value in state.items()}

    @property
    def has_start(self) -> bool:
        return self._start is not None

    def start_state(self) -> dict[str, torch.Tensor]:
        if self._start is None:
            raise RuntimeError("No start to go back to: call load_start or mark_start first.")
        return self._start

    def erase(self) -> None:
        """Back to the start controller, whatever the arm changed."""
        self.load_state_dict(self.start_state())

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        latent = self.latent_gain * self.phi(obs[self.history_group]) + self.latent_offset
        return torch.cat([super().get_latent(obs, masks, hidden_state), latent], dim=-1)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
        stochastic_output: bool = False,
    ) -> torch.Tensor:
        mean = self.mlp(self.get_latent(obs, masks, hidden_state)) + self.action_offset
        assert self.distribution is not None
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)

    def update_normalization(self, obs: TensorDict) -> None:
        pass  # the start controller's input statistics stay: the update is the arm's parameters alone

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.latent_dim

    def as_jit(self) -> nn.Module:
        return _TorchRMAUpdate(self)

    def as_onnx(self) -> nn.Module:
        return _TorchRMAUpdate(self)


class _TorchRMAUpdate(nn.Module):
    """Export of `RMAUpdate` taking (policy obs, history), the inputs of the RMA student's export."""

    is_recurrent: bool = False

    def __init__(self, model: RMAUpdate) -> None:
        super().__init__()
        assert model.distribution is not None
        self.phi = copy.deepcopy(model.phi)
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = model.distribution.as_deterministic_output_module()
        self.register_buffer("latent_gain", model.latent_gain.detach().clone())
        self.register_buffer("latent_offset", model.latent_offset.detach().clone())
        self.register_buffer("action_offset", model.action_offset.detach().clone())
        self.input_size = model.obs_dim
        self.history_shape = (model.phi.history_length, model.phi.num_obs)
        self.input_names = ["obs", "history"]
        self.output_names = ["actions"]

    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        latent = self.latent_gain * self.phi(history) + self.latent_offset
        mean = self.mlp(torch.cat([self.obs_normalizer(obs), latent], dim=-1)) + self.action_offset
        return self.deterministic_output(mean)

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.input_size), torch.zeros(1, *self.history_shape)


class _Anchor:
    """The start controller, whose mean actions the policy is pulled toward, in PPO's symmetry slot."""

    use_data_augmentation = False
    use_mirror_loss = True

    def __init__(self, actor: RMAUpdate, weight: float) -> None:
        self.actor = copy.deepcopy(actor).eval().requires_grad_(False)
        self.actor.load_state_dict(actor.start_state())
        self.mirror_loss_coeff = weight

    def augment_batch(self, batch: RolloutStorage.Batch, original_batch_size: int) -> None:
        pass

    def compute_loss(
        self, actor: MLPModel, batch: RolloutStorage.Batch, original_batch_size: int
    ) -> torch.Tensor:
        with torch.no_grad():
            target = self.actor(batch.observations)
        return nn.functional.mse_loss(actor(batch.observations), target)


class UpdatePPO(PPO):
    """PPO on an `RMAUpdate`, started from an RMA phase-2 checkpoint (`--checkpoint`), with a fresh critic.

    Args:
        anchor_weight: Weight of the squared distance between the policy's mean action and the start controller's.
        critic_warmup: Updates in which only the critic learns. A fresh critic's advantages are noise, and the
            first policy steps on them are the largest.
        exploration_std: Standard deviation of the action noise, in place of the start controller's own (which
            the full-actor arm goes on training); it is no part of the deployed controller.
    """

    actor: RMAUpdate

    def __init__(
        self,
        actor: RMAUpdate,
        critic: MLPModel,
        storage: RolloutStorage,
        anchor_weight: float = 0.0,
        critic_warmup: int = 0,
        exploration_std: float | None = None,
        **kwargs: object,
    ) -> None:
        if anchor_weight and kwargs.get("symmetry_cfg") is not None:
            raise ValueError("UpdatePPO's anchor takes the place of the symmetry extension.")
        super().__init__(actor, critic, storage, **kwargs)  # type: ignore[arg-type]
        self.anchor_weight = anchor_weight
        self.critic_warmup = critic_warmup
        self.exploration_std = exploration_std
        self.num_updates = 0

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        actor = self._raw_actor
        if not actor.has_start:
            actor.mark_start()
        if self.anchor_weight and self.symmetry is None:
            self.symmetry = _Anchor(actor, self.anchor_weight)  # ty: ignore[invalid-assignment]
        trainable = actor.trainable()
        warming_up = self.num_updates < self.critic_warmup
        learning_rate = self.learning_rate
        if warming_up:
            for parameter in trainable:
                parameter.requires_grad_(False)
        try:
            loss_dict, stats_dict = super().update()
        finally:
            if warming_up:
                for parameter in trainable:
                    parameter.requires_grad_(True)
                # the adaptive schedule read a policy that could not move
                self.learning_rate = learning_rate
        self.num_updates += 1
        start = actor.start_state()
        moved = sum(
            (parameter.detach() - start[name].to(parameter.device)).square().sum().item()
            for name, parameter in actor.named_parameters()
            if parameter.requires_grad
        )
        stats_dict["Update/distance_from_start"] = moved**0.5
        return loss_dict, stats_dict

    def save(self) -> dict:
        saved = super().save()
        saved["start_state_dict"] = self._raw_actor.start_state()
        saved["num_updates"] = self.num_updates
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        actor = self._raw_actor
        if (
            "student_state_dict" in loaded_dict
        ):  # an RMA phase-2 checkpoint: the start, nothing to resume
            actor.load_start(loaded_dict)
            if self.exploration_std is not None:
                assert actor.distribution is not None
                with torch.no_grad():
                    actor.distribution.std_param.fill_(self.exploration_std)
            self.symmetry = None
            return False
        resumed = super().load(loaded_dict, load_cfg, strict)
        actor.mark_start(loaded_dict["start_state_dict"])
        self.num_updates = loaded_dict.get("num_updates", 0)
        self.symmetry = None
        return resumed
