"""MBPO-PPO on rsl_rl 6: upstream rsl_rl_rwm `algorithms/mbpo_ppo.py` (18eebcd) at the rsl_rl 6 boundary.

What changed against upstream is listed in `oamt/rwm/UPSTREAM.md`.
"""

from __future__ import annotations

from collections.abc import Generator

import torch
import torch.nn as nn
import torch.optim as optim
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_class, resolve_obs_groups
from tensordict import TensorDict

from oamt.rwm.modules import SystemDynamicsEnsemble
from oamt.rwm.storage import ReplayBuffer


class _CombinedStorage:
    """Real and imagination rollouts served as one storage, so `PPO.update()` runs unchanged on both."""

    def __init__(self, real: RolloutStorage, imagination: RolloutStorage) -> None:
        self.real = real
        self.imagination = imagination
        self.observations = real.observations  # normalizer statistics come from real data only

    def mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch]:
        real_generator = self.real.mini_batch_generator(num_mini_batches, num_epochs)
        imagination_generator = self.imagination.mini_batch_generator(num_mini_batches, num_epochs)
        for real_batch, imagination_batch in zip(
            real_generator, imagination_generator, strict=True
        ):
            yield RolloutStorage.Batch(
                observations=TensorDict(
                    {
                        k: torch.cat(
                            [real_batch.observations[k], imagination_batch.observations[k]]
                        )
                        for k in imagination_batch.observations.keys()
                    },
                    batch_size=[
                        real_batch.observations.batch_size[0]
                        + imagination_batch.observations.batch_size[0]
                    ],
                    device=real_batch.observations.device,
                ),
                actions=torch.cat([real_batch.actions, imagination_batch.actions]),
                values=torch.cat([real_batch.values, imagination_batch.values]),
                advantages=torch.cat([real_batch.advantages, imagination_batch.advantages]),
                returns=torch.cat([real_batch.returns, imagination_batch.returns]),
                old_actions_log_prob=torch.cat(
                    [real_batch.old_actions_log_prob, imagination_batch.old_actions_log_prob]
                ),
                old_distribution_params=tuple(
                    torch.cat([r, i])
                    for r, i in zip(
                        real_batch.old_distribution_params,
                        imagination_batch.old_distribution_params,
                        strict=True,
                    )
                ),
            )

    def recurrent_mini_batch_generator(
        self, num_mini_batches: int, num_epochs: int = 8
    ) -> Generator[RolloutStorage.Batch]:
        raise NotImplementedError("Imagination training supports feedforward policies only.")

    def clear(self) -> None:
        self.real.clear()
        self.imagination.clear()


class MBPOPPO(PPO):
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    system_dynamics: SystemDynamicsEnsemble
    """The system dynamics ensemble module."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        imagination_storage,
        system_dynamics,
        state_normalizer,
        action_normalizer,
        # System dynamics parameters
        system_dynamics_learning_rate=1e-3,
        system_dynamics_weight_decay=0.0,
        system_dynamics_forecast_horizon=1,
        system_dynamics_loss_weights={
            "state": 1.0,
            "sequence": 1.0,
            "bound": 1.0,
            "kl": 1.0,
            "extension": 1.0,
            "contact": 1.0,
            "termination": 1.0,
        },
        system_dynamics_num_mini_batches=10,
        system_dynamics_mini_batch_size=1000,
        system_dynamics_replay_buffer_size=10000,
        system_dynamics_num_eval_trajectories=10,
        system_dynamics_len_eval_trajectory=400,
        system_dynamics_eval_traj_noise_scale=[0.1, 0.2, 0.4, 0.5, 0.8],
        load_system_dynamics=False,
        system_dynamics_load_path=None,
        **ppo_kwargs,
    ):
        super().__init__(actor, critic, storage, **ppo_kwargs)

        self.system_dynamics_learning_rate = system_dynamics_learning_rate
        self.system_dynamics_weight_decay = system_dynamics_weight_decay
        self.imagination_storage = imagination_storage
        # System dynamics components
        self.system_dynamics = system_dynamics
        self.system_dynamics.to(self.device)
        self.system_replay_buffer = ReplayBuffer(
            [
                system_dynamics.state_dim,
                system_dynamics.action_dim,
                system_dynamics.extension_dim,
                system_dynamics.contact_dim,
                system_dynamics.termination_dim,
            ],
            system_dynamics_replay_buffer_size,
            self.device,
        )
        self.system_dynamics_optimizer = optim.Adam(
            self.system_dynamics.parameters(),
            lr=system_dynamics_learning_rate,
            weight_decay=system_dynamics_weight_decay,
        )

        # System dynamics parameters
        self.system_dynamics_forecast_horizon = system_dynamics_forecast_horizon
        self.system_dynamics_loss_weights = system_dynamics_loss_weights
        self.system_dynamics_num_mini_batches = system_dynamics_num_mini_batches
        self.system_dynamics_mini_batch_size = system_dynamics_mini_batch_size
        self.system_dynamics_num_eval_trajectories = system_dynamics_num_eval_trajectories
        self.system_dynamics_len_eval_trajectory = system_dynamics_len_eval_trajectory
        self.system_dynamics_eval_traj_noise_scale = system_dynamics_eval_traj_noise_scale
        self.load_system_dynamics = load_system_dynamics
        self.system_dynamics_load_path = system_dynamics_load_path

        self.state_normalizer = state_normalizer
        self.action_normalizer = action_normalizer

    def process_env_step(self, obs, rewards, dones, extras, imagination=False):
        step_dict = {"Training/mean_reward": rewards}
        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards
            step_dict["Training/mean_reward"] = rewards + self.intrinsic_rewards
            step_dict["Rnd/mean_extrinsic_reward"] = rewards
            step_dict["Rnd/mean_intrinsic_reward"] = self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # record the transition
        if imagination:
            self.imagination_storage.add_transition(self.transition)
        else:
            self.storage.add_transition(self.transition)
        self.transition.clear()
        self.actor.reset(dones)
        self.critic.reset(dones)
        return step_dict

    def fill_history_buffer(self, obs):
        system_state = obs["system_state"]
        system_action = obs["system_action"]
        system_extension = obs.get("system_extension")
        system_contact = obs.get("system_contact")
        system_termination = obs.get("system_termination")
        system_state = self.state_normalizer(system_state)
        system_action = self.action_normalizer(system_action)

        self.system_replay_buffer.insert(
            [
                system_state.unsqueeze(1),
                system_action.unsqueeze(1),
                system_extension.unsqueeze(1) if system_extension is not None else None,
                system_contact.unsqueeze(1) if system_contact is not None else None,
                system_termination.unsqueeze(1) if system_termination is not None else None,
            ]
        )

    def compute_returns(self, obs, imagination=False):
        if not imagination:
            return super().compute_returns(obs)
        # PPO.compute_returns reads self.storage; point it at the imagination rollout for the call
        self.storage, real_storage = self.imagination_storage, self.storage
        try:
            super().compute_returns(obs)
        finally:
            self.storage = real_storage

    def update_system_dynamics(self):
        mean_system_state_loss = 0
        mean_system_sequence_loss = 0
        mean_system_bound_loss = 0
        mean_system_kl_loss = 0
        mean_system_extension_loss = 0
        mean_system_contact_loss = 0
        mean_system_termination_loss = 0
        system_generator = self.system_replay_buffer.mini_batch_generator(
            self.system_dynamics.history_horizon + self.system_dynamics_forecast_horizon,
            self.system_dynamics_num_mini_batches,
            self.system_dynamics_mini_batch_size,
        )
        for (
            system_state_batch,
            system_action_batch,
            system_extension_batch,
            system_contact_batch,
            system_termination_batch,
        ) in system_generator:
            self.system_dynamics.reset()
            (
                state_loss,
                sequence_loss,
                bound_loss,
                kl_loss,
                extension_loss,
                contact_loss,
                termination_loss,
            ) = self.system_dynamics.compute_loss(
                system_state_batch,
                system_action_batch,
                system_extension_batch,
                system_contact_batch,
                system_termination_batch,
                bootstrap=True,
            )
            loss = (
                self.system_dynamics_loss_weights["state"] * state_loss
                + self.system_dynamics_loss_weights["sequence"] * sequence_loss
                + self.system_dynamics_loss_weights["bound"] * bound_loss
                + self.system_dynamics_loss_weights["kl"] * kl_loss
                + self.system_dynamics_loss_weights["extension"] * extension_loss
                + self.system_dynamics_loss_weights["contact"] * contact_loss
                + self.system_dynamics_loss_weights["termination"] * termination_loss
            )
            self.system_dynamics_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.system_dynamics.parameters(), self.max_grad_norm)
            self.system_dynamics_optimizer.step()
            mean_system_state_loss += state_loss.item()
            mean_system_sequence_loss += sequence_loss.item()
            mean_system_bound_loss += bound_loss.item()
            mean_system_kl_loss += kl_loss.item()
            mean_system_extension_loss += extension_loss.item()
            mean_system_contact_loss += contact_loss.item()
            mean_system_termination_loss += termination_loss.item()

        system_dynamics_num_updates = self.system_dynamics_num_mini_batches
        mean_system_state_loss /= system_dynamics_num_updates
        mean_system_sequence_loss /= system_dynamics_num_updates
        mean_system_bound_loss /= system_dynamics_num_updates
        mean_system_kl_loss /= system_dynamics_num_updates
        mean_system_extension_loss /= system_dynamics_num_updates
        mean_system_contact_loss /= system_dynamics_num_updates
        mean_system_termination_loss /= system_dynamics_num_updates
        return (
            mean_system_state_loss,
            mean_system_sequence_loss,
            mean_system_bound_loss,
            mean_system_kl_loss,
            mean_system_extension_loss,
            mean_system_contact_loss,
            mean_system_termination_loss,
        )

    def evaluate_system_dynamics(self):
        system_generator = self.system_replay_buffer.mini_batch_generator(
            self.system_dynamics_len_eval_trajectory,
            1,
            self.system_dynamics_num_eval_trajectories,
        )
        state_traj, action_traj, extension_traj, contact_traj, termination_traj = next(
            system_generator
        )
        (
            state_traj_pred,
            _,
            _,
            action_traj_pred,
            extension_traj_pred,
            contact_traj_pred,
            termination_traj_pred,
        ) = self.system_dynamics_autoregressive_prediction(
            state_traj, action_traj, extension_traj, contact_traj, termination_traj
        )
        traj_autoregressive_error = (
            (
                (
                    state_traj_pred[:, self.system_dynamics.history_horizon :]
                    - state_traj[:, self.system_dynamics.history_horizon :]
                )
                .abs()
                .sum(dim=-1)
                / state_traj[:, self.system_dynamics.history_horizon :].abs().sum(dim=-1)
            )
            .mean()
            .item()
        )
        traj_autoregressive_error_noised_dict = {}
        for noise_scale in self.system_dynamics_eval_traj_noise_scale:
            state_traj_noised = state_traj + torch.randn_like(state_traj) * noise_scale
            action_traj_noised = action_traj + torch.randn_like(action_traj) * noise_scale
            state_traj_pred_noised, _, _, _, _, _, _ = (
                self.system_dynamics_autoregressive_prediction(
                    state_traj_noised,
                    action_traj_noised,
                    extension_traj,
                    contact_traj,
                    termination_traj,
                )
            )
            traj_autoregressive_error_noised = (
                (
                    (
                        state_traj_pred_noised[:, self.system_dynamics.history_horizon :]
                        - state_traj_noised[:, self.system_dynamics.history_horizon :]
                    )
                    .abs()
                    .sum(dim=-1)
                    / state_traj_noised[:, self.system_dynamics.history_horizon :].abs().sum(dim=-1)
                )
                .mean()
                .item()
            )
            traj_autoregressive_error_noised_dict[noise_scale] = traj_autoregressive_error_noised

        return (
            state_traj,
            action_traj,
            extension_traj,
            contact_traj,
            termination_traj,
            state_traj_pred,
            action_traj_pred,
            extension_traj_pred,
            contact_traj_pred,
            termination_traj_pred,
            traj_autoregressive_error,
            traj_autoregressive_error_noised_dict,
        )

    def system_dynamics_autoregressive_prediction(
        self, state_traj, action_traj, extension_traj, contact_traj, termination_traj
    ):
        state_traj_pred = torch.zeros_like(state_traj, device=self.device)
        aleatoric_uncertainty_traj_pred = torch.zeros(
            state_traj.shape[0], state_traj.shape[1], device=self.device
        )
        epistemic_uncertainty_traj_pred = torch.zeros(
            state_traj.shape[0], state_traj.shape[1], device=self.device
        )
        action_traj_pred = action_traj.clone()
        extension_traj_pred = (
            torch.zeros_like(extension_traj, device=self.device)
            if extension_traj is not None
            else None
        )
        contact_traj_pred = (
            torch.zeros_like(contact_traj, device=self.device) if contact_traj is not None else None
        )
        termination_traj_pred = (
            torch.zeros_like(termination_traj, device=self.device)
            if termination_traj is not None
            else None
        )

        state_traj_pred[:, : self.system_dynamics.history_horizon] = state_traj[
            :, : self.system_dynamics.history_horizon
        ]
        if extension_traj_pred is not None:
            extension_traj_pred[:, : self.system_dynamics.history_horizon] = extension_traj[
                :, : self.system_dynamics.history_horizon
            ]
        if contact_traj_pred is not None:
            contact_traj_pred[:, : self.system_dynamics.history_horizon] = contact_traj[
                :, : self.system_dynamics.history_horizon
            ]
        if termination_traj_pred is not None:
            termination_traj_pred[:, : self.system_dynamics.history_horizon] = termination_traj[
                :, : self.system_dynamics.history_horizon
            ]

        self.system_dynamics.reset()
        with torch.inference_mode():
            for i in range(
                self.system_dynamics.history_horizon, self.system_dynamics_len_eval_trajectory
            ):
                if (
                    self.system_dynamics.architecture_config["type"] in ["rnn", "rssm"]
                    and i > self.system_dynamics.history_horizon
                ):
                    state_input = state_traj_pred[:, i - 1 : i]
                    action_input = action_traj_pred[:, i - 1 : i]
                else:
                    state_input = state_traj_pred[:, i - self.system_dynamics.history_horizon : i]
                    action_input = action_traj_pred[:, i - self.system_dynamics.history_horizon : i]
                (
                    state_pred,
                    aleatoric_uncertainty,
                    epistemic_uncertainty,
                    extension_pred,
                    contact_pred,
                    termination_pred,
                ) = self.system_dynamics.forward(state_input, action_input)
                state_traj_pred[:, i] = state_pred
                aleatoric_uncertainty_traj_pred[:, i] = aleatoric_uncertainty
                epistemic_uncertainty_traj_pred[:, i] = epistemic_uncertainty
                if extension_traj_pred is not None and extension_pred is not None:
                    extension_traj_pred[:, i] = extension_pred
                if contact_traj_pred is not None and contact_pred is not None:
                    contact_traj_pred[:, i] = torch.sigmoid(contact_pred).round().int()
                if termination_traj_pred is not None and termination_pred is not None:
                    termination_traj_pred[:, i] = torch.sigmoid(termination_pred).round().int()
        return (
            state_traj_pred,
            aleatoric_uncertainty_traj_pred,
            epistemic_uncertainty_traj_pred,
            action_traj_pred,
            extension_traj_pred,
            contact_traj_pred,
            termination_traj_pred,
        )

    def prepare_imagination(self):
        imagination_generator = self.system_replay_buffer.mini_batch_generator(
            self.system_dynamics.history_horizon, 1, self.imagination_storage.num_envs
        )
        imagination_state_history, imagination_action_history = next(imagination_generator)[:2]
        return imagination_state_history, imagination_action_history

    def update(self, imagination=False):
        if not imagination:
            return super().update()
        # PPO.update reads self.storage; serve it the real and imagination rollouts as one storage
        self.storage, real_storage = (
            _CombinedStorage(self.storage, self.imagination_storage),
            self.storage,
        )
        try:
            return super().update()
        finally:
            self.storage = real_storage

    def save(self):
        saved_dict = super().save()
        saved_dict["system_dynamics_state_dict"] = self.system_dynamics.state_dict()
        saved_dict["system_dynamics_optimizer_state_dict"] = (
            self.system_dynamics_optimizer.state_dict()
        )
        return saved_dict

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if self.load_system_dynamics:
            if self.system_dynamics_load_path is not None:
                system_dynamics_loaded_dict = torch.load(
                    self.system_dynamics_load_path, weights_only=False, map_location=self.device
                )
            else:
                system_dynamics_loaded_dict = loaded_dict
            self.system_dynamics.load_state_dict(
                system_dynamics_loaded_dict["system_dynamics_state_dict"]
            )
            if load_cfg is None or load_cfg.get("optimizer"):
                self.system_dynamics_optimizer.load_state_dict(
                    system_dynamics_loaded_dict["system_dynamics_optimizer_state_dict"]
                )
        return load_iteration

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MBPOPPO:
        """Construct the MBPO-PPO algorithm: PPO's construction plus the dynamics ensemble, its normalizers and the imagination rollout."""
        alg_class, alg_cfg = resolve_class(cfg["algorithm"])
        actor_class, actor_cfg = resolve_class(cfg["actor"])
        critic_class, critic_cfg = resolve_class(cfg["critic"])
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
        alg_cfg = resolve_rnd_config(alg_cfg, obs, cfg["obs_groups"], env)
        alg_cfg = resolve_symmetry_config(alg_cfg, env)
        alg_cfg.pop("share_cnn_encoders", None)
        actor: MLPModel = actor_class(
            obs, cfg["obs_groups"], "actor", env.num_actions, **actor_cfg
        ).to(device)
        critic: MLPModel = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(
            device
        )
        storage = RolloutStorage(
            "rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device
        )

        imagination_cfg = cfg["imagination"]
        imagination_storage = None
        if imagination_cfg["num_envs"] > 0 and imagination_cfg["num_steps_per_env"] > 0:
            # imagination observes only the policy group, so the actor and critic may read nothing else
            if set(cfg["obs_groups"]["actor"] + cfg["obs_groups"]["critic"]) != {"policy"}:
                raise ValueError(
                    "Imagination training supports obs_groups {'actor': ['policy'], 'critic': ['policy']} only."
                )
            imagination_obs = TensorDict(
                {
                    "policy": torch.zeros(
                        imagination_cfg["num_envs"], obs["policy"].shape[1], device=device
                    )
                },
                batch_size=[imagination_cfg["num_envs"]],
                device=device,
            )
            imagination_storage = RolloutStorage(
                "rl",
                imagination_cfg["num_envs"],
                imagination_cfg["num_steps_per_env"],
                imagination_obs,
                [env.num_actions],
                device,
            )

        system_dynamics = SystemDynamicsEnsemble(
            obs["system_state"].shape[-1],
            env.num_actions,
            obs["system_extension"].shape[-1] if "system_extension" in obs else 0,
            obs["system_contact"].shape[-1] if "system_contact" in obs else 0,
            obs["system_termination"].shape[-1] if "system_termination" in obs else 0,
            device,
            **cfg["system_dynamics"],
        )
        state_normalizer = _fixed_normalizer(imagination_cfg["state_normalizer"], device)
        action_normalizer = _fixed_normalizer(imagination_cfg["action_normalizer"], device)

        alg: MBPOPPO = alg_class(
            actor,
            critic,
            storage,
            imagination_storage,
            system_dynamics,
            state_normalizer,
            action_normalizer,
            device=device,
            load_system_dynamics=cfg["load_system_dynamics"],
            system_dynamics_load_path=cfg["system_dynamics_load_path"],
            **alg_cfg,
            multi_gpu_cfg=cfg["multi_gpu"],
        )
        alg.compile(cfg.get("torch_compile_mode"))
        return alg


def _fixed_normalizer(cfg: dict, device: str) -> EmpiricalNormalization:
    """Normalizer with the configured mean and std, never updated (upstream loads the same state dict)."""
    normalizer = (
        EmpiricalNormalization(shape=[len(cfg["mean"])], until=1.0e8, eps=1.0e-8).to(device).eval()
    )
    std = torch.tensor(cfg["std"], device=device).unsqueeze(0)
    normalizer.load_state_dict(
        {
            "_mean": torch.tensor(cfg["mean"], device=device).unsqueeze(0),
            "_std": std,
            "_var": torch.square(std),
            "count": torch.tensor(0, dtype=torch.long),
        }
    )
    return normalizer
