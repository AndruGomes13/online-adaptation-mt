"""MBPO runner on rsl_rl 6: upstream rsl_rl_rwm `runners/mbpo_on_policy_runner.py` (18eebcd) over rsl_rl 6's runner and Logger.

What changed against upstream is listed in `oamt/rwm/UPSTREAM.md`.
"""

from __future__ import annotations

import os
import statistics
import time
from collections import deque

import torch
from rsl_rl.env import VecEnv
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from rsl_rl.utils import find_nonfinite, raise_if_nonfinite

from oamt.rwm.algorithms import MBPOPPO


class MBPOOnPolicyRunner(OnPolicyRunner):
    """rsl_rl 6's on-policy runner plus the dynamics warm-up, the dynamics updates and the imagination phase."""

    alg: MBPOPPO

    def __init__(
        self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"
    ) -> None:
        super().__init__(env, train_cfg, log_dir, device)
        imagination_cfg = self.cfg["imagination"]
        self.num_imagination_envs = imagination_cfg["num_envs"]
        self.num_imagination_steps = imagination_cfg["num_steps_per_env"]
        self.use_imagination = self.num_imagination_envs > 0 and self.num_imagination_steps > 0
        self.system_dynamics_warmup_iterations = self.cfg["system_dynamics_warmup_iterations"]
        if self.use_imagination:
            # the imagination env rolls the learned dynamics out; it reads these from the runner, as upstream
            unwrapped = self.env.unwrapped
            unwrapped.num_imagination_envs = self.num_imagination_envs
            unwrapped.num_imagination_steps = self.num_imagination_steps
            unwrapped.max_imagination_episode_length = imagination_cfg["max_episode_length"]
            unwrapped.imagination_command_resample_interval_range = imagination_cfg[
                "command_resample_interval_range"
            ]
            unwrapped.imagination_state_normalizer = self.alg.state_normalizer
            unwrapped.imagination_action_normalizer = self.alg.action_normalizer
            unwrapped.system_dynamics = self.alg.system_dynamics
            unwrapped.uncertainty_penalty_weight = imagination_cfg["uncertainty_penalty_weight"]

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if self.alg.load_system_dynamics and not self.alg.system_dynamics_loaded:
            raise RuntimeError(
                "load_system_dynamics is set but no checkpoint was loaded: pass --checkpoint."
            )
        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()  # switch to train mode (for dropout for example)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Initialize the logging writer
        self.logger.init_logging_writer()

        # imagination
        self.imagination_infos = []
        if self.use_imagination:
            self.env.unwrapped.prepare_imagination()
            self.imagination_rewbuffer = deque(maxlen=100)
            self.imagination_lenbuffer = deque(maxlen=100)
            self.imagination_cur_reward_sum = torch.zeros(
                self.num_imagination_envs, dtype=torch.float, device=self.device
            )
            self.imagination_cur_episode_length = torch.zeros(
                self.num_imagination_envs, dtype=torch.float, device=self.device
            )

        # Start training
        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        try:
            for it in range(start_it, total_it):
                start = time.time()
                warming_up = it < start_it + self.system_dynamics_warmup_iterations
                # Rollout
                with torch.inference_mode():
                    nonfinite: dict[str, torch.Tensor] = {}
                    for _ in range(self.cfg["num_steps_per_env"]):
                        # Sample actions
                        actions = self.alg.act(obs)
                        # Step the environment
                        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                        # Record NaN or Inf values from the environment
                        if self.cfg.get("check_for_nan", True):
                            for source, flag in find_nonfinite(obs, rewards, dones, extras).items():
                                nonfinite[source] = (
                                    nonfinite[source] | flag if source in nonfinite else flag
                                )
                        # Move to device
                        obs, rewards, dones = (
                            obs.to(self.device),
                            rewards.to(self.device),
                            dones.to(self.device),
                        )
                        # Process the step: during the dynamics warm-up the policy is not trained, so nothing is stored
                        if warming_up:
                            self.alg.transition.clear()
                            step_dict = {"Training/mean_reward": rewards}
                        else:
                            step_dict = self.alg.process_env_step(obs, rewards, dones, extras)
                        self.alg.fill_history_buffer(obs)
                        # Book keeping
                        self.logger.process_env_step(dones, extras, step_dict)

                    # Raise if the environment returned NaN or Inf values
                    raise_if_nonfinite(nonfinite)

                    stop = time.time()
                    collect_time = stop - start
                    start = stop

                    # Compute returns
                    if not warming_up:
                        self.alg.compute_returns(obs)

                system_losses = self.alg.update_system_dynamics()
                stats_dict = {}
                # update policy
                if warming_up:
                    loss_dict = {}
                elif self.use_imagination:
                    if it == start_it + self.system_dynamics_warmup_iterations:
                        self.state_history, self.action_history = self.alg.prepare_imagination()
                    stats_dict.update(self.imagine())
                    loss_dict, stats_dict_update = self.alg.update(imagination=True)
                    stats_dict.update(stats_dict_update)
                else:
                    loss_dict, stats_dict = self.alg.update()
                for name, value in zip(
                    ("state", "sequence", "bound", "kl", "extension", "contact", "termination"),
                    system_losses,
                    strict=True,
                ):
                    loss_dict[f"system_dynamics_{name}"] = value
                full_window = (
                    self.alg.system_replay_buffer.num_transitions
                    >= self.alg.system_dynamics_len_eval_trajectory
                )
                if it % self.cfg["save_interval"] == 0 and full_window:  # else zero-padded: 0 / 0
                    *_, traj_autoregressive_error, traj_autoregressive_error_noised_dict = (
                        self.alg.evaluate_system_dynamics()
                    )
                    stats_dict["System Dynamics/autoregressive_error"] = traj_autoregressive_error
                    for noise_scale, value in traj_autoregressive_error_noised_dict.items():
                        stats_dict[f"System Dynamics/autoregressive_error_noised_{noise_scale}"] = (
                            value
                        )

                stop = time.time()
                learn_time = stop - start
                self.current_learning_iteration = it

                # Log information
                self.logger.log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    stats_dict=stats_dict,
                )
                self.imagination_infos.clear()

                # Save model
                if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                    self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

            # Save the final model after training
            if self.logger.writer is not None:
                self.save(
                    os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt")
                )

        except BaseException:
            # Close the run as aborted, e.g., due to a KeyboardInterrupt or an exception
            self.logger.abort_logging_writer()
            raise

        # Close the run as finished
        self.logger.stop_logging_writer()

    def imagine(self) -> dict[str, float]:
        start = time.time()
        epistemic_uncertainty = torch.zeros(self.num_imagination_steps, device=self.device)
        self.alg.system_dynamics.reset()
        with torch.inference_mode():
            for i in range(self.num_imagination_steps):
                if (
                    self.alg.system_dynamics.architecture_config["type"] in ["rnn", "rssm"]
                    and self.env.unwrapped.common_step_counter > 0
                ):
                    self.state_history = self.state_history[:, -1:]
                    self.action_history = self.action_history[:, -1:]
                imagination_obs = self.env.unwrapped.get_imagination_observation(
                    self.state_history, self.action_history
                )
                imagination_actions = self.alg.act(imagination_obs)
                (
                    imagination_obs,
                    imagination_rewards,
                    imagination_dones,
                    imagination_extras,
                    self.state_history,
                    self.action_history,
                    uncertainty,
                ) = self.env.unwrapped.imagination_step(
                    imagination_actions, self.state_history, self.action_history
                )
                reset_env_ids = imagination_dones.nonzero(as_tuple=False).squeeze(-1)
                if len(reset_env_ids) > 0:
                    imagination_generator = self.alg.system_replay_buffer.mini_batch_generator(
                        self.alg.system_dynamics.history_horizon, 1, len(reset_env_ids)
                    )
                    imagination_state_history, imagination_action_history = next(
                        imagination_generator
                    )[:2]
                    self.state_history[reset_env_ids] = imagination_state_history[
                        :, -self.state_history.shape[1] :
                    ]
                    self.action_history[reset_env_ids] = imagination_action_history[
                        :, -self.action_history.shape[1] :
                    ]
                self.alg.process_env_step(
                    imagination_obs,
                    imagination_rewards,
                    imagination_dones,
                    imagination_extras,
                    imagination=True,
                )
                epistemic_uncertainty[i] = uncertainty.mean(dim=0)

                if "log" in imagination_extras:
                    self.imagination_infos.append(imagination_extras["log"])
                self.imagination_cur_reward_sum += imagination_rewards
                self.imagination_cur_episode_length += 1
                new_ids = (imagination_dones > 0).nonzero(as_tuple=False)
                self.imagination_rewbuffer.extend(
                    self.imagination_cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist()
                )
                self.imagination_lenbuffer.extend(
                    self.imagination_cur_episode_length[new_ids][:, 0].cpu().numpy().tolist()
                )
                self.imagination_cur_reward_sum[new_ids] = 0
                self.imagination_cur_episode_length[new_ids] = 0

            imagination_collection_time = time.time() - start

            self.alg.compute_returns(imagination_obs, imagination=True)

        stats = {
            "Imagination/epistemic_uncertainty": epistemic_uncertainty.mean().item(),
            "Performance/imagination_collection_time": imagination_collection_time,
        }
        if self.imagination_rewbuffer:
            stats["Imagination/mean_reward"] = statistics.mean(self.imagination_rewbuffer)
            stats["Imagination/mean_episode_length"] = statistics.mean(self.imagination_lenbuffer)
        for key in dict.fromkeys(k for info in self.imagination_infos for k in info):
            stats[f"Imagination/{key}"] = (
                torch.stack([info[key] for info in self.imagination_infos if key in info])
                .mean()
                .item()
            )
        return stats
