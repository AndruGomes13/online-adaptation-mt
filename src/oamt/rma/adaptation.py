"""Phase 2 of RMA: supervised training of the adaptation module.

Upstream: robotic_world_model `rsl_rl_rwm/rsl_rl/algorithms/rma_adaptation.py` (master, #7).
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import Distillation
from rsl_rl.storage import RolloutStorage
from torch import nn

from oamt.rma.models import RMAActor, RMAStudent


class RMAAdaptation(Distillation):
    """Regress z_hat = phi(history) onto z = mu(e) over shuffled mini-batches of the rollout (latent-space loss)."""

    student: RMAStudent
    teacher: RMAActor

    def __init__(
        self,
        student: RMAStudent,
        teacher: RMAActor,
        storage: RolloutStorage,
        num_mini_batches: int = 4,
        **kwargs: object,
    ) -> None:
        super().__init__(student, teacher, storage, **kwargs)  # type: ignore[arg-type]
        student.bind_teacher(teacher)
        self.num_mini_batches = num_mini_batches

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        self.num_updates += 1
        assert self.storage.observations is not None
        obs = self.storage.observations.flatten(0, 1)
        with torch.no_grad():
            target = self.teacher.encode(obs)
        mean_loss, num_steps = 0.0, 0
        for _ in range(self.num_learning_epochs):
            for ids in torch.randperm(target.shape[0], device=self.device).chunk(
                self.num_mini_batches
            ):
                loss = self.loss_fn(self.student.estimate(obs[ids]), target[ids])
                self.optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                if self.max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                self.optimizer.step()
                mean_loss += loss.item()
                num_steps += 1
        with torch.no_grad():  # how much of z the estimate explains, over this rollout
            residual = (self.student.estimate(obs) - target).square().mean()
            r2 = 1.0 - residual / target.var(dim=0).mean().clamp(min=1e-8)
        self.student.update_normalization(obs)
        self.storage.clear()
        return {"latent": mean_loss / num_steps}, {
            "Optimizer/learning_rate": self.learning_rate,
            "Adaptation/latent_r2": r2.item(),
        }
