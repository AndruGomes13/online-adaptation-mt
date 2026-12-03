"""RMA configs: phase 1 under `OnPolicyRunner`, phase 2 under `DistillationRunner`."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlMLPModelCfg


@configclass
class RslRlRmaActorCfg(RslRlMLPModelCfg):
    """Actor whose MLP also receives the extrinsics z = mu(env factors)."""

    class_name: str = "oamt.rma.models:RMAActor"
    latent_dim: int = 8  # the paper's 8
    encoder_hidden_dims: list[int] = [256, 128]  # the paper's mu
    latent_activation: str | None = "tanh"  # not in the paper; bounds the phase-2 target


@configclass
class RslRlRmaStudentCfg(RslRlMLPModelCfg):
    """The adaptation module; `latent_dim` and `latent_activation` must match the phase-1 actor.

    The inherited `obs_normalization` and `distribution_cfg` are unused: phi always normalizes its input.
    """

    class_name: str = "oamt.rma.models:RMAStudent"
    hidden_dims: list[int] = []  # unused: the architecture is the paper's
    activation: str = "elu"
    latent_dim: int = 8
    latent_activation: str | None = "tanh"


@configclass
class RslRlRmaAdaptationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    """Regression of the adaptation module onto the encoder's extrinsics."""

    class_name: str = "oamt.rma.adaptation:RMAAdaptation"
    num_learning_epochs: int = 1
    num_mini_batches: int = 4
    learning_rate: float = 5.0e-4
    max_grad_norm: float | None = 1.0
    gradient_length: int = 1  # unused by the latent loss, required by the base config
