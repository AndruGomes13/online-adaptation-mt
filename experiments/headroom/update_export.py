"""TorchScript exports of the RMA controller with an update, written without a simulator.

`oamt-eval` and the benchmark run them like the RMA student's own export: inputs (policy obs, history).

    update_export.py start <phase-2 model.pt> <out.pt> [--latent-offset 0.5,0,0,0,0,0,0,0] [--action-offset ...]
    update_export.py run <update run>/model_N.pt <out.pt> [--erase]
"""

from pathlib import Path

import cyclopts
import torch
from tensordict import TensorDict

from oamt.rma.update import RMAUpdate

app = cyclopts.App(help=__doc__)


def build(state: dict[str, torch.Tensor], history_length: int = 50) -> RMAUpdate:
    """An `RMAUpdate` with the shapes of `state` (an RMA teacher's or an update's actor state)."""
    weights = [
        value for name, value in state.items() if name.startswith("mlp.") and value.dim() == 2
    ]
    latent_dim = 8
    obs = TensorDict(
        {
            "policy": torch.zeros(1, weights[0].shape[1] - latent_dim),
            "history": torch.zeros(1, history_length, weights[0].shape[1] - latent_dim - 3),
        },
        batch_size=[1],
    )
    return RMAUpdate(
        obs,
        {"actor": ["policy"], "history": ["history"]},
        "actor",
        weights[-1].shape[0],
        hidden_dims=[w.shape[0] for w in weights[:-1]],
        latent_dim=latent_dim,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0},
    )


def write(actor: RMAUpdate, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.script(actor.as_jit().eval()).save(str(out))
    print(out)  # noqa: T201  # CLI report


def _vector(text: str | None, like: torch.Tensor) -> torch.Tensor:
    if text is None:
        return like
    values = torch.tensor([float(v) for v in text.split(",")])
    if values.shape != like.shape:
        raise SystemExit(f"expected {like.numel()} values, got {values.numel()}")
    return values


@app.command
def start(
    checkpoint: Path,
    out: Path,
    *,
    latent_offset: str | None = None,
    latent_gain: str | None = None,
    action_offset: str | None = None,
) -> None:
    """The start controller of an RMA phase-2 checkpoint, with a hand-set update if any is given."""
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = build(loaded["teacher_state_dict"])
    actor.load_start(loaded)
    with torch.no_grad():
        actor.latent_offset.copy_(_vector(latent_offset, actor.latent_offset))
        actor.latent_gain.copy_(_vector(latent_gain, actor.latent_gain))
        actor.action_offset.copy_(_vector(action_offset, actor.action_offset))
    write(actor, out)


@app.command
def run(checkpoint: Path, out: Path, *, erase: bool = False) -> None:
    """The actor of an `UpdatePPO` checkpoint; with `erase`, the controller it started from."""
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = build(loaded["actor_state_dict"])
    actor.load_state_dict(loaded["start_state_dict" if erase else "actor_state_dict"])
    write(actor, out)


if __name__ == "__main__":
    app()
