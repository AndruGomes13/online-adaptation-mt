"""Simulator-free checks of the update on top of RMA: every arm starts as the RMA controller and can be erased."""

import copy
from pathlib import Path

import pytest
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner
from tensordict import TensorDict
from test_rma import NUM_ACTIONS, ToyEnv, _phase1_cfg, _phase2_cfg

from oamt.rma.update import ARMS, RMAUpdate, UpdatePPO

SMALL_ARMS = {"latent_offset": 8, "latent_affine": 16, "action_bias": NUM_ACTIONS}


def _update_cfg(arm: str, **algorithm: object) -> dict[str, object]:
    cfg = _phase1_cfg()
    cfg["obs_groups"] = {"actor": ["policy"], "critic": ["policy"], "history": ["history"]}
    cfg["actor"] = {**cfg["actor"], "class_name": "oamt.rma.update:RMAUpdate", "arm": arm}  # type: ignore[dict-item]
    cfg["algorithm"] = {
        "class_name": "oamt.rma.update:UpdatePPO",
        "num_learning_epochs": 2,
        "num_mini_batches": 2,
        "learning_rate": 1e-2,
        "schedule": "fixed",
        **algorithm,
    }
    return cfg


@pytest.fixture(scope="module")
def rma(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, torch.nn.Module]:
    """A phase-2 checkpoint of the toy task and the student that wrote it."""
    torch.manual_seed(0)
    logs = tmp_path_factory.mktemp("rma")
    OnPolicyRunner(ToyEnv(), _phase1_cfg(), log_dir=str(logs / "base"), device="cpu").learn(2)
    runner = DistillationRunner(ToyEnv(), _phase2_cfg(), log_dir=str(logs / "adapt"), device="cpu")
    runner.load(str(logs / "base" / "model_1.pt"))
    runner.learn(3)
    return logs / "adapt" / "model_2.pt", runner.alg.student.eval()


def _runner(arm: str, checkpoint: Path, log_dir: Path, **algorithm: object) -> OnPolicyRunner:
    runner = OnPolicyRunner(
        ToyEnv(), _update_cfg(arm, **algorithm), log_dir=str(log_dir), device="cpu"
    )
    runner.load(str(checkpoint))
    return runner


def _actions(actor: torch.nn.Module, obs: TensorDict) -> torch.Tensor:
    with torch.no_grad():
        return actor(obs).clone()


@pytest.mark.parametrize("arm", ARMS)
def test_a_fresh_update_is_the_rma_controller(
    arm: str, rma: tuple[Path, torch.nn.Module], tmp_path: Path
) -> None:
    checkpoint, student = rma
    runner = _runner(arm, checkpoint, tmp_path)
    actor = runner.alg.actor
    assert isinstance(runner.alg, UpdatePPO) and isinstance(actor, RMAUpdate)
    assert runner.current_learning_iteration is None  # the start is not a run to resume
    obs = ToyEnv().get_observations()
    assert torch.equal(_actions(actor, obs), _actions(student, obs))
    exported = torch.jit.script(actor.as_jit())
    assert torch.equal(exported(obs["policy"], obs["history"]), _actions(student, obs))


@pytest.mark.parametrize(("arm", "size"), SMALL_ARMS.items())
def test_small_arms_train_their_few_parameters(
    arm: str, size: int, rma: tuple[Path, torch.nn.Module], tmp_path: Path
) -> None:
    actor = _runner(arm, rma[0], tmp_path).alg.actor
    assert sum(p.numel() for p in actor.trainable()) == size


@pytest.mark.parametrize("arm", [arm for arm in ARMS if arm != "frozen"])
def test_learning_changes_the_actions_and_erasing_restores_them(
    arm: str, rma: tuple[Path, torch.nn.Module], tmp_path: Path
) -> None:
    checkpoint, student = rma
    runner = _runner(arm, checkpoint, tmp_path)
    actor = runner.alg.actor
    before = copy.deepcopy(actor.state_dict())
    runner.learn(2)
    obs = ToyEnv().get_observations()
    start = _actions(student, obs)
    learned = _actions(actor.eval(), obs)
    assert not torch.allclose(learned, start, atol=1e-4)
    # only the arm's parameters moved, and no input statistics
    for name, value in actor.state_dict().items():
        assert torch.equal(value, before[name]) or name.startswith(ARMS[arm]), name
    # the export carries the update
    exported = torch.jit.script(actor.as_jit())
    torch.testing.assert_close(exported(obs["policy"], obs["history"]), learned)

    # a saved update resumes with its start, and erasing it gives the RMA controller back exactly
    resumed = OnPolicyRunner(ToyEnv(), _update_cfg(arm), log_dir=str(tmp_path / "r"), device="cpu")
    resumed.load(str(tmp_path / "model_1.pt"))
    assert resumed.current_learning_iteration == 1
    assert torch.equal(_actions(resumed.alg.actor.eval(), obs), learned)
    for erased in (actor, resumed.alg.actor):
        erased.erase()
        assert torch.equal(_actions(erased, obs), start)


@pytest.mark.parametrize(
    ("arm", "algorithm"),
    [
        ("frozen", {}),
        ("full_actor", {"learning_rate": 0.0}),
        ("latent_affine", {"critic_warmup": 2, "exploration_std": 0.1}),
    ],
)
def test_controls_keep_the_start_actions(
    arm: str, algorithm: dict[str, object], rma: tuple[Path, torch.nn.Module], tmp_path: Path
) -> None:
    """No trainable parameter, a zero learning rate and the critic's warm-up all leave the policy where it started."""
    checkpoint, student = rma
    runner = _runner(arm, checkpoint, tmp_path, **algorithm)
    critic = copy.deepcopy(runner.alg.critic.state_dict())
    runner.learn(2)
    obs = ToyEnv().get_observations()
    assert torch.equal(_actions(runner.alg.actor.eval(), obs), _actions(student, obs))
    moved = any(not torch.equal(v, critic[k]) for k, v in runner.alg.critic.state_dict().items())
    assert moved == (algorithm.get("learning_rate") != 0.0)  # the critic still learns
    if "exploration_std" in algorithm:  # the noise is not the controller's
        assert torch.all(runner.alg.actor.output_std == algorithm["exploration_std"])


def test_the_anchor_holds_the_policy_near_its_start(
    rma: tuple[Path, torch.nn.Module], tmp_path: Path
) -> None:
    checkpoint, student = rma
    obs = ToyEnv().get_observations()
    drift = {}
    for weight in (0.0, 100.0):
        torch.manual_seed(1)
        runner = _runner("full_actor", checkpoint, tmp_path / str(weight), anchor_weight=weight)
        runner.learn(5)
        drift[weight] = (
            (_actions(runner.alg.actor.eval(), obs) - _actions(student, obs)).abs().mean()
        )
    assert drift[100.0] < 0.5 * drift[0.0]
