"""The momentum observer and the eps tuners, without a simulator (they also run on macOS)."""

import torch

from oamt.safe_eps import tuner as tn
from oamt.safe_eps.observer import GRAVITY, MomentumObserver


def _signals(t: tn.Tuner, force: torch.Tensor, margin_: float = 1.0) -> tn.Signals:
    """The tuner's own eps applied."""
    return tn.Signals(force=force, margin=torch.full_like(force, margin_), eps=t.eps)


def _force(value: float) -> torch.Tensor:
    return torch.full((1,), value)


def test_the_observer_follows_an_external_force_without_differentiating() -> None:
    """A 50 kg body standing on contacts that carry its weight, pushed by 100 N: r reaches 100 N in ~5 / K."""
    mass, dt, gain = 50.0, 0.02, 25.0
    obs = MomentumObserver(1, mass, gain)
    velocity = torch.zeros(1, 3)
    contact = -mass * GRAVITY.unsqueeze(0)  # the ground holds the weight
    ext = torch.tensor([[100.0, 0.0, 0.0]])
    obs.reset(slice(None), mass * velocity)
    for _ in range(int(5 / gain / dt) + 1):
        velocity = velocity + (contact + mass * GRAVITY + ext) / mass * dt
        r = obs.update(mass * velocity, contact, dt)
    assert torch.allclose(r, ext, atol=2.0)


def test_a_reset_restarts_the_observer_at_the_current_momentum() -> None:
    mass, dt = 50.0, 0.02
    obs = MomentumObserver(2, mass)
    weight_held = -mass * GRAVITY.expand(2, 3)
    obs.reset(slice(None), torch.zeros(2, 3))
    obs.update(torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), weight_held, dt)
    obs.reset(torch.tensor([0]), torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    r = obs.update(torch.tensor([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), weight_held, dt)
    assert torch.allclose(r[0], torch.zeros(3)) and r[1].abs().sum() == 0


def test_conformal_keeps_the_loss_rate_at_its_target_and_eps_at_the_force_quantile() -> None:
    """Forces U(0, 0.6): eps settles near their 95% quantile and the long-run loss rate is the 5% target."""
    torch.manual_seed(0)
    n, steps = 64, 20000
    t = tn.Conformal(
        n, "cpu", tn.Bounds(), tn.ConformalCfg(eta=0.01, near_miss=-1.0, critical=-1.0)
    )
    losses = 0.0
    for _ in range(steps):
        t.step(_signals(t, 0.6 * torch.rand(n)), 0.02)
        losses += t.loss.mean().item()
    # ACI: |rate - target| <= (range + eta) / (eta T) = 0.005
    assert abs(losses / steps - 0.05) < 0.005
    assert abs(t.eps.mean().item() - 0.57) < 0.05


def test_the_loss_is_judged_at_the_eps_applied() -> None:
    """With a family, the acting member's eps (0.25 here) can sit above the tuner's level."""
    t = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg())
    t.level[:] = 0.2
    t.step(tn.Signals(force=_force(0.24), margin=torch.ones(1), eps=_force(0.25)), 0.02)
    assert t.loss.item() == 0.0


def test_the_backstop_holds_eps_max_after_a_critical_margin() -> None:
    t = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg())
    t.level[:] = 0.2
    assert t.step(_signals(t, _force(0.0), margin_=0.1), 0.02).item() == 1.0
    for _ in range(25):
        t.step(_signals(t, _force(0.0)), 0.02)
    assert t.eps.item() == 1.0  # still within the 1 s hold
    for _ in range(30):
        t.step(_signals(t, _force(0.0)), 0.02)
    assert t.eps.item() < 1.0


def test_the_trigger_holds_eps_max_while_the_level_keeps_its_recursion() -> None:
    cfg = tn.ConformalCfg(trigger=tn.TriggerCfg())
    t = tn.Conformal(1, "cpu", tn.Bounds(), cfg)
    t.level[:] = 0.2
    for k in range(20):  # a 100 N push for 0.2 s, then calm
        t.step(_signals(t, _force(0.5 if k < 10 else 0.0)), 0.02)
    assert t.eps.item() == 1.0
    # judged at the held eps_max no step is a loss: the level relaxes by eta * target per step, as without a trigger
    assert abs(t.level.item() - (0.2 - 20 * cfg.eta * cfg.target)) < 1e-6


def test_a_persistent_trigger_ignores_a_short_spike() -> None:
    t = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg(trigger=tn.TriggerCfg(persist_s=0.16)))
    t.level[:] = 0.2
    for k in range(10):  # a 0.1 s spike
        t.step(_signals(t, _force(1.5 if k < 5 else 0.0)), 0.02)
    assert t.eps.item() < 0.5


def test_binary_reports_its_backstop_for_the_whole_hold() -> None:
    t = tn.Binary(1, "cpu", tn.Bounds(), tn.TriggerCfg(hold_s=1.0))
    t.step(_signals(t, _force(0.5)), 0.02)
    for _ in range(40):
        t.step(_signals(t, _force(0.0)), 0.02)
    assert t.eps.item() == 1.0 and t.backstop.item()
    for _ in range(20):
        t.step(_signals(t, _force(0.0)), 0.02)
    assert t.eps.item() == 0.0 and not t.backstop.item()


def test_the_family_member_moves_up_at_once_and_down_past_a_deadband() -> None:
    members = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])

    def pick(current: int, eps: float) -> int:
        return int(tn.family_member(members, torch.tensor([current]), torch.tensor([eps])))

    assert int(tn.family_member(members, None, torch.tensor([0.75]))) == 3
    assert pick(1, 0.3) == 2  # above member 1: up to the next
    assert pick(2, 0.24) == 2  # just below member 1's 0.25: stays
    assert pick(2, 0.19) == 1  # 0.05 below it: down
    assert pick(1, 0.01) == 1 and pick(1, 0.0) == 0  # member 0 once eps reaches 0
