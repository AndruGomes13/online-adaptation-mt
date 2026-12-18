"""The momentum observer and the eps tuners, without a simulator (they also run on macOS)."""

import math

import torch

from oamt.safe_eps import tuner as tn
from oamt.safe_eps.observer import GRAVITY, MomentumObserver, margin


def _signals(n: int, force: torch.Tensor, margin_: float = 1.0, reward: float = 0.0) -> tn.Signals:
    return tn.Signals(
        force=force,
        margin=torch.full((n,), margin_),
        reward=torch.full((n,), reward),
        slip=torch.zeros(n),
        speed_cmd=torch.full((n,), 0.7),
    )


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


def test_margin_is_one_upright_and_zero_at_either_limit() -> None:
    assert margin(torch.tensor([0.0]), torch.tensor([0.55])).item() == 1.0
    assert abs(margin(torch.tensor([math.radians(50)]), torch.tensor([0.55])).item()) < 1e-6
    assert abs(margin(torch.tensor([0.0]), torch.tensor([0.25])).item()) < 1e-6


def test_conformal_keeps_the_loss_rate_at_its_target_and_eps_at_the_force_quantile() -> None:
    """Forces U(0, 0.6): eps settles near their 95% quantile and the long-run loss rate is the 5% target."""
    torch.manual_seed(0)
    n, steps = 64, 20000
    t = tn.Conformal(
        n, "cpu", tn.Bounds(), tn.ConformalCfg(eta=0.01, near_miss=-1.0, critical=-1.0)
    )
    losses = 0.0
    for _ in range(steps):
        t.step(_signals(n, 0.6 * torch.rand(n)), 0.02)
        losses += t.loss.mean().item()
    assert (
        abs(losses / steps - 0.05) < 0.005
    )  # ACI: |rate - target| <= (range + eta) / (eta T) = 0.005
    assert abs(t.eps.mean().item() - 0.57) < 0.05


def test_the_backstop_holds_eps_max_after_a_critical_margin() -> None:
    t = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg())
    t.level[:] = 0.2
    assert t.step(_signals(1, torch.zeros(1), margin_=0.1), 0.02).item() == 1.0
    for _ in range(25):
        t.step(_signals(1, torch.zeros(1)), 0.02)
    assert t.eps.item() == 1.0  # still within the 1 s hold
    for _ in range(30):
        t.step(_signals(1, torch.zeros(1)), 0.02)
    assert t.eps.item() < 1.0


def test_a_transient_defers_its_raise_and_a_persistent_change_moves_eps() -> None:
    cfg = tn.RareEventCfg(floor=False)
    lone = tn.RareEvent(1, "cpu", tn.Bounds(), cfg)
    lone.level[:] = 0.2
    for _ in range(10):  # a 0.2 s shove above the budget
        lone.step(_signals(1, torch.ones(1)), 0.02)
    assert lone.level.item() <= 0.2 and lone.debt.item() > 0.1
    for _ in range(50):  # clean steps pay the debt before relaxing
        lone.step(_signals(1, torch.zeros(1)), 0.02)
    assert abs(lone.level.item() - 0.2) < 0.002  # the first step judged eps = 1: one relaxing step
    burst = tn.RareEvent(1, "cpu", tn.Bounds(), cfg)
    burst.level[:] = 0.2
    for _ in range(40):
        burst.step(_signals(1, torch.full((1,), 0.9)), 0.02)
    assert burst.level.item() > 0.6 and burst.debt.item() == 0.0


def test_the_deferred_update_keeps_the_conformal_bound() -> None:
    """Shoves of 0.2 s at random: the loss rate stays at the target, as for plain conformal."""
    torch.manual_seed(0)
    n, steps = 64, 30000
    cfg = tn.RareEventCfg(eta=0.01, floor=False, near_miss=-1.0, critical=-1.0)
    t = tn.RareEvent(n, "cpu", tn.Bounds(), cfg)
    left = torch.zeros(n)
    losses = 0.0
    for _ in range(steps):
        start = (left <= 0) & (torch.rand(n) < 0.01)
        left = torch.where(start, torch.full_like(left, 10.0), left - 1)
        force = torch.where(left > 0, torch.full((n,), 0.6), 0.1 * torch.rand(n))
        t.step(_signals(n, force), 0.02)
        losses += t.loss.mean().item()
    bound = (1.0 + cfg.eta + cfg.debt_cap) / (cfg.eta * steps)
    assert losses / steps - cfg.target <= bound


def test_a_lone_observer_glitch_sets_no_floor() -> None:
    t = tn.RareEvent(1, "cpu", tn.Bounds(), tn.RareEventCfg(detector=False))
    t.level[:] = 0.0
    t.step(_signals(1, torch.full((1,), 1.5)), 0.02)
    for _ in range(50):
        t.step(_signals(1, torch.zeros(1)), 0.02)
    assert t.eps.item() < 0.1


def test_the_floor_decays_only_with_clean_time_in_the_same_state_bin() -> None:
    cfg = tn.RareEventCfg(detector=False, floor_tau_s=5.0)
    t = tn.RareEvent(1, "cpu", tn.Bounds(), cfg)
    t.level[:] = 0.0
    t.step(_signals(1, torch.zeros(1), margin_=0.1), 0.02)  # severe: floor at eps_max everywhere
    slow = _signals(1, torch.zeros(1))
    slow.speed_cmd[:] = 0.1  # another speed bin than the one walked below
    fast = _signals(1, torch.zeros(1))
    for _ in range(int(20 / 0.02)):  # 20 s clean at 0.7 m/s
        t.step(fast, 0.02)
    assert t.floor(fast).item() < 0.05
    assert t.floor(slow).item() > 0.95  # never walked slowly since: the floor stays


def test_the_slip_bin_does_not_flicker_at_its_edge() -> None:
    t = tn.RareEvent(1, "cpu", tn.Bounds(), tn.RareEventCfg(slip_tau_s=0.02))
    bins = []
    for k in range(100):  # slip jittering around the edge
        t.update_slip_bin(torch.tensor([0.3 + (0.02 if k % 2 else -0.02)]), 0.02)
        bins.append(int(t.slip_bin))
    assert len(set(bins)) == 1
    t.update_slip_bin(torch.tensor([0.5]), 0.02)
    assert int(t.slip_bin) == 1


def test_the_bandit_settles_on_the_best_arm_whatever_the_reward_scale() -> None:
    torch.manual_seed(0)
    t = tn.Bandit(8, "cpu", tn.Bounds(), tn.BanditCfg(window_s=0.2))
    for _ in range(4000):
        s = _signals(8, torch.zeros(8))
        # per-step rewards of 1e-2 with small gaps and noise, best at 0.25
        s.reward = 0.02 - 0.004 * (t.eps - 0.25).abs() + 0.001 * torch.randn(8)
        t.step(s, 0.02)
    assert (t.count.argmax(1) == 1).float().mean() >= 0.75


def test_a_fall_scores_its_arm_below_every_other() -> None:
    t = tn.Bandit(1, "cpu", tn.Bounds(), tn.BanditCfg(window_s=0.1))
    for _ in range(5 * 5):  # each arm once, with rewards rising as eps falls
        s = _signals(1, torch.zeros(1))
        s.reward = 0.02 - 0.01 * t.eps
        t.step(s, 0.02)
    arm = int(t.arm)
    t.reset(torch.tensor([0]))  # a fall during that arm's window
    assert t.mean[0, arm] < t.mean[0].max()


def test_repeated_falls_keep_the_scores_finite() -> None:
    t = tn.Bandit(1, "cpu", tn.Bounds(), tn.BanditCfg(window_s=0.1))
    for _ in range(5 * 5):
        s = _signals(1, torch.zeros(1))
        s.reward = 0.02 - 0.01 * t.eps
        t.step(s, 0.02)
    for _ in range(50):
        t.reset(torch.tensor([0]))
    assert t.mean.isfinite().all() and t.ucb(torch.tensor([0])).isfinite().all()


def test_probing_relaxes_faster_than_the_passive_tuner_when_clean() -> None:
    passive = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg())
    probing = tn.Probing(1, "cpu", tn.Bounds(), tn.ProbingCfg())
    for _ in range(int(10 / 0.02)):
        passive.step(_signals(1, torch.zeros(1)), 0.02)
        probing.step(_signals(1, torch.zeros(1)), 0.02)
    assert probing.level.item() < passive.level.item() - 0.1


def test_the_hybrid_trigger_holds_eps_max_while_the_level_keeps_its_recursion() -> None:
    cfg = tn.HybridCfg()
    hybrid = tn.Hybrid(1, "cpu", tn.Bounds(), cfg)
    hybrid.level[:] = 0.2
    for k in range(20):  # a 100 N push for 0.2 s, then calm
        hybrid.step(_signals(1, torch.full((1,), 0.5 if k < 10 else 0.0)), 0.02)
    assert hybrid.eps.item() == 1.0
    # judged at the held eps_max no step is a loss: the level relaxes by eta * target per step, as conformal's
    assert abs(hybrid.level.item() - (0.2 - 20 * cfg.eta * cfg.target)) < 1e-6


def test_a_persistent_trigger_ignores_a_short_spike() -> None:
    t = tn.Hybrid(1, "cpu", tn.Bounds(), tn.HybridCfg(trigger=tn.TriggerCfg(persist_s=0.16)))
    t.level[:] = 0.2
    for k in range(10):  # a 0.1 s spike
        t.step(_signals(1, torch.full((1,), 1.5 if k < 5 else 0.0)), 0.02)
    assert t.eps.item() < 0.5
