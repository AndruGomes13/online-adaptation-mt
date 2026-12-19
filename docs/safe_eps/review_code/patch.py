"""Patch for a snapshot of safe-eps ee7cf62 (peer check, not for the branch): a hybrid tuner and the ws6 sets."""

from pathlib import Path

tuner = Path("src/oamt/safe_eps/tuner.py")
s = tuner.read_text()
s += '''

@dataclass
class HybridCfg(ConformalCfg):
    """Conformal plus the binary switch's fast trigger (peer check)."""

    relative: bool = False  # trigger on force above the applied budget (+ slack) instead of a fixed force
    trigger_force: float = 0.3  # share of max force, as BinaryCfg.threshold_force (60 N)
    trigger_slack: float = 0.1  # relative: force > eps + this
    trigger_near_miss: float = 0.5
    trigger_hold_s: float = 3.0


class Hybrid(Conformal):
    """The conformal level, overridden by eps_max for `trigger_hold_s` after a trigger.

    The level keeps its own recursion and the loss is judged at the applied eps, so the conformal bound holds.
    """

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: HybridCfg) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: HybridCfg = cfg
        self.trig = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        cfg = self.cfg
        applied = self.eps.clone()
        super().step(s, dt)
        threshold = applied + cfg.trigger_slack if cfg.relative else torch.full_like(applied, cfg.trigger_force)
        fire = (s.force > threshold) | (s.margin < cfg.trigger_near_miss)
        self.trig = torch.where(fire, torch.full_like(self.trig, cfg.trigger_hold_s), (self.trig - dt).clamp(min=0))
        on = self.trig > 0
        self.eps = torch.where(on, torch.full_like(self.eps, self.bounds.eps_max), self.eps)
        self.backstop = self.backstop | on
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.trig[ids] = 0.0
'''
tuner.write_text(s)

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
ws6 = '''    "ws6a": {
        "fixed0.00": 0.0,
        "fixed1.00": 1.0,
        "conformal": CONFORMAL,
        "binary": tn.BinaryCfg(),
        "hybrid": tn.HybridCfg(),
        "hybrid_rel": tn.HybridCfg(relative=True),
        "probing": tn.ProbingCfg(),
        "probing_deep": tn.ProbingCfg(probe_depth=0.4, accept=0.5),
    },
'''
anchor = '    "ws4": {\n        "conformal": CONFORMAL,'
assert anchor in s
s = s.replace(anchor, ws6 + anchor, 1)
s = s.replace('TUNER_SETS: dict[str, dict[str, object]] = {', 'TUNER_SETS: dict[str, dict[str, object]] = {', 1)
anchor2 = '    "ws4": ["relax"],'
assert anchor2 in s
s = s.replace(
    anchor2,
    '    "ws6a": ["calm", "push_train", "payload", "steps", "relax"],\n'
    '    "ws6b": ["rare_60", "rare_20", "rare_8", "adversarial", "false_alarm", "hard_steps", "hard_push", "hard_payload"],\n'
    + anchor2,
    1,
)
# ws6b uses ws6a's tuners
s = s.replace('tuner_specs = TUNER_SETS[set_.split("_")[0]]', 'tuner_specs = TUNER_SETS["ws6a" if set_ == "ws6b" else set_.split("_")[0]]', 1)
anchor3 = "    if isinstance(spec, tn.RareEventCfg):"
assert anchor3 in s
s = s.replace(anchor3, "    if isinstance(spec, tn.HybridCfg):\n        return tn.Hybrid(n, device, bounds, spec)\n" + anchor3, 1)
sc.write_text(s)
print("patched")
