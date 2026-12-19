"""Second peer-check patch (after patch.py): persistence on the hybrid's force trigger, and probing with the trigger."""

from pathlib import Path

tuner = Path("src/oamt/safe_eps/tuner.py")
s = tuner.read_text()
old = "    trigger_hold_s: float = 3.0\n"
assert s.count(old) == 1
s = s.replace(old, old + "    persist_s: float = 0.0  # [s] the force must stay over the threshold before it triggers\n", 1)
old = """        threshold = applied + cfg.trigger_slack if cfg.relative else torch.full_like(applied, cfg.trigger_force)
        fire = (s.force > threshold) | (s.margin < cfg.trigger_near_miss)
"""
new = """        threshold = applied + cfg.trigger_slack if cfg.relative else torch.full_like(applied, cfg.trigger_force)
        over = s.force > threshold
        self.over_s = torch.where(over, self.over_s + dt, torch.zeros_like(self.over_s))
        fire = (over & (self.over_s >= cfg.persist_s - 1e-6)) | (s.margin < cfg.trigger_near_miss)
"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
old = "        self.trig = torch.zeros(n, device=device)\n"
assert s.count(old) == 1
s = s.replace(old, old + "        self.over_s = torch.zeros(n, device=device)\n", 1)
s += '''

@dataclass
class HybridProbingCfg(ProbingCfg):
    """Probing plus the hybrid's fast trigger (peer check)."""

    trigger_force: float = 0.3
    trigger_near_miss: float = 0.5
    trigger_hold_s: float = 3.0
    persist_s: float = 0.0


class HybridProbing(Probing):
    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: HybridProbingCfg) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: HybridProbingCfg = cfg
        self.trig = torch.zeros(n, device=device)
        self.over_s = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        cfg = self.cfg
        super().step(s, dt)
        over = s.force > cfg.trigger_force
        self.over_s = torch.where(over, self.over_s + dt, torch.zeros_like(self.over_s))
        fire = (over & (self.over_s >= cfg.persist_s - 1e-6)) | (s.margin < cfg.trigger_near_miss)
        self.trig = torch.where(fire, torch.full_like(self.trig, cfg.trigger_hold_s), (self.trig - dt).clamp(min=0))
        on = self.trig > 0
        # a trigger also ends a probe
        self.probe_left = torch.where(on, torch.zeros_like(self.probe_left), self.probe_left)
        self.eps = torch.where(on, torch.full_like(self.eps, self.bounds.eps_max), self.eps)
        self.backstop = self.backstop | on
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.trig[ids] = 0.0
        self.over_s[ids] = 0.0
'''
tuner.write_text(s)

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
ws6c = '''    "ws6c": {
        "binary": tn.BinaryCfg(),
        "hybrid": tn.HybridCfg(),
        "hybrid_persist": tn.HybridCfg(persist_s=0.16),
        "hybrid_probing": tn.HybridProbingCfg(),
        "hybrid_probing_persist": tn.HybridProbingCfg(persist_s=0.16),
    },
'''
anchor = '    "ws6a": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6c + anchor, 1)
s = s.replace(
    'tuner_specs = TUNER_SETS["ws6a" if set_ == "ws6b" else set_.split("_")[0]]',
    'tuner_specs = TUNER_SETS[{"ws6b": "ws6a", "ws6d": "ws6c", "ws6e": "ws6c"}.get(set_, set_.split("_")[0])]',
    1,
)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(
    anchor2,
    '    "ws6d": ["calm", "push_train", "payload", "steps", "relax"],\n'
    '    "ws6e": ["rare_60", "rare_20", "rare_8", "adversarial", "false_alarm", "hard_steps", "hard_push", "hard_payload"],\n'
    + anchor2,
    1,
)
anchor3 = "    if isinstance(spec, tn.HybridCfg):"
assert s.count(anchor3) == 1
s = s.replace(anchor3, "    if isinstance(spec, tn.HybridProbingCfg):\n        return tn.HybridProbing(n, device, bounds, spec)\n" + anchor3, 1)
sc.write_text(s)
print("patched 2")
