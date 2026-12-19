"""Sixth peer-check patch: a slip-gated hybrid-probing tuner, slip in the traces, and the ws6i lane set."""

from pathlib import Path

tuner = Path("src/oamt/safe_eps/tuner.py")
s = tuner.read_text()
s += '''

@dataclass
class SlipGatedCfg(HybridProbingCfg):
    """HybridProbing whose eps is capped while the stance feet slip (peer check)."""

    slip_threshold: float = 0.2  # [m/s] of low-passed stance-foot slip
    slip_tau_s: float = 0.5
    slip_cap: float = 0.0  # eps while slipping


class SlipGated(HybridProbing):
    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: SlipGatedCfg) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: SlipGatedCfg = cfg
        self.slip_lp = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        a = min(1.0, dt / self.cfg.slip_tau_s)
        self.slip_lp = self.slip_lp + a * (s.slip - self.slip_lp)
        eps = super().step(s, dt)
        gate = self.slip_lp > self.cfg.slip_threshold
        self.eps = torch.where(gate, torch.minimum(eps, torch.full_like(eps, self.cfg.slip_cap)), eps)
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.slip_lp[ids] = 0.0
'''
tuner.write_text(s)

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
ws6i = '''    "ws6i": {
        "fixed0.00": 0.0,
        "fixed1.00": 1.0,
        "binary": tn.BinaryCfg(),
        "hprobe_p0.16": tn.HybridProbingCfg(persist_s=0.16),
        "hprobe_slip": tn.SlipGatedCfg(persist_s=0.16),
    },
'''
anchor = '    "ws6c": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6i + anchor, 1)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(anchor2, '    "ws6i": ["terrain", "terrain_push"],\n' + anchor2, 1)
anchor3 = "    if isinstance(spec, tn.HybridProbingCfg):"
assert s.count(anchor3) == 1
s = s.replace(anchor3, "    if isinstance(spec, tn.SlipGatedCfg):\n        return tn.SlipGated(n, device, bounds, spec)\n" + anchor3, 1)
old = '"margin": signals.margin[i].item(),'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, '"margin": signals.margin[i].item(), "slip": signals.slip[i].item(),', 1)
sc.write_text(s)
print("patched 6")
