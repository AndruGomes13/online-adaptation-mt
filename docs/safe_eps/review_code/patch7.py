"""Seventh peer-check patch: a ground-aware gate (the lane segment's friction at a look-ahead) on hybrid probing.

Tuners labelled `ground_<d>` (d in metres, negative = behind) are HybridProbing (0.16 s persistence) whose eps is capped
at 0 while the lane friction at x + d is below 0.5: the value of knowing the ground, from perception (d > 0), a perfect
estimator at contact (d = 0) or a late one (d < 0).
"""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
old = """                new_eps[idx] = t_.step(sub, dt)
                backstop[idx] = t_.backstop
"""
new = """                new_eps[idx] = t_.step(sub, dt)
                backstop[idx] = t_.backstop
            for t_, idx, label in tuners:  # CHECK PATCH 7: ground-aware gate
                if label.startswith("ground_"):
                    import numpy as np  # noqa: PLC0415
                    from oamt.safe_eps.lane import REGIMES  # noqa: PLC0415

                    ahead = float(label.split("_", 1)[1])
                    edges = np.cumsum([seg[1] for seg in REGIMES])
                    x = (robot.data.root_pos_w.torch[idx, 0] - x0[idx] + START + ahead).cpu().numpy()
                    k = np.clip(np.searchsorted(edges, x), 0, len(REGIMES) - 1)
                    mu = torch.tensor([REGIMES[i][4] for i in k], device=dev)
                    new_eps[idx] = torch.where(mu < 0.5, torch.zeros_like(mu), new_eps[idx])
"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
ws6j = '''    "ws6j": {
        "fixed0.00": 0.0,
        "fixed1.00": 1.0,
        "hprobe_p0.16": tn.HybridProbingCfg(persist_s=0.16),
        "ground_0.5": tn.HybridProbingCfg(persist_s=0.16),
        "ground_0.0": tn.HybridProbingCfg(persist_s=0.16),
        "ground_-0.5": tn.HybridProbingCfg(persist_s=0.16),
    },
'''
anchor = '    "ws6c": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6j + anchor, 1)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(anchor2, '    "ws6j": ["terrain_push"],\n' + anchor2, 1)
sc.write_text(s)
print("patched 7")
