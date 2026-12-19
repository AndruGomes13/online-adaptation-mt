"""Fourth peer-check patch (after patch3): tuners on the regime lane, for a two-member family."""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
ws6h = '''    "ws6h": {
        "fixed0.00": 0.0,
        "fixed1.00": 1.0,
        "conformal": CONFORMAL,
        "binary": tn.BinaryCfg(),
        "hprobe_p0.16": tn.HybridProbingCfg(persist_s=0.16),
    },
'''
anchor = '    "ws6c": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6h + anchor, 1)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(anchor2, '    "ws6h": ["terrain", "terrain_push"],\n' + anchor2, 1)
sc.write_text(s)
print("patched 4")
