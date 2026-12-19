"""Third peer-check patch (after patch2): the persistence sweep sets and a short-shove scenario."""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
anchor = '    "rare_8": Scenario('
assert s.count(anchor) == 1
s = s.replace(anchor, '    "rare_short": Scenario(120.0, rare_rate=1 / 8, rare_s=0.1),\n    "rare_mid": Scenario(120.0, rare_rate=1 / 8, rare_s=0.15),\n' + anchor, 1)
ws6f = '''    "ws6f": {
        "binary": tn.BinaryCfg(),
        **{f"hprobe_p{p:.2f}": tn.HybridProbingCfg(persist_s=p) for p in (0.0, 0.06, 0.1, 0.16, 0.25)},
    },
'''
anchor = '    "ws6c": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6f + anchor, 1)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(
    anchor2,
    '    "ws6f": ["rare_short", "rare_mid", "rare_8", "false_alarm"],\n'
    '    "ws6g": ["calm", "push_train", "payload", "steps", "relax"],\n' + anchor2,
    1,
)
old = '{"ws6b": "ws6a", "ws6d": "ws6c", "ws6e": "ws6c"}'
assert s.count(old) == 1
s = s.replace(old, '{"ws6b": "ws6a", "ws6d": "ws6c", "ws6e": "ws6c", "ws6g": "ws6f"}', 1)
sc.write_text(s)
print("patched 3")
