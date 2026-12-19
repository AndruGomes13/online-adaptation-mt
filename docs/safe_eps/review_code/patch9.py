"""Ninth peer-check patch: a learned low-friction gate (LEARNED_GATE=<detector.pt>) on hybrid probing, set ws6k.

Tuners labelled `learned_gate` are HybridProbing (0.16 s persistence) with eps capped at 0 while the detector (0.5 s of
the policy observation -> P(friction < 0.5)) has said "low" for 0.1 s in a row; the gate opens after 0.5 s of "not low".
"""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
old = "            for t_, idx, label in tuners:  # CHECK PATCH 7: ground-aware gate\n"
assert s.count(old) == 1
new = """            if _DET is not None:  # CHECK PATCH 9: learned low-friction gate
                _DET["buf"] = torch.roll(_DET["buf"], -1, dims=1)
                _DET["buf"][:, -1] = obs["policy"][:, _DET["keep"]].float()
                _DET["filled"] += 1
                with torch.no_grad():
                    p = _DET["model"](_DET["buf"])
                low = (p > 0.5) & (_DET["filled"] >= _DET["W"])
                _DET["on_n"] = torch.where(low, _DET["on_n"] + 1, torch.zeros_like(_DET["on_n"]))
                _DET["off_n"] = torch.where(low, torch.zeros_like(_DET["off_n"]), _DET["off_n"] + 1)
                _DET["gate"] = (_DET["gate"] | (_DET["on_n"] >= 5)) & (_DET["off_n"] < 25)
                for t_, idx, label in tuners:
                    if label == "learned_gate":
                        new_eps[idx] = torch.where(_DET["gate"][idx], torch.zeros_like(new_eps[idx]), new_eps[idx])
                        _DET["gated_steps"] += int(_DET["gate"][idx].sum())
"""
s = s.replace(old, new + old, 1)
# build the detector once the env exists (after RobotSignals is made)
old2 = "        signals = RobotSignals(base)\n"
assert s.count(old2) == 1
s = s.replace(
    old2,
    old2
    + """        _DET = None
        if _os.environ.get("LEARNED_GATE"):
            import sys as _sys  # noqa: PLC0415

            _sys.path.insert(0, str(Path(_os.environ["LEARNED_GATE"]).parent))
            from train_detector import Det  # noqa: PLC0415

            _ck = torch.load(_os.environ["LEARNED_GATE"], weights_only=False, map_location=dev)
            _keep = torch.tensor(_ck["keep"], device=dev)
            _m = Det(len(_ck["keep"]), torch.zeros(len(_ck["keep"])), torch.ones(len(_ck["keep"]))).to(dev)
            _m.load_state_dict(_ck["state"])
            _m.eval()
            _DET = {"model": _m, "keep": _keep, "W": _ck["W"], "buf": torch.zeros(n, _ck["W"], len(_ck["keep"]), device=dev),
                    "filled": 0, "on_n": torch.zeros(n, device=dev), "off_n": torch.zeros(n, device=dev),
                    "gate": torch.zeros(n, dtype=torch.bool, device=dev), "gated_steps": 0}
""",
    1,
)
ws6k = '''    "ws6k": {
        "fixed0.00": 0.0,
        "fixed1.00": 1.0,
        "hprobe_p0.16": tn.HybridProbingCfg(persist_s=0.16),
        "ground_0.0": tn.HybridProbingCfg(persist_s=0.16),
        "learned_gate": tn.HybridProbingCfg(persist_s=0.16),
    },
'''
anchor = '    "ws6c": {\n'
assert s.count(anchor) == 1
s = s.replace(anchor, ws6k + anchor, 1)
anchor2 = '    "ws4": ["relax"],'
s = s.replace(anchor2, '    "ws6k": ["terrain", "terrain_push"],\n' + anchor2, 1)
sc.write_text(s)
print("patched 9")
