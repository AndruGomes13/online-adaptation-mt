"""Eighth peer-check patch: record every robot's policy observation and the lane friction under it (RECORD=<npz>)."""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
old = "            term.set_eps(new_eps)\n"
assert s.count(old) == 1
new = old + """            if _REC is not None:  # CHECK PATCH 8: record obs + friction under the robot
                import numpy as np  # noqa: PLC0415
                from oamt.safe_eps.lane import REGIMES  # noqa: PLC0415

                edges = np.cumsum([seg[1] for seg in REGIMES])
                x = (robot.data.root_pos_w.torch[:, 0] - x0 + START).cpu().numpy()
                k = np.clip(np.searchsorted(edges, x), 0, len(REGIMES) - 1)
                _REC["obs"].append(obs["policy"][:, :-1].half().cpu().numpy())
                _REC["mu"].append(np.array([REGIMES[i][4] for i in k], dtype=np.float16))
                _REC["seg"].append(k.astype(np.int8))
                _REC["alive"].append(going.cpu().numpy())
                _REC["eps"].append(applied.half().cpu().numpy())
"""
s = s.replace(old, new, 1)
# set up the recorder at module level and save it at the end
anchor = "app = cyclopts.App(help=__doc__)\n"
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    anchor
    + 'import os as _os\n_REC = {k: [] for k in ("obs", "mu", "seg", "alive", "eps")} if _os.environ.get("RECORD") else None\n',
    1,
)
old2 = "        env.close()\n"
assert s.count(old2) >= 1
s = s.replace(
    old2,
    "        if _REC is not None:\n"
    "            import numpy as np  # noqa: PLC0415\n\n"
    "            np.savez_compressed(_os.environ['RECORD'], block_tuner=np.array([blocks[int(b)][1] for b in block_of.tolist()]),"
    " block_scen=np.array([blocks[int(b)][0] for b in block_of.tolist()]), **{k: np.stack(v) for k, v in _REC.items()})\n"
    + old2,
    1,
)
sc.write_text(s)
print("patched 8")
