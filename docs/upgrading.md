# Before raising Newton or Isaac Lab

Workarounds to drop once the installed version has the fix. Pinned now: Newton 1.9.0, Isaac Lab main 43559e4. Delete a
row when its workaround is gone; add one with every new workaround.

## Newton

| Workaround | Where | Fixed by | Then |
|---|---|---|---|
| Contact damping correction | `NEWTON_5766_FIXED` in `src/oamt/terrain/mujoco_contacts.py` | newton#5766, open | Set it to `True`. **Nothing fails if you forget: the damping is corrected twice.** |
| Four MuJoCo-Warp substeps for the G1 | `stable_hands_on_newton` in `src/oamt/tasks/g1/rwm.py` | MuJoCo-Warp after 4.1, not reported | Back to Isaac Lab's two if the G1's fingers stay bounded at 2.5 ms. |
| One MPM step per rigid step | `substeps=1` in `src/oamt/sand/mpm.py` | newton#5622 (issue newton#5517), merged 2026-12-07, not in 1.9.0 | More substeps become possible. |

The MPM sand changes with its solver: run `oamt-calibrate record` before and after, and compare the sinkages.

## Isaac Lab

| Workaround | Where | Then |
|---|---|---|
| Isaac Lab main as a submodule, as no release supports Newton 1.8 or later | `third_party/IsaacLab`, `[tool.uv.sources]` in `pyproject.toml` | Install the release that pins Newton 1.9 or later, probably 3.1. |
| Private lattice function | `_generate_grid_particles` in `src/oamt/sand/mpm.py` | Use a public one if there is one; main had none at 43559e4. |
