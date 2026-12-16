# Before raising Newton or Isaac Lab

Workarounds to drop once the installed version has the fix. Pinned now: Newton 1.6.1, Isaac Lab 3.0.0. Delete a row
when its workaround is gone; add one with every new workaround.

## Newton

| Workaround | Where | Fixed by | Then |
|---|---|---|---|
| Contact damping correction | `NEWTON_5766_FIXED` in `src/oamt/terrain/mujoco_contacts.py` | newton#5766, open | Set it to `True`. **Nothing fails if you forget: the damping is corrected twice.** |
| Single-env reset patch on the shared MPM grid | `_validate_reset_on_shared_grid` in `src/oamt/sand/mpm.py` | newton#6017, merged 2026-12-15, after 1.9.0 | Delete the patch, its version check and the warning, which would be wrong. Run `tests/test_mpm_reset_sim.py`. |
| One MPM step per rigid step | `substeps=1` in `src/oamt/sand/mpm.py` | newton#5622 (issue newton#5517), merged 2026-12-07, not in 1.9.0 | More substeps become possible. |
| Shared MPM grid, as per-world grids weaken the sand | `separate_worlds=False` in `src/oamt/sand/mpm.py` | 1.9.0 | `separate_worlds=True` becomes possible. Compare the sand's force with 1 and 4 envs on a GPU first: only checked on CPU. |

A Newton version other than 1.6.1 and 1.9.0 does not get the reset patch. If it lacks newton#6017 too, read its
`_validate_reset_warmstart_fields` and add it to the version check.

## Isaac Lab

| Workaround | Where | Then |
|---|---|---|
| Own runner factory, as 3.0.0's only builds the two stock runners | `create_rsl_rl_runner` in `src/oamt/cli/_rsl_rl.py` | Use Isaac Lab's. |
| rsl_rl 5 model configs rewritten for rsl_rl 6 | `handle_deprecated_rsl_rl_cfg` in `src/oamt/cli/{eval,rwm,strip}.py` | Delete the calls. |
| rsl_rl 6.0.0 forced over the pinned 5.5.1 | `override-dependencies` in `pyproject.toml` | Delete the override. |
| PPO's checkpoint selection replaced for the world model | `load` in `src/oamt/rwm/algorithms/mbpo_ppo.py` | Delete the `elif`; 3.1 passes the right one. |
| Private lattice function | `_generate_grid_particles` in `src/oamt/sand/mpm.py` | Use a public one if there is one; main had none at 43559e4. |
