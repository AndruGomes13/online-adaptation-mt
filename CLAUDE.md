## Remote GPU machines

Training and evaluation can run on the machines below as well as the local PC. When a job is big, or several jobs can run at once, split the work across them.

Run `scripts/gpuavail` first: it checks every machine below in parallel and lists free GPU memory, utilization, free CPU/RAM/disk and which hosts are unreachable (`--json` for machine-readable output, `--min-mem GB` to filter).

**Preferred: `genesis-pc-ts`** (the user's own PC, 1x RTX 5090). Always fill it before using the ASL machines. It is sometimes down; if so, use the ASL machines below.

### Back up work on remote machines

When you change code on a remote machine (`genesis-pc-ts` or any ASL machine), commit it and push it to GitHub so it survives if the machine or disk goes away.

- Use a branch named `temp/<host>/<topic>`, e.g. `temp/asl-vega/mpm-warmstart`. WIP commits and force-pushes are fine on these branches.
- Commit and push before launching each job, and put the commit hash in the job's log. Push from your SSH session: background jobs have no forwarded SSH agent and can't push.
- Optional: add a `Claude-Session: <id>` line to the commit message and the job's log, so the session can be found later with `claude --resume <id>`. The id is in `$CLAUDE_CODE_SESSION_ID` on the local machine only, so expand it there, not on the remote.
- Push code only: no checkpoints, logs or results.
- Never open a PR from a `temp/` branch. Move the work to a proper branch, and delete the temp branch once it's merged.

### Stanford ASL machines (shared)

| Alias           | GPUs           | Scheduler | Work dir               |
|-----------------|----------------|-----------|------------------------|
| `asl-andromeda` | 1x RTX 5090    | none      | `~`                    |
| `asl-vega`      | 2x RTX 4090    | none      | `/mnt/Storage1/andreg` |
| `asl-vulcan`    | 4 GPUs, 1 node | Slurm     | `~`                    |

**Use the three machines above first.** Fall back to these only when none of them has an idle GPU (or a free Slurm GPU on Vulcan) for the job. None has a scheduler, and the work dir on each is `~`:

| Alias           | GPUs                        | CPU / RAM          | Notes |
|-----------------|-----------------------------|--------------------|-------|
| `asl-voyager`   | 2x RTX 5090 (32 GB)         | 32 cores / 123 GB  | Root disk 97% full. |
| `asl-telesto`   | 1x RTX 5090 (32 GB)         | 32 cores / 123 GB  | |
| `asl-virgo`     | 1x RTX PRO 6000 (96 GB)     | 48 cores / 251 GB  | GPU1 is a 2 GB T400 display card: use only GPU0. |
| `asl-maven`     | 1x RTX 5090 (32 GB)         | 24 cores / 62 GB   | CPUs often near fully loaded by others. Root disk 98% full. |
| `asl-curiosity` | 1x RTX 5070 Ti (16 GB)      | 16 cores / 30 GB   | Small jobs only. |
| `asl-spirit`    | 1x RTX 5070 Ti (16 GB)      | 16 cores / 30 GB   | Small jobs only. Root disk 96% full. |
| `asl-kuiper`    | unknown                     | 24 cores / 61 GB   | GPU driver broken as of 2026-12-11 (`nvidia-smi`: driver/library version mismatch). Skip it until `nvidia-smi` works. |

The other mounted disks on some of these (`/home/shared_data/ssd` on Telesto, `/mnt/data` on Virgo, `/datasets` on Spirit) belong to other people: don't write to them.

- Connect with the alias only (`ssh asl-vega`, `rsync -avz ./data/ asl-vega:/mnt/Storage1/andreg/data/`). Hosts, users and keys are set in `~/.ssh/config.d/asl`, so don't pass `-i` or a user name.
- You can only reach the machines over the Stanford VPN. If a connection times out, the VPN is probably down: tell the user instead of retrying.
- Other people use these machines too. Never kill, renice or requeue a job or process you didn't start. Ask before deleting any file you didn't create.
- Most root disks are 95-98% full (Telesto, Curiosity and Virgo have more room). Keep checkpoints and logs small and clean up your own scratch files.
- Vega has a separate data disk, `/mnt/Storage1`, with our own folder `/mnt/Storage1/andreg`. Keep everything on Vega there: repos, venvs, caches and `TMPDIR`. Never write to Vega's home dir or root disk.
- Run long jobs in `tmux` or with `nohup` so they survive disconnects, and write logs to a file you can check later.
- Don't use `sudo`, install system packages or change anything in `~/.ssh`. Put Python dependencies in a virtual environment in your work dir.

#### ASL machines without a scheduler (all except Vulcan)

- Before starting a job, run `nvidia-smi` and use only GPUs that are idle. Pin your GPU with `CUDA_VISIBLE_DEVICES`.
- You may use every idle GPU, but don't take one that someone else is using.
- Exception: if no idle GPU is free anywhere and someone's job uses only a small part of a GPU, you may share it, as long as your job fits in the remaining memory.
- If someone starts a job on a GPU you are already using, keep yours running too: don't kill or move your job because of them, and never kill theirs.

#### Vulcan (Slurm cluster: be conservative)

- The login shell can't see the GPUs. Run all GPU work through Slurm (`sbatch`, or `srun` for short tests), never directly on the login node. The partition is `gpu`, with a 2-day time limit.
- Use **1 GPU per job by default** (`--gres=gpu:1`). Use 2 GPUs only when it really helps, and never more than 2 at once across all your jobs.
- Always leave at least one GPU free for someone else. Check `squeue` and `sinfo` first. If your job would take the last free GPU, wait or run it on another machine.
- Don't flood the queue. Keep at most one or two of your jobs pending at a time, and set a realistic `--time` instead of the 2-day maximum.
