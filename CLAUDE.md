## Remote GPU machines (Stanford ASL)

Training and evaluation can run on these shared lab machines as well as the local PC. When a job is big, or several jobs can run at once, split the work across them.

| Alias           | GPUs           | Scheduler | Work dir               |
|-----------------|----------------|-----------|------------------------|
| `asl-andromeda` | 1x RTX 5090    | none      | `~`                    |
| `asl-vega`      | 2x RTX 4090    | none      | `/mnt/Storage1/andreg` |
| `asl-vulcan`    | 4 GPUs, 1 node | Slurm     | `~`                    |

- Connect with the alias only (`ssh asl-vega`, `rsync -avz ./data/ asl-vega:/mnt/Storage1/andreg/data/`). Hosts, users and keys are set in `~/.ssh/config.d/asl`, so don't pass `-i` or a user name.
- You can only reach the machines over the Stanford VPN. If a connection times out, the VPN is probably down: tell the user instead of retrying.
- Other people use these machines too. Never kill, renice or requeue a job or process you didn't start. Ask before deleting any file you didn't create.
- The root disks are 95-97% full on all three. Keep checkpoints and logs small and clean up your own scratch files.
- Vega has a separate data disk, `/mnt/Storage1`, with our own folder `/mnt/Storage1/andreg`. Keep everything on Vega there: repos, venvs, caches and `TMPDIR`. Never write to Vega's home dir or root disk.
- Run long jobs in `tmux` or with `nohup` so they survive disconnects, and write logs to a file you can check later.
- Don't use `sudo`, install system packages or change anything in `~/.ssh`. Put Python dependencies in a virtual environment in your work dir.

### Andromeda and Vega (no scheduler)

- Before starting a job, run `nvidia-smi` and use only GPUs that are idle. Pin your GPU with `CUDA_VISIBLE_DEVICES`.
- You may use every idle GPU, but don't take one that someone else is using.

### Vulcan (Slurm cluster: be conservative)

- The login shell can't see the GPUs. Run all GPU work through Slurm (`sbatch`, or `srun` for short tests), never directly on the login node. The partition is `gpu`, with a 2-day time limit.
- Use **1 GPU per job by default** (`--gres=gpu:1`). Use 2 GPUs only when it really helps, and never more than 2 at once across all your jobs.
- Always leave at least one GPU free for someone else. Check `squeue` and `sinfo` first. If your job would take the last free GPU, wait or run it on another machine.
- Don't flood the queue. Keep at most one or two of your jobs pending at a time, and set a realistic `--time` instead of the 2-day maximum.
