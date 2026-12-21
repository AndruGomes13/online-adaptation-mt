# Running this repo on ETH Euler

First jobs of this repo on Euler, 2026-12-21 (Euler clock). Everything below was run, except where it says "open".
Read the `eth-euler` skill first; this file only adds what is specific to this repo.

## What works

| Step | Result |
|---|---|
| Clone | `git clone` over the forwarded SSH agent works on the login node. The dotfiles' `merge.conflictstyle=zdiff3` breaks Euler's git 2.34 (submodule checkout, pull): run git with `GIT_CONFIG_GLOBAL=/dev/null` (`env.sh` sets it). |
| `uv` | Not installed on Euler. The binary is in `/cluster/project/rsl/agoncalve/bin` (0.14.0); `env.sh` puts it on `PATH`. |
| Install | `uv sync --frozen` inside a job (`install.sbatch`): **137 s**, `.venv` 11 GB and 78k files, in the repo under `/cluster/project/rsl/$USER`. The uv cache (12 GB) and the Warp kernel cache are in `/cluster/scratch/$USER/cache`. |
| Newton (MuJoCo-Warp) | Works. The first process compiles the Warp kernels: the first tiles eval took 445 s, later ones are cached. |
| PhysX (`ovphysx`, kitless) | Works: rough tiles 101 s, slab 68 s. No display, Vulkan or Kit needed. |
| Training | 4,096 robots on the snow arena: 47k steps/s, 2.1 s per iteration, so 1,500 iterations take about 55 min. |

## The one restriction: `rtx_pro_4500_blackwell`

The lock file pins `torch 2.11.0+cu130`, which needs a CUDA 13 driver. The `rtx_pro_4500_blackwell` nodes (partition
`cuda13pr`, 32 GB, 40 GPUs, usually 25 to 30 free) have driver 580.196 and are the only model verified. The skill
says the RTX 2080 Ti, 3090, 4090 and Quadro 6000 nodes are not CUDA 13 builds; nobody has tried them with this
environment. The 96 GB `rtx_pro_6000` is in the same partition but was full. So every job uses
`--gpus=rtx_pro_4500_blackwell:1`. Jobs started within seconds at 05:00 to 06:00 Zurich time.

## Job scripts (`experiments/headroom/euler/`)

Submit from the repo root on a login node, after `mkdir -p logs/euler`. Check `squeue -u $USER` first: the team may
have 3 jobs at once, running plus pending (K two, L one).

```bash
cd /cluster/project/rsl/$USER/oamt-headroom-<track>
sbatch experiments/headroom/euler/install.sbatch                       # once per checkout
sbatch --time=01:00:00 experiments/headroom/euler/bench.sbatch <manifest.yaml> <eval seed> '<pattern>' ...
sbatch experiments/headroom/euler/run.sbatch <any resumable script> [args]
```

- `env.sh`: the proxy module, `uv`, the caches, `OMNI_KIT_ACCEPT_EULA`. Source it first in every job.
- `bench.sbatch`: `experiments/benchmark/run.py` for a manifest and condition patterns; it skips results that
  exist, so a resubmission continues. Results stay in `logs/benchmark/v3` in the repo and go as one tar to
  `/cluster/work/rsl/$USER/headroom`.
- `run.sbatch` with `experiments/headroom/train.sh <run name> <last iteration> <task> [oamt-train args]`: a training
  run that a later call continues from its newest checkpoint.
- All request 8 CPUs, 4 to 6 GB per CPU (an eval peaked at 6.5 GB of RAM), one GPU and at most 4 h.

For another track: clone into `/cluster/project/rsl/$USER/oamt-headroom-<track>`, run `install.sbatch` there (about
3 min with the warm uv cache). `uv` and the caches are shared; the `.venv` is per checkout.

## Checkpoints

Euler cannot reach the lab machines. Checkpoints go lab machine → Mac (`rsync`) → Euler as a tar in
`/cluster/work/rsl/agoncalve/headroom/` (`ck-rough.tar`, `ck-k2.tar`), unpacked into `logs/ck` of the checkout.
Uploading from the Mac ran at about 0.3 MB/s: 60 MB took 5 min. Build tars on the Mac with `tar --no-xattrs`.

## Smoke eval and the comparison with a lab machine

Random-friction RMA student (exported SHA256 `2610de43...`), eval seed 8101, job 25474554, 12.5 min in total.

| Condition | Episodes | Falls | Speed error [m/s] | COT | Wall time on Euler |
|---|---|---|---|---|---|
| `tiles_newton` | 800 | 0.5% | 0.113 | 0.85 | 445 s (kernel compile) |
| `tiles_physx` | 800 | 0.4% | 0.110 | 0.83 | 101 s |
| `paths_snow` (Newton) | 40 | 7.5%, 85% finished | 0.230 | 1.47 | 132 s |
| `friction_0.8` (PhysX slab) | 96 | 0% | 0.106 | 0.77 | 68 s |

The same code, checkpoint and seed on Kuiper (RTX 4070 Ti, 2026-12-20):

| Condition | Falls, Euler / Kuiper | Speed error, Euler / Kuiper | COT, Euler / Kuiper | Wall time on Kuiper |
|---|---|---|---|---|
| `tiles_newton` | 0.50% / 0.38% | 0.113 / 0.114 | 0.851 / 0.851 | 28 s |
| `tiles_physx` | 0.38% / 0.25% | 0.110 / 0.112 | 0.831 / 0.831 | 20 s |
| `paths_snow` | 7.5% / 2.5% (finished 85% / 87.5%) | 0.230 / 0.217 | 1.47 / 1.46 | 36 s |
| `friction_0.8` | 0% / 0% | 0.106 / 0.105 | 0.774 / 0.775 | 27 s |

The results are not bit-identical across GPU models, but agree within the evaluation's noise (paths: 3 against 1
fall of 40). So Euler numbers can go in one table with lab numbers; compare policies within one host and seed where
the difference is small. Both also agree with the numbers recorded earlier for this checkpoint (tiles 0.107 to 0.116).

An eval takes 3 to 5 times longer on Euler than on a 4070 Ti. Most of that is start-up (imports from the network
file system), not simulation: training throughput is fine. Prefer Euler for training and for long evals.

## What failed or cost time

- zdiff3 (above).
- `git pull` in the checkout while a job runs changes the code under the job: the slab eval of the smoke job ran at a
  later commit than the first three, and later jobs hit "Stale file handle" errors. Update the checkout only with
  `experiments/headroom/euler/sync.sh`, which refuses while a job is queued or running from it; put everything a job
  needs (manifest entries, scripts) in the commit before submitting.
- Voyager, meant as the lab comparison host, has no working CUDA at the moment (error 999, GPU 1 off the bus).
- zsh on the Mac: `$H:repos/...` applies the `:r` modifier to `$H`. Write `${H}:repos/...`.
