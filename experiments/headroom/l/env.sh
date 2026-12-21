# Source at the top of every Euler job: `source experiments/headroom/euler/env.sh` from the repo root.
# The repo and its .venv live in /cluster/project/rsl/$USER/<repo>; caches in scratch; results as tars in work.
module load eth_proxy  # internet from compute nodes
export PATH=/cluster/project/rsl/$USER/bin:$PATH  # uv
export UV_CACHE_DIR=/cluster/scratch/$USER/cache/uv
export UV_PYTHON_INSTALL_DIR=/cluster/project/rsl/$USER/uv-python
export UV_LINK_MODE=copy  # cache and .venv are on different filesystems
export XDG_CACHE_HOME=/cluster/scratch/$USER/cache  # warp kernels, omniverse
export GIT_CONFIG_GLOBAL=/dev/null  # the dotfiles' zdiff3 breaks Euler's git 2.34
export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export HEADROOM_WORK=/cluster/work/rsl/$USER/headroom
