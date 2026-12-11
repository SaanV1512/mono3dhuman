#!/usr/bin/env bash
# Builds everything Stage 1 needs on Colab / Kaggle (or any Linux machine with an NVIDIA GPU):
#   micromamba -> conda env (Python 3.8, PyTorch 1.13, CUDA 11.6) -> ECON at a pinned commit
#   -> PyTorch3D 0.7.2 -> ECON's C extensions -> small ECON patches -> sanity checks.
#
# The notebook kernel keeps its own Python; ECON and all our scripts run inside this env
# through `micromamba run`, so Colab's / Kaggle's newer Python does not matter.
#
# Usage: bash scripts/setup_env.sh            (re-running skips finished steps)
# Env vars: MAMBA_ROOT_PREFIX (/opt/mamba)  WORK (<repo>/work)  SAPIENS (off|0.3b|0.6b|1b|2b)

set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$REPO/work}"
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/opt/mamba}"
ENV_PREFIX="${ENV_PREFIX:-$MAMBA_ROOT_PREFIX/envs/econ}"
MP_PREFIX="${MP_PREFIX:-$MAMBA_ROOT_PREFIX/envs/mp}"
ECON_DIR="${ECON_DIR:-$WORK/ECON}"
ECON_COMMIT="d8f4e8b7171e30868acd94a1d1f6fcc1238e3e32"   # ECON master, 2024-09-17
SAPIENS="${SAPIENS:-off}"
# T4 = 7.5, P100 = 6.0, V100 = 7.0, A100 = 8.0, L4/A10 run sm_86 code
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0;7.0;7.5;8.0;8.6+PTX}"
export MAX_JOBS="${MAX_JOBS:-4}"
# Notebook kernels export MPLBACKEND=module://matplotlib_inline...; plain envs without
# matplotlib-inline reject it on import, so use a headless backend for everything here.
export MPLBACKEND=Agg

MM="$MAMBA_ROOT_PREFIX/bin/micromamba"
RUN=("$MM" run -p "$ENV_PREFIX")
PIP=("${RUN[@]}" python -m pip install --no-cache-dir -c "$REPO/env/pip-constraints.txt")

step() { printf '\n\033[1;34m=== %s ===\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[!] %s\033[0m\n' "$*"; }
SUDO=""; [[ $EUID -ne 0 ]] && SUDO="sudo"
# run a Python snippet from stdin inside the env (written to a file: `micromamba run` may not forward stdin)
pyrun() { local f; f="$(mktemp --suffix=.py)"; cat > "$f"; "${RUN[@]}" python "$f"; local rc=$?; rm -f "$f"; return $rc; }

step "0. GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
  echo "No NVIDIA GPU visible. On Colab: Runtime > Change runtime type > GPU. On Kaggle: Settings > Accelerator > GPU."; exit 1; }

step "1. System packages"
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq git wget curl unzip bzip2 zstd build-essential libeigen3-dev ffmpeg \
  libgl1 libegl1 libglib2.0-0 libsm6 libxext6 >/dev/null

step "2. micromamba"
if [[ ! -x "$MM" ]]; then
  mkdir -p "$MAMBA_ROOT_PREFIX"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$MAMBA_ROOT_PREFIX" bin/micromamba
fi
"$MM" --version

step "3. ECON @ ${ECON_COMMIT:0:8}"
mkdir -p "$WORK"
if [[ ! -d "$ECON_DIR/.git" ]]; then
  git clone https://github.com/YuliangXiu/ECON.git "$ECON_DIR"
fi
git -C "$ECON_DIR" fetch -q origin "$ECON_COMMIT" 2>/dev/null || true
git -C "$ECON_DIR" checkout -q "$ECON_COMMIT"

step "4. Conda env at $ENV_PREFIX"
if [[ -x "$ENV_PREFIX/bin/python" ]]; then
  echo "Env exists, skipping."
else
  if ! "$MM" create -y -p "$ENV_PREFIX" -f "$REPO/env/environment.yml"; then
    warn "Pinned env could not be solved; falling back to ECON's environment.yaml (without 'defaults')."
    sed '/^[[:space:]]*- defaults[[:space:]]*$/d' "$ECON_DIR/environment.yaml" > "$WORK/econ_env_nodefaults.yaml"
    "$MM" create -y -p "$ENV_PREFIX" -f "$WORK/econ_env_nodefaults.yaml"
  fi
fi
# Keep later installs (PyTorch3D etc.) from pulling MKL >= 2024.1 or numpy >= 1.24 back in.
mkdir -p "$ENV_PREFIX/conda-meta"
printf 'mkl <2024.1\nnumpy 1.23.5\n' > "$ENV_PREFIX/conda-meta/pinned"
if ! "${RUN[@]}" python -c "import torch" >/dev/null 2>&1; then
  warn "torch import failed; pinning MKL < 2024.1 and numpy 1.23.5 in the env."
  "$MM" install -y -p "$ENV_PREFIX" -c pytorch -c nvidia -c conda-forge \
    "mkl<2024.1" "numpy=1.23.5" "pytorch=1.13.0" "torchvision=0.14.0" "pytorch-cuda=11.6"
fi
pyrun <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch in the env cannot see the GPU"
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
PY

step "5. pip packages (ECON requirements + our scripts' extras)"
"${PIP[@]}" -r "$ECON_DIR/requirements.txt"
"${PIP[@]}" smplx==0.1.28 pandas pyyaml tabulate
# fast ray casting for trimesh 4 (normal renders / normal metric); optional
"${PIP[@]}" embreex || warn "embreex not installed; renders use the slower ray caster"

step "6. PyTorch3D 0.7.2"
if "${RUN[@]}" python -c "import pytorch3d" >/dev/null 2>&1; then
  echo "Already installed."
elif "$MM" install -y -p "$ENV_PREFIX" -c pytorch3d -c pytorch -c nvidia -c conda-forge \
        "pytorch3d=0.7.2" "pytorch=1.13.0" "pytorch-cuda=11.6" "torchvision=0.14.0"; then
  echo "Installed prebuilt PyTorch3D."
else
  warn "No prebuilt PyTorch3D; compiling from source (20-40 min)."
  "$MM" install -y -p "$ENV_PREFIX" -c "nvidia/label/cuda-11.6.2" cuda-nvcc cuda-cudart-dev cuda-libraries-dev
  CUDA_HOME="$ENV_PREFIX" CUB_HOME="$ENV_PREFIX/include" FORCE_CUDA=1 \
    "${PIP[@]}" --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.2"
fi

step "7. ECON C extensions (libmesh, libvoxelize)"
for d in libmesh libvoxelize; do
  (cd "$ECON_DIR/lib/common/$d" && "${RUN[@]}" python setup.py build_ext --inplace >/dev/null)
  echo "built $d"
done

step "7b. MediaPipe env (Python 3.11, mediapipe 0.10.21) at $MP_PREFIX"
# No MediaPipe release on PyPI works on ECON's Python 3.8 and still has the Holistic API,
# so ECON calls it in this small separate env (see scripts/mp_keypoints.py).
if ! "$MP_PREFIX/bin/python" -c "import mediapipe as mp; mp.solutions.holistic" >/dev/null 2>&1; then
  "$MM" create -y -p "$MP_PREFIX" -c conda-forge python=3.11 pip
  "$MP_PREFIX/bin/python" -m pip install --no-cache-dir "mediapipe==0.10.21" "numpy<2"
fi
"$MP_PREFIX/bin/python" -c "import mediapipe as mp; mp.solutions.holistic; print('mediapipe', mp.__version__, 'ok')"

step "8. ECON patches (Sapiens: $SAPIENS)"
"${RUN[@]}" python "$REPO/scripts/patch_econ.py" --econ "$ECON_DIR" --sapiens "$SAPIENS" \
  --mp-python "$MP_PREFIX/bin/python"

step "9. Sanity checks"
pyrun <<'PY'
import torch, pytorch3d, cupy, trimesh, smplx
from pytorch3d import _C
import cupyx.scipy.sparse as sp
from cupyx.scipy.sparse.linalg import cg
# a tiny sparse solve exercises the same cupy path ECON's normal integration uses
A = sp.identity(4, format="csr", dtype=cupy.float32) * 2.0
x, info = cg(A, cupy.ones(4, dtype=cupy.float32))
assert info == 0 and abs(float(x.sum()) - 2.0) < 1e-4
# the CUDA kernel our metrics and ECON's evaluator use
pts = torch.rand(8, 3, device="cuda"); tris = torch.rand(4, 3, 3, device="cuda")
_C.point_face_dist_forward(pts, torch.tensor([0], device="cuda"), tris,
                           torch.tensor([0], device="cuda"), 8, 5e-3)
try:
    import pyembree  # noqa: F401
    emb = "yes"
except ImportError:
    emb = "no (normal metric falls back to a slower ray caster)"
free, total = torch.cuda.mem_get_info()
print(f"torch {torch.__version__} | pytorch3d {pytorch3d.__version__} | cupy {cupy.__version__} | "
      f"trimesh {trimesh.__version__} | smplx ok | embree {emb}")
print(f"GPU {torch.cuda.get_device_name(0)}: {free/2**30:.1f} / {total/2**30:.1f} GB free")
PY

step "10. Record exact versions"
mkdir -p "$WORK/env_lock"
"$MM" env export -p "$ENV_PREFIX" > "$WORK/env_lock/environment.lock.yml" || true
"${RUN[@]}" python -m pip freeze > "$WORK/env_lock/requirements.lock.txt"
echo "ECON commit: $(git -C "$ECON_DIR" rev-parse HEAD)" > "$WORK/env_lock/econ_commit.txt"
echo "Saved to $WORK/env_lock/"

step "Done"
echo "Run things with:  $MM run -p $ENV_PREFIX python ...   (ECON is in $ECON_DIR)"
