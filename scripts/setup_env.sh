#!/usr/bin/env bash
# Create or repair the named Conda environments. No evaluation data is downloaded.
set -euo pipefail
cd "$(dirname "$0")/.."
backend="${1:-}"
if [[ "$backend" == vlm3r || "$backend" == all ]]; then
  command -v "${CXX:-g++}" >/dev/null || { echo "CUT3R needs a C++ compiler (e.g. g++ 11)." >&2; exit 1; }
fi
case "$backend" in
  all)
    bash scripts/setup_env.sh gs_reasoner
    bash scripts/setup_env.sh vlm3r
    exit 0
    ;;
  gs_reasoner)
    env_name=coverprune-gs
    cuda=cu124
    torch_version=2.4.0
    vision_version=0.19.0
    flash_version=2.8.3
    wheel=flash_attn-2.8.3+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
    sha256=8c44e8ec694edcd9e6eb71316d164a7efa4151e45a2a52f2835f5ef673f405a0
    ;;
  vlm3r)
    env_name=coverprune-vlm3r
    cuda=cu121
    torch_version=2.1.1
    vision_version=0.16.1
    flash_version=2.7.1.post1
    wheel=flash_attn-2.7.1.post1+cu12torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
    sha256=99efac83985689b36535a5903d0e60740b10c1a1a669f2bada97bdcb78ccbd7a
    ;;
  *)
    echo 'Usage: bash scripts/setup_env.sh gs_reasoner|vlm3r|all' >&2
    exit 2
    ;;
esac

if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
  echo "The pinned CUDA wheels require Linux x86_64." >&2
  exit 1
fi
command -v conda >/dev/null || { echo "Install Conda and add it to PATH first." >&2; exit 1; }

echo "Setting up $env_name (PyTorch $torch_version+$cuda, FlashAttention $flash_version)"
export PYTHONNOUSERSITE=1
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk -v name="$env_name" '$1 == name { found=1 } END { exit !found }'; then
  conda env update -n "$env_name" -f "environments/$backend.yml"
else
  conda env create -f "environments/$backend.yml"
fi
conda activate "$env_name"
python -m pip install "torch==$torch_version+$cuda" "torchvision==$vision_version+$cuda" \
  --index-url "https://download.pytorch.org/whl/$cuda"
python -m pip install -r "environments/$backend.txt"
if [[ "$backend" == gs_reasoner ]]; then
  python -m pip install --only-binary=:all: torch-scatter==2.1.2+pt24cu124 \
    --find-links "https://data.pyg.org/whl/torch-$torch_version+$cuda.html"
fi
# pip otherwise fetches direct URLs again on every retry. Match the wheel hash
# recorded by pip, since the same release has several incompatible CUDA builds.
if python - "$sha256" <<'PY'
import json
import sys
from importlib.metadata import PackageNotFoundError, distribution

try:
    source = distribution("flash-attn").read_text("direct_url.json")
except PackageNotFoundError:
    sys.exit(1)
hashes = json.loads(source or "{}").get("archive_info", {}).get("hashes", {})
sys.exit(hashes.get("sha256") != sys.argv[1])
PY
then
  echo "Reusing FlashAttention $flash_version (matching wheel SHA-256)"
else
  release="https://github.com/Dao-AILab/flash-attention/releases/download/v$flash_version"
  python -m pip install --no-deps --force-reinstall "$release/$wheel#sha256=$sha256"
fi
python -m pip check

if [[ "$backend" == vlm3r ]]; then
  root="${CUT3R_ROOT:-third_party/CUT3R}"
  revision=51244364af3566d6473559f71a81b4accc75c424
  if [[ ! -e "$root" && ! -L "$root" ]]; then
    git clone https://github.com/Jian-Zhang-3DV/CUT3R.git "$root"
    git -C "$root" checkout --detach "$revision"
  elif [[ -e "$root/.git" && "$(git -C "$root" rev-parse HEAD)" != "$revision" ]]; then
    echo "Existing CUT3R checkout differs from $revision. Set CUT3R_ROOT to a fresh path." >&2
    exit 1
  fi
  extension="$root/src/croco/models/curope"
  if [[ ! -f "$extension/setup.py" ]]; then
    echo "Expected CUT3R source under $root/src. Check CUT3R_ROOT." >&2
    exit 1
  fi
  export CUDA_HOME="$CONDA_PREFIX"
  export MAX_JOBS="${MAX_JOBS:-2}"
  # A GPU may be visible only on the compute node.
  export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6;8.9;9.0}"
  (cd "$extension" && python setup.py build_ext --inplace)
fi

python -m evaluation.check_env "$backend"
python -m unittest discover -s tests -b
echo "Ready. Run conda activate $env_name"
