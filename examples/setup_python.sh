#!/usr/bin/env bash
# Run this from the source tree. All Python packages stay in .venv-ozaki.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo 'Usage: bash examples/setup_python.sh [--jupyter]'
}
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    ""|--jupyter) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

python3 - <<'PY'
from pathlib import Path
import platform
import sys

if sys.version_info < (3, 9):
    sys.exit("Use Python 3.9 or newer.")
if sys.platform != "linux" or platform.machine() != "x86_64":
    sys.exit("Run setup on the x86-64 Linux machine hosting the Python kernel.")
required = {"amx_tile", "amx_int8", "avx512ifma", "avx512vbmi", "avx512_vbmi2", "avx512_vnni"}
missing = required - set(Path("/proc/cpuinfo").read_text().split())
if missing:
    sys.exit("Missing CPU features: " + ", ".join(sorted(missing)))
PY

echo '1/3  Building and testing the native libraries'
make -j"${JOBS:-8}" CC="${CC:-gcc}" production
make CC="${CC:-gcc}" quickcheck

echo '2/3  Installing the editable Python package and NumPy'
venv=.venv-ozaki
if [[ ! -e "$venv" ]]; then
    python3 -m venv "$venv"
fi
python="$venv/bin/python"
if [[ ! -x "$python" || ! -f "$venv/pyvenv.cfg" ]]; then
    echo "Expected a Python virtual environment at $venv. Check that directory." >&2
    exit 1
fi
"$python" -m pip install --upgrade pip
packages=('.[numpy]')
if [[ "${1:-}" == --jupyter ]]; then packages+=(ipykernel); fi
"$python" -m pip install -e "${packages[@]}"

echo '3/3  Checking the installation and numerical results'
"$python" -c 'import numpy, ozaki_amx; print("Ozaki", ozaki_amx.__version__, "NumPy", numpy.__version__)'
"$python" examples/quickstart.py
if [[ "${1:-}" == --jupyter ]]; then
    "$python" -m ipykernel install --user --name ozaki-amx-1.0.0 --display-name 'Python (Ozaki AMX 1.0.0)'
    echo 'Select Python (Ozaki AMX 1.0.0) and run all cells in examples/first-product.ipynb.'
fi
echo 'PASS · To use this environment in your shell, run: source .venv-ozaki/bin/activate'
