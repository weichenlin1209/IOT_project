#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname -- "$SCRIPT_DIR")"
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/venv}"
BACKEND="auto"

for arg in "$@"; do
    case "$arg" in
        --rocm) BACKEND="rocm" ;;
        --cuda) BACKEND="cuda" ;;
        --cpu) BACKEND="cpu" ;;
        -h|--help)
            printf 'Usage: %s [--rocm|--cuda|--cpu]\n' "$0"
            printf 'Optional: VENV_DIR=/path/to/venv %s --rocm\n' "$0"
            exit 0
            ;;
        *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;;
    esac
done

if [[ "$BACKEND" == "auto" ]]; then
    if [[ -e /dev/kfd ]]; then
        BACKEND="rocm"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        BACKEND="cuda"
    elif [[ "$(uname -s)" == "Darwin" ]]; then
        BACKEND="mps"
    else
        BACKEND="cpu"
    fi
fi

PYTHON="${PYTHON:-python3}"
mkdir -p "$(dirname -- "$VENV_DIR")"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$PYTHON" -m venv "$VENV_DIR"
fi
VENV_PYTHON="$VENV_DIR/bin/python"

"$VENV_PYTHON" -m pip install --upgrade pip

case "$BACKEND" in
    rocm)
        if [[ -r /etc/os-release ]] && . /etc/os-release && [[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == "25.10" ]]; then
            printf '\nWARNING: Ubuntu 25.10 is not listed in AMD\x27s ROCm 10.2 OS support matrix. Trying the official gfx1200 wheels anyway; kernel-driver compatibility is not guaranteed.\n\n' >&2
        fi
        "$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements-rocm-gfx1200.txt"
        ;;
    cuda)
        "$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements-cuda.txt"
        ;;
    cpu)
        "$VENV_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
        ;;
    mps)
        "$VENV_PYTHON" -m pip install torch torchvision torchaudio
        ;;
esac

# Install backend torch before packages such as PEFT that depend on torch.
# This keeps pip from first pulling a CUDA build into an AMD ROCm environment.
"$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements.txt"

"$VENV_PYTHON" - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("GPU available (CUDA/HIP):", torch.cuda.is_available())
print("CUDA build:", torch.version.cuda)
print("ROCm/HIP build:", torch.version.hip)
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        print(f"GPU {index}:", torch.cuda.get_device_name(index))
PY

printf '\nEnvironment ready at %s (backend: %s)\n' "$VENV_DIR" "$BACKEND"
