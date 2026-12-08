#!/usr/bin/env bash
# Reference Ubuntu 24.04 LTS setup script (Technical Design v1.4.3 Section 6).
# Usage: bash scripts/setup.sh [--cpu]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CPU_ONLY=0
if [[ "${1:-}" == "--cpu" ]]; then
  CPU_ONLY=1
fi

echo "==> Checking system packages (Ubuntu 24.04 reference)"
if command -v apt-get >/dev/null 2>&1; then
  echo "Required apt packages (install with sudo if missing):"
  echo "  sudo apt-get update && sudo apt-get install -y \\"
  echo "    git python3.12 python3.12-venv python3-pip \\"
  echo "    libportaudio2 libsndfile1 libgl1 libglib2.0-0 libsm6 libice6 alsa-utils v4l-utils"
fi

if [[ ! -d ".venv" ]]; then
  echo "==> Creating Python 3.12 virtual environment at .venv"
  python3.12 -m venv .venv
fi

echo "==> Upgrading pip"
.venv/bin/python -m pip install --upgrade pip

if [[ "$CPU_ONLY" -eq 1 ]]; then
  echo "==> Installing CPU-only PyTorch / torchvision / torchaudio"
  .venv/bin/python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
else
  echo "==> Installing PyTorch / torchvision / torchaudio (verify CUDA wheel for RTX 4060 / RTX 5070)"
  echo "    See https://pytorch.org/get-started/locally/ if a specific CUDA wheel index is needed."
  .venv/bin/python -m pip install torch torchvision torchaudio
fi

echo "==> Installing pinned project requirements"
.venv/bin/python -m pip install -r requirements.txt

echo "==> Setup complete. Activate with: source .venv/bin/activate"
echo "    Then verify environment: python scripts/project.py preflight"
echo "    And on physical hardware: python scripts/check_devices.py"
