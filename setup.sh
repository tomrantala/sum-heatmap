#!/bin/bash
set -e

echo "=== SUM Heatmap - Setup ==="
echo ""

# Create venv
if [ ! -d "sum-env" ]; then
    echo "[1/5] Creating Python virtual environment..."
    python3 -m venv sum-env
else
    echo "[1/5] Virtual environment already exists, skipping..."
fi

source sum-env/bin/activate

echo "[2/5] Upgrading pip..."
pip install --upgrade pip

echo "[3/5] Installing PyTorch (CPU/MPS)..."
pip install torch torchvision

echo "[4/5] Installing dependencies..."
# Install SUM's dependencies manually (mamba-ssm/causal-conv1d require CUDA, skipped)
# heatmap.py includes a pure-Python selective_scan that replaces mamba-ssm at runtime
pip install timm monai opencv-python-headless matplotlib huggingface_hub safetensors pillow accelerate einops

# Install SUM without deps (mamba-ssm won't build on Mac, monkey-patched in heatmap.py)
pip install --no-deps "git+https://github.com/Arhosseini77/SUM.git"

# Playwright for screenshots
pip install playwright
echo "[5/5] Installing Chromium for Playwright..."
playwright install chromium

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Download sum_model.pth (see README.md)"
echo "  2. source sum-env/bin/activate"
echo "  3. python heatmap.py https://example.com"
