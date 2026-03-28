#!/usr/bin/env python3
"""
SUM Visual Attention Heatmap Generator

Usage: python heatmap.py https://example.com
"""

import sys
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Pure-Python selective_scan (replaces CUDA-only mamba_ssm) ───────────────

def selective_scan_fn(u, delta, A, B, C, D=None, z=None,
                      delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """
    Pure PyTorch implementation of selective scan.
    Replaces mamba_ssm.ops.selective_scan_interface.selective_scan_fn
    which requires CUDA to compile.

    u: (B, D, L)   - input
    delta: (B, D, L) - time step
    A: (D, N)       - state matrix
    B: (B, N, L) or (B, G, N, L) - input matrix
    C: (B, N, L) or (B, G, N, L) - output matrix
    D: (D,)         - skip connection
    z: (B, D, L)    - gate (optional)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()

    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)

    batch, dim, seq_len = u.shape
    N = A.shape[1]

    # Handle grouped B, C: (B, G, N, L) -> (B, N, L) by selecting group
    if B.dim() == 4:
        B = B[:, 0]  # use first group
    if C.dim() == 4:
        C = C[:, 0]

    # Discretize: deltaA = exp(delta * A), deltaB_u = delta * B * u
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)

    # Scan
    x = torch.zeros((batch, dim, N), device=u.device, dtype=torch.float32)
    ys = []
    for i in range(seq_len):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        y = torch.einsum("bdn,bn->bd", x, C[:, :, i])
        ys.append(y)

    y = torch.stack(ys, dim=2)  # (B, D, L)

    if D is not None:
        y = y + u * D.unsqueeze(0).unsqueeze(-1)

    if z is not None:
        y = y * torch.nn.functional.silu(z.float())

    out = y.to(dtype_in)

    if return_last_state:
        return out, x
    return out


# Monkey-patch: inject into mamba_ssm namespace so SUM finds it
import types
mamba_mod = types.ModuleType("mamba_ssm")
ops_mod = types.ModuleType("mamba_ssm.ops")
iface_mod = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
iface_mod.selective_scan_fn = selective_scan_fn
iface_mod.selective_scan_ref = selective_scan_fn
ops_mod.selective_scan_interface = iface_mod
mamba_mod.ops = ops_mod
sys.modules["mamba_ssm"] = mamba_mod
sys.modules["mamba_ssm.ops"] = ops_mod
sys.modules["mamba_ssm.ops.selective_scan_interface"] = iface_mod

# Also patch the 'selective_scan' fallback module
ss_mod = types.ModuleType("selective_scan")
ss_mod.selective_scan_fn = selective_scan_fn
ss_mod.selective_scan_ref = selective_scan_fn
sys.modules["selective_scan"] = ss_mod

# Now safe to import SUM
from SUM import SUM as SUMModel


# ── Config ──────────────────────────────────────────────────────────────────

MODEL_PATH = Path.home() / "sum-heatmap" / "sum_model.pth"
OUTPUT_DIR = Path("output")
VIEWPORT_W = 1440
VIEWPORT_H = 900

# Condition types: 0=natural(mouse), 1=natural(eye-tracking), 2=e-commerce, 3=UI/web
CONDITION = 3


# ── Device selection ────────────────────────────────────────────────────────

def get_device():
    if torch.backends.mps.is_available():
        print("[device] Using Apple MPS acceleration")
        return torch.device("mps")
    print("[device] Using CPU")
    return torch.device("cpu")


# ── Screenshot ──────────────────────────────────────────────────────────────

def take_screenshot(url: str, output_path: Path) -> Path:
    """Take a viewport-only screenshot with Playwright, dismissing cookie banners first."""
    from playwright.sync_api import sync_playwright

    print(f"[screenshot] Capturing {url} (viewport {VIEWPORT_W}x{VIEWPORT_H}) ...")
    start = time.time()

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": VIEWPORT_W, "height": VIEWPORT_H})
        page.goto(url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(2000)

        # Dismiss common cookie banners
        cookie_selectors = [
            "text=Hyväksy kaikki evästeet",
            "text=Hyväksy kaikki",
            "text=Accept all cookies",
            "text=Accept all",
            "text=Accept cookies",
            "[id*='cookie'] button:first-of-type",
            "[class*='cookie'] button:first-of-type",
        ]
        for sel in cookie_selectors:
            try:
                btn = page.locator(sel).first
                if btn.is_visible(timeout=500):
                    btn.click()
                    print(f"[screenshot] Dismissed cookie banner")
                    page.wait_for_timeout(1000)
                    break
            except:
                continue

        page.screenshot(path=str(output_path), full_page=False)
        browser.close()

    elapsed = time.time() - start
    print(f"[screenshot] Saved to {output_path} ({elapsed:.1f}s)")
    return output_path


# ── Model loading ───────────────────────────────────────────────────────────

def load_model(device: torch.device):
    """Load SUM model with weights from local file or HuggingFace Hub."""

    if MODEL_PATH.exists():
        print(f"[model] Loading from {MODEL_PATH} ...")
        model = SUMModel(
            num_classes=1,
            input_channels=3,
            depths=[2, 2, 27, 2],
            depths_decoder=[2, 2, 2, 1],
            drop_path_rate=0.3,
        )
        state_dict = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
    else:
        print("[model] Local weights not found, loading from HuggingFace Hub (safe-models/SUM) ...")
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        model = SUMModel(
            num_classes=1,
            input_channels=3,
            depths=[2, 2, 27, 2],
            depths_decoder=[2, 2, 2, 1],
            drop_path_rate=0.3,
        )
        path = hf_hub_download(repo_id="safe-models/SUM", filename="model.safetensors")
        state_dict = load_file(path)
        model.load_state_dict(state_dict)

    # MPS requires float32
    model = model.float()
    model = model.to(device)
    model.eval()

    print("[model] Loaded and ready")
    return model


# ── Inference ───────────────────────────────────────────────────────────────

def preprocess_image(image_path: Path):
    """Load and preprocess image for SUM model."""
    from torchvision import transforms

    img = Image.open(image_path).convert("RGB")
    orig_size = img.size  # (W, H)

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tensor = transform(img).unsqueeze(0)  # [1, 3, 256, 256]
    return tensor, orig_size


def predict_saliency(model, image_tensor: torch.Tensor, device: torch.device) -> np.ndarray:
    """Run SUM inference and return saliency map as numpy array."""
    print(f"[inference] Running SUM model (condition={CONDITION}) ...")
    start = time.time()

    image_tensor = image_tensor.to(device)

    # One-hot condition vector [1, 4]
    condition = torch.zeros((1, 4), device=device)
    condition[0, CONDITION] = 1.0

    with torch.no_grad():
        output = model(image_tensor, condition)

    saliency = output.squeeze().cpu().numpy()

    # Normalize to 0-1 range
    s_min, s_max = saliency.min(), saliency.max()
    if s_max > s_min:
        saliency = (saliency - s_min) / (s_max - s_min)

    elapsed = time.time() - start
    print(f"[inference] Done ({elapsed:.1f}s, saliency range: {s_min:.3f}-{s_max:.3f})")
    return saliency


# ── Output ──────────────────────────────────────────────────────────────────

def save_overlay(screenshot_path: Path, saliency: np.ndarray, orig_size: tuple, output_path: Path):
    """Overlay heatmap on original screenshot."""
    original = Image.open(screenshot_path).convert("RGBA")

    # Resize saliency to match screenshot
    saliency_img = Image.fromarray((saliency * 255).astype(np.uint8))
    saliency_img = saliency_img.resize(original.size, Image.BILINEAR)

    # Create colored heatmap
    colormap = plt.cm.hot
    heatmap_colored = colormap(np.array(saliency_img) / 255.0)
    heatmap_rgba = (heatmap_colored * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_rgba, "RGBA")

    # Blend: 60% original, 40% heatmap
    blended = Image.blend(original, heatmap_pil, alpha=0.4)
    blended.save(output_path)
    print(f"[output] Overlay saved: {output_path}")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python heatmap.py <URL>")
        print("Example: python heatmap.py https://example.com")
        sys.exit(1)

    url = sys.argv[1]
    domain = urlparse(url).netloc.replace("www.", "").replace(".", "_")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    screenshot_path = OUTPUT_DIR / f"{domain}_screenshot.png"
    overlay_path = OUTPUT_DIR / f"{domain}_heatmap.png"

    # Step 1: Screenshot
    take_screenshot(url, screenshot_path)

    # Step 2: Load model
    device = get_device()
    model = load_model(device)

    # Step 3: Preprocess
    print("[preprocess] Preparing image for model ...")
    image_tensor, orig_size = preprocess_image(screenshot_path)

    # Step 4: Predict
    saliency = predict_saliency(model, image_tensor, device)

    # Step 5: Save outputs
    save_overlay(screenshot_path, saliency, orig_size, overlay_path)

    print("")
    print(f"  Screenshot: {screenshot_path}")
    print(f"  Heatmap:    {overlay_path}")
    print("")
    print("Done!")


if __name__ == "__main__":
    main()
