"""Intensity normalization (robust P1-P99 + train Z-score) & stress/occlusion transforms for V10."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from config import IMG_SIZE

P199_MIN_RANGE = 8.0 / 255.0
STD_FLOOR = 1.0 / 255.0


def p199_clip_tensor(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    flat = x.reshape(n, -1)
    p01 = torch.quantile(flat, 0.01, dim=1)
    p99 = torch.quantile(flat, 0.99, dim=1)
    bad = (p99 - p01) < P199_MIN_RANGE
    p01 = torch.where(bad, torch.zeros_like(p01), p01).view(n, 1, 1, 1)
    p99 = torch.where(bad, torch.ones_like(p99), p99).view(n, 1, 1, 1)
    return ((x - p01) / (p99 - p01)).clamp(0.0, 1.0)


def normalize_unit_tensor(
    x_unit: torch.Tensor, mode: str, stats: dict[str, Any]
) -> torch.Tensor:
    if x_unit.ndim != 4 or x_unit.shape[1] != 1:
        raise ValueError(f"Expected [N,1,H,W] tensor, got {tuple(x_unit.shape)}")
    if mode != "robust":
        raise ValueError(f"Unknown preprocessing mode: {mode}")
    xc = p199_clip_tensor(x_unit)
    return (xc - float(stats["mean"])) / float(stats["std"])


def fit_norm_stats(
    bank: np.ndarray,
    train_rows: np.ndarray,
    mode: str = "robust",
    device: torch.device | None = None,
) -> dict[str, Any]:
    rows = np.asarray(train_rows, dtype=np.int64)
    if len(rows) == 0 or len(np.unique(rows)) != len(rows):
        raise ValueError("Training row indices must be non-empty and unique.")
    if mode != "robust":
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    dev = device or torch.device("cpu")
    total = 0.0
    sq = 0.0
    n_pix = 0
    with torch.no_grad():
        for start in range(0, len(rows), 128):
            arr = np.asarray(bank[rows[start : start + 128]], dtype=np.uint8)
            x = torch.from_numpy(arr.copy()).to(dev, dtype=torch.float32).unsqueeze(1) / 255.0
            x = p199_clip_tensor(x)
            x64 = x.double()
            total += float(x64.sum().item())
            sq += float((x64 * x64).sum().item())
            n_pix += x64.numel()
    mean = total / n_pix
    std = float(np.sqrt(max(sq / n_pix - mean * mean, 0.0)))
    if not np.isfinite(std) or std < STD_FLOOR:
        raise RuntimeError(f"Degenerate training stats: mean={mean}, std={std}")
    return {
        "mode": mode,
        "fit": "training_images_only",
        "mean": float(mean),
        "std": float(std),
        "training_images": int(len(rows)),
        "training_pixels": int(n_pix),
    }


def uint8_batch_to_unit(
    arr: np.ndarray, device: torch.device, expected_size: int | None = IMG_SIZE
) -> torch.Tensor:
    a = np.asarray(arr)
    if a.ndim != 3 or a.dtype != np.uint8:
        raise ValueError(f"Expected uint8 [N,H,W], got {a.shape} {a.dtype}")
    if expected_size is not None and a.shape[1:] != (expected_size, expected_size):
        raise ValueError(f"Expected uint8 [N,{expected_size},{expected_size}], got {a.shape}")
    return torch.from_numpy(a.copy()).to(device=device, dtype=torch.float32).unsqueeze(1) / 255.0


def apply_stress_unit(
    x_unit: torch.Tensor, stress: str, seed: int = 20261208
) -> torch.Tensor:
    if stress == "clean":
        return x_unit
    if stress == "bright_plus_005":
        return (x_unit + 0.05).clamp(0.0, 1.0)
    if stress == "bright_minus_005":
        return (x_unit - 0.05).clamp(0.0, 1.0)
    if stress == "bright_plus_010":
        return (x_unit + 0.10).clamp(0.0, 1.0)
    if stress == "bright_minus_010":
        return (x_unit - 0.10).clamp(0.0, 1.0)
    if stress == "gamma_080":
        return x_unit.clamp(min=1e-6).pow(0.80).clamp(0.0, 1.0)
    if stress == "gamma_125":
        return x_unit.clamp(min=1e-6).pow(1.25).clamp(0.0, 1.0)
    if stress == "contrast_080":
        return ((x_unit - 0.5) * 0.80 + 0.5).clamp(0.0, 1.0)
    if stress == "contrast_120":
        return ((x_unit - 0.5) * 1.20 + 0.5).clamp(0.0, 1.0)
    if stress == "noise_002":
        g = torch.Generator(device=x_unit.device).manual_seed(seed)
        noise = torch.randn(x_unit.shape, device=x_unit.device, generator=g, dtype=x_unit.dtype) * 0.02
        return (x_unit + noise).clamp(0.0, 1.0)
    if stress in ("border_black_8pct", "border_black_15pct"):
        frac = 0.08 if stress == "border_black_8pct" else 0.15
        out = x_unit.clone()
        b = int(round(frac * x_unit.shape[-1]))
        out[:, :, :b, :] = 0.0
        out[:, :, -b:, :] = 0.0
        out[:, :, :, :b] = 0.0
        out[:, :, :, -b:] = 0.0
        return out
    raise ValueError(f"Unknown unit stress: {stress}")


def apply_occlusion_normalized(x_norm: torch.Tensor, kind: str) -> torch.Tensor:
    out = x_norm.clone()
    h, w = out.shape[-2:]
    if kind == "center_mask_60pct":
        mh = max(1, int(round(0.5 * (1.0 - 0.60) * h)))
        mw = max(1, int(round(0.5 * (1.0 - 0.60) * w)))
        out[:, :, mh:-mh, mw:-mw] = 0.0
        return out
    if kind == "border_mask_10pct":
        bh = max(1, int(round(0.10 * h)))
        bw = max(1, int(round(0.10 * w)))
        out[:, :, :bh, :] = 0.0
        out[:, :, -bh:, :] = 0.0
        out[:, :, :, :bw] = 0.0
        out[:, :, :, -bw:] = 0.0
        return out
    raise ValueError(f"Unknown occlusion kind: {kind}")
