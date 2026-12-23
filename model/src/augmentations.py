"""Full V10 training-only augmentation stack: RRC, rot, photometric, noise, bars, cutout, & Mixup."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _rand_uniform(
    shape: tuple[int, ...],
    low: float,
    high: float,
    device: torch.device,
    rng: torch.Generator,
) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, device=device, generator=rng, dtype=torch.float32)


def apply_wide_black_collimator(
    x: torch.Tensor, rng: torch.Generator, p: float = 0.35
) -> torch.Tensor:
    """Simulated AP black collimator bars (1-2 sides or 4-side frame, 2-12% width)."""
    dev = x.device
    n, _, h, w = x.shape
    do_it = torch.rand((n, 1, 1, 1), device=dev, generator=rng) < p
    u_mode = torch.rand((n,), device=dev, generator=rng)
    n_sides = torch.where(
        u_mode < 0.45,
        torch.ones((n,), device=dev, dtype=torch.long),
        torch.where(
            u_mode < 0.80,
            torch.full((n,), 2, device=dev, dtype=torch.long),
            torch.full((n,), 4, device=dev, dtype=torch.long),
        ),
    )
    scores = torch.rand((n, 4), device=dev, generator=rng)
    ranks = torch.argsort(torch.argsort(scores, dim=1), dim=1)
    side_on = (ranks < n_sides.unsqueeze(1)).to(dtype=torch.float32)
    widths = _rand_uniform((n, 4), 0.02, 0.12, dev, rng) * side_on

    yy = torch.linspace(0.0, 1.0, h, device=dev, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, 1, w)
    bar_mask = do_it & (
        ((widths[:, 0].view(n, 1, 1, 1) > 0) & (xx < widths[:, 0].view(n, 1, 1, 1)))
        | ((widths[:, 1].view(n, 1, 1, 1) > 0) & (xx > (1.0 - widths[:, 1].view(n, 1, 1, 1))))
        | ((widths[:, 2].view(n, 1, 1, 1) > 0) & (yy < widths[:, 2].view(n, 1, 1, 1)))
        | ((widths[:, 3].view(n, 1, 1, 1) > 0) & (yy > (1.0 - widths[:, 3].view(n, 1, 1, 1))))
    )
    return torch.where(bar_mask, torch.zeros_like(x), x)


def apply_random_erasing(
    x: torch.Tensor,
    rng: torch.Generator,
    is_clean: torch.Tensor,
    p: float = 0.25,
) -> torch.Tensor:
    """Cutout / Random Erasing of 1-2 small patches (2%-10% area) with neutral random intensity."""
    dev = x.device
    n, _, h, w = x.shape
    do_erase = (torch.rand((n,), device=dev, generator=rng) < p) & (~is_clean)
    if not do_erase.any():
        return x
    out = x.clone()
    yy = torch.arange(h, device=dev).view(1, h, 1)
    xx = torch.arange(w, device=dev).view(1, 1, w)
    mask = torch.zeros((n, h, w), device=dev, dtype=torch.bool)
    for _ in range(2):
        # 2nd patch only active half the time
        active = do_erase & (torch.rand((n,), device=dev, generator=rng) < (1.0 if _ == 0 else 0.5))
        area = _rand_uniform((n,), 0.02, 0.10, dev, rng) * (h * w)
        asp = _rand_uniform((n,), 0.5, 2.0, dev, rng)
        eh = (area / asp).sqrt().clamp(8.0, h * 0.45)
        ew = (area * asp).sqrt().clamp(8.0, w * 0.45)
        y0 = _rand_uniform((n,), 0.0, 1.0, dev, rng) * (h - eh)
        x0 = _rand_uniform((n,), 0.0, 1.0, dev, rng) * (w - ew)
        box = (
            active.view(n, 1, 1)
            & (yy >= y0.view(n, 1, 1))
            & (yy < (y0 + eh).view(n, 1, 1))
            & (xx >= x0.view(n, 1, 1))
            & (xx < (x0 + ew).view(n, 1, 1))
        )
        mask = mask | box
    fill = _rand_uniform((n, 1, 1, 1), 0.15, 0.85, dev, rng).expand_as(out)
    return torch.where(mask.unsqueeze(1), fill, out)


def _affine_geom(
    x_unit: torch.Tensor,
    rng: torch.Generator,
    clean_mask: torch.Tensor,
    p_rrc: float = 0.85,
    scale_low: float = 0.82,
    ratio_low: float = 0.85,
    ratio_high: float = 1.18,
    p_rot: float = 0.50,
    rot_deg: float = 7.0,
) -> torch.Tensor:
    n = x_unit.shape[0]
    dev = x_unit.device
    do_rrc = (torch.rand((n,), device=dev, generator=rng) < p_rrc) & (~clean_mask)
    area = _rand_uniform((n,), scale_low, 1.00, dev, rng)
    ratio = _rand_uniform((n,), ratio_low, ratio_high, dev, rng)
    cw = (area * ratio).sqrt().clamp(0.75, 1.0)
    ch = (area / ratio).sqrt().clamp(0.75, 1.0)
    cx = _rand_uniform((n,), -1.0, 1.0, dev, rng) * (1.0 - cw)
    cy = _rand_uniform((n,), -1.0, 1.0, dev, rng) * (1.0 - ch)

    cw = torch.where(do_rrc, cw, torch.ones_like(cw))
    ch = torch.where(do_rrc, ch, torch.ones_like(ch))
    cx = torch.where(do_rrc, cx, torch.zeros_like(cx))
    cy = torch.where(do_rrc, cy, torch.zeros_like(cy))

    do_rot = (torch.rand((n,), device=dev, generator=rng) < p_rot) & (~clean_mask)
    angles = _rand_uniform((n,), -rot_deg, rot_deg, dev, rng) * (math.pi / 180.0)
    angles = torch.where(do_rot, angles, torch.zeros_like(angles))
    ca = torch.cos(angles)
    sa = torch.sin(angles)

    theta = torch.zeros((n, 2, 3), device=dev, dtype=torch.float32)
    theta[:, 0, 0] = ca * cw
    theta[:, 0, 1] = -sa * ch
    theta[:, 0, 2] = cx
    theta[:, 1, 0] = sa * cw
    theta[:, 1, 1] = ca * ch
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, size=x_unit.size(), align_corners=False)
    return F.grid_sample(
        x_unit, grid, mode="bilinear", padding_mode="border", align_corners=False
    ).clamp(0.0, 1.0)


@torch.no_grad()
def apply_train_aug_v10(
    x_unit: torch.Tensor,
    rng: torch.Generator,
    clean_view_prob: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full V10 regularization/anti-shortcut augmentation preserving left-right orientation."""
    n = x_unit.shape[0]
    dev = x_unit.device
    is_clean = torch.rand((n,), device=dev, generator=rng) < clean_view_prob
    shape = (n, 1, 1, 1)

    x_g = _affine_geom(x_unit, rng, is_clean)
    gamma = torch.exp(_rand_uniform(shape, math.log(0.70), math.log(1.42), dev, rng))
    contrast = _rand_uniform(shape, 0.75, 1.30, dev, rng)
    brightness = _rand_uniform(shape, -0.15, 0.15, dev, rng)
    x_p = ((x_g.clamp(min=1e-6).pow(gamma) - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0)

    noise_mask = (torch.rand(shape, device=dev, generator=rng) < 0.35).to(dtype=x_unit.dtype)
    sigma = _rand_uniform(shape, 0.005, 0.02, dev, rng)
    noise = torch.randn(x_unit.shape, device=dev, generator=rng, dtype=torch.float32).to(x_unit.dtype)
    x_p = (x_p + noise * sigma * noise_mask).clamp(0.0, 1.0)

    x_p = apply_wide_black_collimator(x_p, rng, p=0.35)
    x_p = apply_random_erasing(x_p, rng, is_clean, p=0.25)

    x_out = torch.where(is_clean.view(n, 1, 1, 1), x_g, x_p)
    return x_out, is_clean


@torch.no_grad()
def apply_batch_mixup(
    x_norm: torch.Tensor,
    y_soft: torch.Tensor,
    is_clean: torch.Tensor,
    np_rng: np.random.Generator,
    p: float = 0.40,
    alpha: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mixup ONLY across non-clean rows (leaves 30% clean samples untouched for calibration)."""
    eligible = np.flatnonzero((~is_clean).detach().cpu().numpy())
    if len(eligible) < 2:
        return x_norm, y_soft
    do_mask = np_rng.random(len(eligible)) < p
    active = eligible[do_mask]
    if len(active) < 2:
        return x_norm, y_soft

    partners = np_rng.choice(eligible, size=len(active), replace=True)
    raw_b = np_rng.beta(alpha, alpha, size=len(active)).astype(np.float32)
    lam = np.maximum(raw_b, 1.0 - raw_b)

    idx_a = torch.as_tensor(active, device=x_norm.device, dtype=torch.long)
    idx_b = torch.as_tensor(partners, device=x_norm.device, dtype=torch.long)
    lam_t = torch.as_tensor(lam, device=x_norm.device, dtype=torch.float32)

    x_out = x_norm.clone()
    y_out = y_soft.clone()
    x_out[idx_a] = lam_t.view(-1, 1, 1, 1) * x_norm[idx_a] + (1.0 - lam_t.view(-1, 1, 1, 1)) * x_norm[idx_b]
    y_out[idx_a] = lam_t * y_soft[idx_a] + (1.0 - lam_t) * y_soft[idx_b]
    return x_out, y_out
