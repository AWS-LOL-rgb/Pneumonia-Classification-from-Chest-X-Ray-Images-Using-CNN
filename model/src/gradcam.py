"""Internal Grad-CAM & Pointing Game evaluation utilities for V10 academic validation."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from config import IMG_SIZE


def compute_gradcam_batch(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
) -> np.ndarray:
    model.eval()
    acts: list[torch.Tensor] = []
    grads: list[torch.Tensor] = []

    def _fwd(_mod, _inp, out):
        acts.append(out)

    def _bwd(_mod, _gin, gout):
        grads.append(gout[0])

    h_f = model.target_layer.register_forward_hook(_fwd)
    h_b = model.target_layer.register_full_backward_hook(_bwd)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x_norm.detach())
        logits.sum().backward()
        a = acts[0].detach()
        g = grads[0].detach()
        weights = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * a).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[:, 0]
        flat_max = cam_up.flatten(1).max(dim=1).values.clamp(min=1e-8).view(-1, 1, 1)
        cam_norm = (cam_up / flat_max).clamp(0.0, 1.0)
        out = cam_norm.cpu().numpy().astype(np.float32)
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)
    return out


def compute_border_energy_pct(cams: np.ndarray, border_frac: float = 0.12) -> dict[str, float]:
    h, w = cams.shape[1:]
    bh = max(1, int(round(border_frac * h)))
    bw = max(1, int(round(border_frac * w)))
    inner = np.zeros((h, w), dtype=bool)
    inner[bh : h - bh, bw : w - bw] = True
    outer = ~inner
    tot = cams.sum(axis=(1, 2))
    valid = tot > 1e-8
    if not valid.any():
        return {"border_energy_pct": 0.0, "border_energy_median_pct": 0.0, "n_valid": 0}
    frac = cams[valid][:, outer].sum(axis=1) / tot[valid]
    return {
        "border_energy_pct": float(frac.mean() * 100.0),
        "border_energy_median_pct": float(np.median(frac) * 100.0),
        "n_valid": int(valid.sum()),
    }


def _map_boxes(
    boxes_json: str, tx0: int, ty0: int, tx1: int, ty1: int, out_size: int = IMG_SIZE
) -> list[list[float]]:
    boxes = json.loads(boxes_json) if boxes_json else []
    tw = max(1.0, float(tx1 - tx0))
    th = max(1.0, float(ty1 - ty0))
    res = []
    for b in boxes:
        bx0 = max(0.0, min(float(out_size), (float(b[0]) - tx0) * out_size / tw))
        by0 = max(0.0, min(float(out_size), (float(b[1]) - ty0) * out_size / th))
        bx1 = max(0.0, min(float(out_size), (float(b[2]) - tx0) * out_size / tw))
        by1 = max(0.0, min(float(out_size), (float(b[3]) - ty0) * out_size / th))
        if bx1 > bx0 + 1.0 and by1 > by0 + 1.0:
            res.append([bx0, by0, bx1, by1])
    return res


def compute_pointing_game(cams: np.ndarray, df_subset, tolerance_px: float = 0.0) -> dict[str, Any]:
    hits = 0
    total = 0
    for idx, rec in enumerate(df_subset.itertuples(index=False)):
        boxes = _map_boxes(
            str(rec.pneu_boxes_json),
            int(rec.trim_x0),
            int(rec.trim_y0),
            int(rec.trim_x1),
            int(rec.trim_y1),
            out_size=cams.shape[1],
        )
        if not boxes:
            continue
        cam = cams[idx]
        if float(cam.max()) <= 1e-8:
            total += 1
            continue
        py, px = np.unravel_index(int(np.argmax(cam)), cam.shape)
        hit = any(
            (bx0 - tolerance_px) <= px <= (bx1 + tolerance_px)
            and (by0 - tolerance_px) <= py <= (by1 + tolerance_px)
            for bx0, by0, bx1, by1 in boxes
        )
        hits += int(hit)
        total += 1
    return {
        "pointing_game_hit_pct": float(hits * 100.0 / total) if total > 0 else float("nan"),
        "hits": int(hits),
        "n_boxes_cases": int(total),
    }
