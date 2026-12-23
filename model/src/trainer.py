"""Deterministic FP32 V10 trainer with Mixup, DropPath/Dropout2d, clean BN refresh, & per-epoch resume."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from augmentations import apply_batch_mixup, apply_train_aug_v10
from config import atomic_torch_save, configure_determinism
from metrics_utils import (
    choose_binary_threshold,
    compute_subgroup_metrics,
    fit_temperature_binary,
    safe_auc,
    sigmoid_np,
)
from models import ModelEMA, build_model_v10, has_batchnorm, refresh_bn_stats
from preprocessing import (
    apply_occlusion_normalized,
    apply_stress_unit,
    fit_norm_stats,
    normalize_unit_tensor,
    uint8_batch_to_unit,
)


@dataclass
class TrainConfigV10:
    preproc_mode: str = "robust"
    exclude_source: str = ""
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-3
    head_dropout: float = 0.35
    spatial_dropout: float = 0.10
    label_smoothing: float = 0.05
    clean_view_prob: float = 0.30
    mixup_prob: float = 0.40
    mixup_alpha: float = 0.20
    warmup_epochs: int = 3
    max_epochs: int = 42
    min_epochs: int = 22
    patience: int = 6
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    seed: int = 20261205


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_digest(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _capped_age_weights(abins: np.ndarray, bins: tuple[str, ...], cap: float) -> np.ndarray:
    n_c = len(abins)
    counts = {b: int((abins == b).sum()) for b in bins}
    present = sum(1 for v in counts.values() if v > 0)
    w = np.ones(n_c, dtype=np.float64)
    if present > 0:
        for b, cnt in counts.items():
            if cnt > 0:
                ratio = (n_c / present) / cnt
                w[abins == b] = min(cap, max(0.5, ratio))
    return w / w.sum()


class BalancedBinarySamplerV10:
    """Balanced 12,800 img/epoch sampler (50% Child / 50% Adult, AP/PA & age-bin protected)."""

    def __init__(self, train_df: pd.DataFrame, seed: int, exclude_source: str = ""):
        self.df = train_df.reset_index(drop=True)
        self.rng = np.random.default_rng(seed)
        self.strata: list[tuple[np.ndarray, int, np.ndarray | None]] = []

        def _idx(mask: pd.Series) -> np.ndarray:
            arr = np.flatnonzero(mask.to_numpy())
            if len(arr) == 0:
                raise RuntimeError("Empty sampling stratum encountered.")
            return arr

        # Pediatric 6,400 imgs/epoch
        if exclude_source == "HWCMC":
            gz_half, dh_half, hw_half = 1200, 1300, 0
        else:
            gz_half, dh_half, hw_half = 800, 900, 800

        for lbl in (0, 1):
            self.strata.append((_idx((self.df.source == "Guangzhou") & (self.df.label == lbl)), gz_half, None))
            dh_idx = _idx((self.df.source == "Dhaka") & (self.df.label == lbl))
            dh_w = _capped_age_weights(
                self.df.age_bin.iloc[dh_idx].to_numpy(), ("<1y", "1-5y", "6-17y"), cap=2.0
            )
            self.strata.append((dh_idx, dh_half, dh_w))
            if hw_half > 0:
                self.strata.append((_idx((self.df.source == "HWCMC") & (self.df.label == lbl)), hw_half, None))
            self.strata.append((_idx((self.df.source == "VinDr") & (self.df.label == lbl)), 300, None))

        rsna_ped = (self.df.source == "RSNA") & (self.df.age_valid) & (self.df.age_years < 18.0)
        for vp in ("AP", "PA"):
            for lbl in (0, 1):
                self.strata.append(
                    (_idx(rsna_ped & (self.df.view_position == vp) & (self.df.label == lbl)), 200, None)
                )

        # Adult 6,400 imgs/epoch (1,600 per AP/PA x N/P, <= 2.5x age weight)
        rsna_ad = (self.df.source == "RSNA") & (self.df.age_valid) & (self.df.age_years >= 18.0)
        for vp in ("AP", "PA"):
            for lbl in (0, 1):
                cell_idx = _idx(rsna_ad & (self.df.view_position == vp) & (self.df.label == lbl))
                w = _capped_age_weights(
                    self.df.age_bin.iloc[cell_idx].to_numpy(), ("18-39y", "40-64y", "65+y"), cap=2.5
                )
                self.strata.append((cell_idx, 1600, w))

    def sample_epoch(self) -> np.ndarray:
        picks = []
        for idx_arr, count, probs in self.strata:
            if probs is None and count <= len(idx_arr):
                chosen = self.rng.choice(idx_arr, size=count, replace=False)
            elif probs is None:
                reps = count // len(idx_arr)
                rem = count % len(idx_arr)
                parts = [self.rng.permutation(idx_arr) for _ in range(reps)]
                if rem > 0:
                    parts.append(self.rng.choice(idx_arr, size=rem, replace=False))
                chosen = np.concatenate(parts)
            else:
                chosen = self.rng.choice(
                    idx_arr, size=count, replace=(count > len(idx_arr) or probs is not None), p=probs
                )
            picks.append(chosen)
        order = np.concatenate(picks).astype(np.int64)
        self.rng.shuffle(order)
        return order


@torch.inference_mode()
def predict_rows_logits(
    model: torch.nn.Module,
    rows: np.ndarray,
    img_bank: np.ndarray,
    preproc_mode: str,
    stats: dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    stress: str = "clean",
    occlusion: str = "",
) -> np.ndarray:
    model.eval()
    hw = img_bank.shape[1]
    out_list = []
    for b_idx, start in enumerate(range(0, len(rows), batch_size)):
        b_rows = rows[start : start + batch_size]
        arr = np.asarray(img_bank[b_rows], dtype=np.uint8)
        x_u = uint8_batch_to_unit(arr, device, expected_size=hw)
        if stress != "clean":
            x_u = apply_stress_unit(x_u, stress, seed=20261208 + b_idx)
        x_n = normalize_unit_tensor(x_u, preproc_mode, stats)
        if occlusion:
            x_n = apply_occlusion_normalized(x_n, occlusion)
        lg = model(x_n)
        out_list.append(lg.cpu().numpy())
        if (b_idx + 1) % 16 == 0:
            torch.cuda.synchronize()
            time.sleep(0.01)
    out = np.concatenate(out_list, axis=0).astype(np.float64)
    if not np.isfinite(out).all():
        raise RuntimeError("Non-finite logits during inference.")
    return out


def refresh_bn_on_clean_train(
    model: torch.nn.Module,
    sampler: BalancedBinarySamplerV10,
    train_df: pd.DataFrame,
    img_bank: np.ndarray,
    preproc_mode: str,
    stats: dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    n_batches: int = 48,
) -> tuple[bool, float]:
    """Re-estimate BN stats cleanly with DropPath and Dropout disabled so BN sees true features."""
    if not has_batchnorm(model):
        model.eval()
        return False, 1.0

    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    before_vars = [float(m.running_var.mean().item()) for m in bn_layers[-3:]]

    # Temporarily zero out stochastic depth during BN forward pass
    dp_mods = [m for m in model.modules() if hasattr(m, "drop_path")]
    saved_dp = [float(m.drop_path) for m in dp_mods]
    drop_mods = [m for m in model.modules() if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d))]
    saved_dr = [float(m.p) for m in drop_mods]

    order = sampler.sample_epoch()[: batch_size * n_batches]
    rows_arr = train_df["row_v9"].to_numpy(dtype=np.int64)[order]
    hw = img_bank.shape[1]

    def _iter_clean():
        for b_i, s in enumerate(range(0, len(rows_arr), batch_size)):
            arr = np.asarray(img_bank[rows_arr[s : s + batch_size]], dtype=np.uint8)
            x_u = uint8_batch_to_unit(arr, device, expected_size=hw)
            yield normalize_unit_tensor(x_u, preproc_mode, stats)
            if (b_i + 1) % 8 == 0:
                torch.cuda.synchronize()
                time.sleep(0.01)

    try:
        for m in dp_mods:
            m.drop_path = 0.0
        for m in drop_mods:
            m.p = 0.0
        ok = refresh_bn_stats(model, _iter_clean())
    finally:
        for m, v in zip(dp_mods, saved_dp):
            m.drop_path = v
        for m, v in zip(drop_mods, saved_dr):
            m.p = v
        model.eval()

    after_vars = [float(m.running_var.mean().item()) for m in bn_layers[-3:]]
    ratios = [a / max(b, 1e-8) for a, b in zip(after_vars, before_vars)]
    return ok, float(np.median(ratios))


def compute_val_selection_score(
    val_df: pd.DataFrame, logits: np.ndarray
) -> tuple[float, dict[str, Any]]:
    probs = sigmoid_np(logits)
    y = val_df["label"].to_numpy(dtype=np.int64)
    src = val_df["source"].to_numpy()
    vp = val_df["view_position"].to_numpy()
    ag = val_df["age_group"].to_numpy()

    slice_defs = [
        ("Guangzhou", src == "Guangzhou"),
        ("Dhaka", src == "Dhaka"),
        ("HWCMC", src == "HWCMC"),
        ("VinDr", src == "VinDr"),
        ("RSNA_AP", (src == "RSNA") & (vp == "AP")),
        ("RSNA_PA", (src == "RSNA") & (vp == "PA")),
    ]
    slice_aucs: dict[str, float] = {}
    for name, m in slice_defs:
        if m.any():
            auc = safe_auc(y[m], probs[m])
            if auc is not None:
                slice_aucs[name] = auc

    vals = list(slice_aucs.values())
    mean_auc = float(np.mean(vals)) if vals else 0.0
    min_auc = float(np.min(vals)) if vals else 0.0
    sel_score = 0.70 * mean_auc + 0.30 * min_auc
    ad_m = ag == "Adult"
    ch_m = ag == "Child"
    return sel_score, {
        "sel_score": sel_score,
        "mean_6slice_auc": mean_auc,
        "min_6slice_auc": min_auc,
        "child_auc": safe_auc(y[ch_m], probs[ch_m]) if ch_m.any() else None,
        "adult_auc": safe_auc(y[ad_m], probs[ad_m]) if ad_m.any() else None,
        "slice_aucs": slice_aucs,
    }


def _lr_factor(epoch: int, warmup_epochs: int, max_epochs: int) -> float:
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return 0.1 + 0.9 * (epoch / warmup_epochs)
    denom = max(1, max_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs) / denom))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_v10_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    img_bank: np.ndarray,
    cfg: TrainConfigV10,
    resume_path: Path | None = None,
    stop_after_epoch: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    if not set(train_df["partition"]).issubset({"train"}):
        raise RuntimeError("Data leakage guard: train_df contains non-train rows!")
    if not set(val_df["partition"]).issubset({"validation"}):
        raise RuntimeError("Data leakage guard: val_df contains non-validation rows!")

    device = configure_determinism(cfg.seed)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    stats = fit_norm_stats(
        img_bank, train_df["row_v9"].to_numpy(dtype=np.int64), cfg.preproc_mode, device=device
    )

    model = build_model_v10(
        head_dropout=cfg.head_dropout, spatial_dropout=cfg.spatial_dropout
    ).to(device)
    init_digest = state_digest(model.state_dict())
    n_params = int(sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    ema = ModelEMA(model, decay=cfg.ema_decay)
    sampler = BalancedBinarySamplerV10(
        train_df, seed=cfg.seed + 10, exclude_source=cfg.exclude_source
    )
    aug_rng = torch.Generator(device=device)
    aug_rng.manual_seed(cfg.seed + 101)
    mixup_rng = np.random.default_rng(cfg.seed + 202)

    tr_rows = train_df["row_v9"].to_numpy(dtype=np.int64)
    va_rows = val_df["row_v9"].to_numpy(dtype=np.int64)
    tr_labels_t = torch.from_numpy(train_df["label"].to_numpy(dtype=np.float32)).to(device)
    hw = img_bank.shape[1]

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    total_sec = 0.0
    peak_mib = 0.0
    start_epoch = 1

    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if ck.get("config") != asdict(cfg):
            raise RuntimeError(f"Resume config mismatch in {resume_path}")
        init_digest = ck["initial_digest"]
        model.load_state_dict(ck["model_state_dict"], strict=True)
        ema.ema.load_state_dict(ck["ema_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        best_state = ck["best_state"]
        best_score = float(ck["best_score"])
        best_epoch = int(ck["best_epoch"])
        history = list(ck["history"])
        total_sec = float(ck["total_sec"])
        peak_mib = float(ck["peak_mib"])
        start_epoch = int(ck["epoch"]) + 1
        sampler.rng.bit_generator.state = ck["sampler_rng_state"]
        mixup_rng.bit_generator.state = ck["mixup_rng_state"]
        aug_rng.set_state(ck["aug_rng_state"].cpu().to(torch.uint8))
        torch.set_rng_state(ck["torch_rng_state"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and ck.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng_state"].cpu().to(torch.uint8), device=device)
        np.random.set_state(ck["np_rng_state"])
        random.setstate(ck["py_rng_state"])
        if verbose:
            print(
                f"  [Resume] Loaded epoch {ck['epoch']} (best={best_epoch}, score={best_score:.4f}) -> ep {start_epoch}",
                flush=True,
            )

    for epoch in range(start_epoch, cfg.max_epochs + 1):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        factor = _lr_factor(epoch, cfg.warmup_epochs, cfg.max_epochs)
        for g in optimizer.param_groups:
            g["lr"] = cfg.lr * factor

        model.train()
        order = sampler.sample_epoch()
        run_loss = 0.0
        seen = 0
        optimizer.zero_grad(set_to_none=True)
        n_batches = (len(order) + cfg.batch_size - 1) // cfg.batch_size

        for b_idx, pos in enumerate(range(0, len(order), cfg.batch_size)):
            ix = order[pos : pos + cfg.batch_size]
            b_rows = tr_rows[ix]
            arr = np.asarray(img_bank[b_rows], dtype=np.uint8)
            x_u = uint8_batch_to_unit(arr, device, expected_size=hw)
            x_u, is_clean = apply_train_aug_v10(
                x_u, aug_rng, clean_view_prob=cfg.clean_view_prob
            )
            x_n = normalize_unit_tensor(x_u, cfg.preproc_mode, stats)

            ix_t = torch.from_numpy(ix).to(device)
            y_hard = tr_labels_t[ix_t]
            eps = float(cfg.label_smoothing)
            y_soft = y_hard * (1.0 - eps) + 0.5 * eps
            if cfg.mixup_prob > 0.0:
                x_n, y_soft = apply_batch_mixup(
                    x_n, y_soft, is_clean, mixup_rng, p=cfg.mixup_prob, alpha=cfg.mixup_alpha
                )

            logits = model(x_n)
            loss = F.binary_cross_entropy_with_logits(logits, y_soft)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            group_start = (b_idx // cfg.grad_accum) * cfg.grad_accum
            eff_accum = min(cfg.grad_accum, n_batches - group_start)
            (loss / float(max(1, eff_accum))).backward()

            if (b_idx + 1) % cfg.grad_accum == 0 or (b_idx + 1) == n_batches:
                if cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            bs_cur = len(ix)
            run_loss += float(loss.detach().item()) * bs_cur
            seen += bs_cur

            if (b_idx + 1) % 4 == 0:
                torch.cuda.synchronize()
                time.sleep(0.018)

        eval_model = ema.ema
        if has_batchnorm(eval_model):
            refresh_bn_on_clean_train(
                eval_model,
                sampler,
                train_df,
                img_bank,
                cfg.preproc_mode,
                stats,
                device,
                batch_size=cfg.batch_size,
                n_batches=32,
            )

        vz = predict_rows_logits(
            eval_model, va_rows, img_bank, cfg.preproc_mode, stats, device, batch_size=32
        )
        sel_score, sel_info = compute_val_selection_score(val_df, vz)
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = cpu_state_dict(eval_model)

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        total_sec += dt
        peak_mib = max(peak_mib, torch.cuda.max_memory_allocated() / (1024.0**2))

        history.append(
            {
                "epoch": epoch,
                "train_loss": run_loss / seen,
                "val": sel_info,
                "best_epoch": best_epoch,
                "seconds": dt,
            }
        )
        if verbose:
            sa = sel_info["slice_aucs"]
            ap_s = f"{sa['RSNA_AP']:.4f}" if "RSNA_AP" in sa else "NA"
            pa_s = f"{sa['RSNA_PA']:.4f}" if "RSNA_PA" in sa else "NA"
            hw_s = f"{sa['HWCMC']:.4f}" if "HWCMC" in sa else "NA"
            dh_s = f"{sa['Dhaka']:.4f}" if "Dhaka" in sa else "NA"
            print(
                f"  ep {epoch:02d} | loss {run_loss/seen:.4f} | mean6 {sel_info['mean_6slice_auc']:.4f} "
                f"min6 {sel_info['min_6slice_auc']:.4f} (DH {dh_s} HW {hw_s} AP {ap_s} PA {pa_s}) "
                f"| best {best_epoch} | {dt:.1f}s",
                flush=True,
            )

        if resume_path is not None:
            atomic_torch_save(
                resume_path,
                {
                    "epoch": epoch,
                    "config": asdict(cfg),
                    "initial_digest": init_digest,
                    "model_state_dict": cpu_state_dict(model),
                    "ema_state_dict": cpu_state_dict(ema.ema),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_state": best_state,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "history": history,
                    "total_sec": total_sec,
                    "peak_mib": peak_mib,
                    "sampler_rng_state": sampler.rng.bit_generator.state,
                    "mixup_rng_state": mixup_rng.bit_generator.state,
                    "aug_rng_state": aug_rng.get_state().cpu(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device=device) if torch.cuda.is_available() else None,
                    "np_rng_state": np.random.get_state(),
                    "py_rng_state": random.getstate(),
                },
            )

        torch.cuda.empty_cache()
        time.sleep(1.5)

        if stop_after_epoch is not None and epoch == stop_after_epoch:
            return {"stopped_after_epoch": epoch, "resume_path": str(resume_path), "history": history}

        if epoch >= cfg.min_epochs and (epoch - best_epoch) >= cfg.patience:
            break

    if best_state is None:
        raise RuntimeError("No best checkpoint captured.")

    model.load_state_dict(best_state, strict=True)
    bn_ok, _ = refresh_bn_on_clean_train(
        model, sampler, train_df, img_bank, cfg.preproc_mode, stats, device, batch_size=cfg.batch_size, n_batches=48
    )
    _, bn_stability_ratio = refresh_bn_on_clean_train(
        model, sampler, train_df, img_bank, cfg.preproc_mode, stats, device, batch_size=cfg.batch_size, n_batches=48
    )
    best_state = cpu_state_dict(model)
    model.eval()
    trained_digest = state_digest(model.state_dict())

    val_logits = predict_rows_logits(
        model, va_rows, img_bank, cfg.preproc_mode, stats, device, batch_size=32
    )
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    temperature = fit_temperature_binary(val_logits, y_val)
    val_probs_cal = sigmoid_np(val_logits / temperature)
    threshold, thr_obj = choose_binary_threshold(val_df, val_probs_cal)
    val_metrics_cal = compute_subgroup_metrics(val_df, val_probs_cal, threshold)

    if resume_path is not None and resume_path.exists():
        resume_path.unlink()

    return {
        "model": model,
        "state_dict": best_state,
        "config": asdict(cfg),
        "normalization": stats,
        "n_params": n_params,
        "initial_digest": init_digest,
        "trained_digest": trained_digest,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "bn_refreshed": bn_ok,
        "bn_stability_ratio": bn_stability_ratio,
        "temperature": temperature,
        "threshold": threshold,
        "threshold_obj": thr_obj,
        "val_logits": val_logits,
        "val_metrics_cal": val_metrics_cal,
        "history": history,
        "training_seconds": total_sec,
        "peak_allocated_mib": peak_mib,
    }
