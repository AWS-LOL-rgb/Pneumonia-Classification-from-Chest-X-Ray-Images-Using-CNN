"""Strict binary metrics, ECE calibration, temperature scaling, and threshold locking for V10."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from config import AGE_BINS, THRESHOLDS


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z64 = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z64))


def safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        if m.any():
            ece += (float(m.sum()) / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def binary_metrics(
    y: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = int(len(y))
    if n == 0:
        return {"n": 0}
    pred = (p >= threshold).astype(np.int64)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())

    se = float(tp / max(1, tp + fn)) if (tp + fn) > 0 else None
    sp = float(tn / max(1, tn + fp)) if (tn + fp) > 0 else None
    acc = float((tp + tn) / n)
    ba = float(0.5 * (se + sp)) if (se is not None and sp is not None) else None
    prec = float(tp / max(1, tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * tp / max(1, 2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
    ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ece = expected_calibration_error(y, p, n_bins=15)
    return {
        "n": n,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "balanced_accuracy": ba,
        "sensitivity": se,
        "specificity": sp,
        "precision": prec,
        "f1": f1,
        "auroc": safe_auc(y, p),
        "log_loss": ll,
        "brier": brier,
        "ece": ece,
    }


def fit_temperature_binary(logits: np.ndarray, labels: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def _nll(t: float) -> float:
        p = np.clip(sigmoid_np(z / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(_nll, bounds=(0.35, 4.0), method="bounded")
    t_opt = float(res.x) if res.success and np.isfinite(res.x) else 1.0
    return float(np.clip(t_opt, 0.35, 4.0))


def _six_slice_masks(df) -> list[tuple[str, np.ndarray]]:
    src = df["source"].to_numpy()
    vp = df["view_position"].to_numpy()
    candidates = [
        ("Guangzhou", src == "Guangzhou"),
        ("Dhaka", src == "Dhaka"),
        ("HWCMC", src == "HWCMC"),
        ("VinDr", src == "VinDr"),
        ("RSNA_AP", (src == "RSNA") & (vp == "AP")),
        ("RSNA_PA", (src == "RSNA") & (vp == "PA")),
    ]
    return [(k, m) for k, m in candidates if m.any()]


def choose_binary_threshold(df_val, probs: np.ndarray) -> tuple[float, float]:
    y = df_val["label"].to_numpy(dtype=np.int64)
    slices = _six_slice_masks(df_val)
    best_th = 0.50
    best_obj = -1e9
    for th in THRESHOLDS:
        bas = []
        for _, m in slices:
            bm = binary_metrics(y[m], probs[m], threshold=float(th))
            if bm.get("balanced_accuracy") is not None:
                bas.append(float(bm["balanced_accuracy"]))
        if not bas:
            continue
        obj = 0.60 * float(np.mean(bas)) + 0.40 * float(np.min(bas))
        if obj > best_obj:
            best_obj = obj
            best_th = float(th)
    return best_th, float(best_obj)


def compute_subgroup_metrics(df_sub, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y = df_sub["label"].to_numpy(dtype=np.int64)
    src = df_sub["source"].to_numpy()
    vp = df_sub["view_position"].to_numpy()
    ag = df_sub["age_group"].to_numpy()
    ab = df_sub["age_bin"].to_numpy()

    out: dict[str, Any] = {"pooled": binary_metrics(y, probs, threshold)}
    out["per_hospital"] = {
        s: binary_metrics(y[src == s], probs[src == s], threshold)
        for s in ("Guangzhou", "Dhaka", "HWCMC", "VinDr", "RSNA")
        if (src == s).any()
    }
    out["age_groups"] = {
        g: binary_metrics(y[ag == g], probs[ag == g], threshold)
        for g in ("Child", "Adult")
        if (ag == g).any()
    }
    out["age_bins"] = {
        b: binary_metrics(y[ab == b], probs[ab == b], threshold)
        for b in AGE_BINS
        if (ab == b).any()
    }
    out["rsna_views"] = {
        f"RSNA_{v}": binary_metrics(
            y[(src == "RSNA") & (vp == v)], probs[(src == "RSNA") & (vp == v)], threshold
        )
        for v in ("AP", "PA")
        if ((src == "RSNA") & (vp == v)).any()
    }
    out["dhaka_lt1y"] = (
        binary_metrics(
            y[(src == "Dhaka") & (ab == "<1y")], probs[(src == "Dhaka") & (ab == "<1y")], threshold
        )
        if ((src == "Dhaka") & (ab == "<1y")).any()
        else {}
    )
    return out
