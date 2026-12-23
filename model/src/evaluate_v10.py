"""Locked test evaluation for CXRNet-V10 (3 seeds + LOHO_no_HWCMC) vs frozen CXRNet-V9."""
from __future__ import annotations

import csv
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
import torch

from config import (
    ABLATION_SEED,
    EVAL_DIR,
    GALLERIES_DIR,
    IMG_SIZE,
    MODELS_DIR,
    SEEDS,
    V9_EVAL_JSON,
    V9_MANIFESTS_DIR,
    atomic_json,
    configure_determinism,
    read_json,
)
from gradcam import (
    _map_boxes,
    compute_border_energy_pct,
    compute_gradcam_batch,
    compute_pointing_game,
)
from metrics_utils import binary_metrics, compute_subgroup_metrics, sigmoid_np
from models import build_model_v10
from preprocessing import normalize_unit_tensor, uint8_batch_to_unit
from trainer import predict_rows_logits


def _load_locked_model(family: str, seed: int, device: torch.device):
    sdir = MODELS_DIR / family / f"seed_{seed}"
    ckpt = torch.load(sdir / "checkpoint.pth", map_location="cpu", weights_only=True)
    lock = read_json(sdir / "lock.json")
    cfg = ckpt["config"]
    model = build_model_v10(
        head_dropout=float(cfg.get("head_dropout", 0.35)),
        spatial_dropout=float(cfg.get("spatial_dropout", 0.10)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt, lock


def _compute_cams_for_rows(
    model: torch.nn.Module,
    rows: np.ndarray,
    bank: np.ndarray,
    preproc_mode: str,
    stats: dict[str, Any],
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    hw = bank.shape[1]
    cams = []
    for i, start in enumerate(range(0, len(rows), batch_size)):
        br = rows[start : start + batch_size]
        xu = uint8_batch_to_unit(np.asarray(bank[br], dtype=np.uint8), device, expected_size=hw)
        xn = normalize_unit_tensor(xu, preproc_mode, stats)
        cams.append(compute_gradcam_batch(model, xn))
        if (i + 1) % 8 == 0:
            torch.cuda.synchronize()
            time.sleep(0.01)
    return np.concatenate(cams, axis=0)


def _eval_one_locked(
    family: str,
    seed: int,
    test_df: pd.DataFrame,
    bank: np.ndarray,
    device: torch.device,
    run_full_cam_and_stress: bool = True,
) -> dict[str, Any]:
    model, ckpt, lock = _load_locked_model(family, seed, device)
    cfg = ckpt["config"]
    stats = ckpt["normalization"]
    temp = float(ckpt["temperature"])
    th = float(ckpt["threshold"])
    preproc = cfg["preproc_mode"]
    te_rows = test_df["row_v9"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    logits = predict_rows_logits(model, te_rows, bank, preproc, stats, device, batch_size=32)
    probs = sigmoid_np(logits / temp)
    subgroups = compute_subgroup_metrics(test_df, probs, th)

    occ_results = {}
    for occ in ("center_mask_60pct", "border_mask_10pct"):
        olz = predict_rows_logits(model, te_rows, bank, preproc, stats, device, batch_size=32, occlusion=occ)
        om = binary_metrics(y_test, sigmoid_np(olz / temp), threshold=th)
        occ_results[occ] = {
            "auroc": om["auroc"],
            "delta_auroc": float((om["auroc"] or 0.0) - (subgroups["pooled"]["auroc"] or 0.0)),
            "ba": om["balanced_accuracy"],
        }

    stress_results: dict[str, Any] = {}
    gradcam_results: dict[str, Any] = {}
    if run_full_cam_and_stress:
        clean_pred = (probs >= th).astype(np.int64)
        clean_sp = float(subgroups["pooled"]["specificity"] or 0.0)
        stresses = [
            "bright_plus_005",
            "bright_minus_005",
            "bright_plus_010",
            "bright_minus_010",
            "gamma_080",
            "gamma_125",
            "contrast_080",
            "contrast_120",
            "noise_002",
            "border_black_8pct",
            "border_black_15pct",
        ]
        for st in stresses:
            slz = predict_rows_logits(model, te_rows, bank, preproc, stats, device, batch_size=32, stress=st)
            sp_probs = sigmoid_np(slz / temp)
            sp_pred = (sp_probs >= th).astype(np.int64)
            sm = binary_metrics(y_test, sp_probs, threshold=th)
            stress_results[st] = {
                "flip_rate": float((sp_pred != clean_pred).mean()),
                "auroc": sm["auroc"],
                "specificity": sm["specificity"],
                "delta_specificity": float((sm["specificity"] or 0.0) - clean_sp),
                "balanced_accuracy": sm["balanced_accuracy"],
            }

        rng = np.random.default_rng(20261208)
        cam_idx_parts = []
        for s in ("Guangzhou", "Dhaka", "HWCMC", "VinDr", "RSNA"):
            cand = np.flatnonzero((test_df["source"] == s).to_numpy())
            cam_idx_parts.append(rng.choice(cand, size=min(80, len(cand)), replace=False))
        cam_idx = np.concatenate(cam_idx_parts)
        cams_400 = _compute_cams_for_rows(model, te_rows[cam_idx], bank, preproc, stats, device)
        be_all = compute_border_energy_pct(cams_400, border_frac=0.12)
        y_cam = y_test[cam_idx]
        be_norm = compute_border_energy_pct(cams_400[y_cam == 0], border_frac=0.12)
        be_pneu = compute_border_energy_pct(cams_400[y_cam == 1], border_frac=0.12)

        box_mask = test_df["has_pneu_boxes"].to_numpy()
        box_df = test_df.loc[box_mask].copy().reset_index(drop=True)
        cams_box = _compute_cams_for_rows(
            model, box_df["row_v9"].to_numpy(dtype=np.int64), bank, preproc, stats, device
        )
        pg_all = compute_pointing_game(cams_box, box_df)
        rsna_m = (box_df["source"] == "RSNA").to_numpy()
        vindr_m = (box_df["source"] == "VinDr").to_numpy()
        pg_rsna = compute_pointing_game(cams_box[rsna_m], box_df.loc[rsna_m]) if rsna_m.any() else {}
        pg_vindr = compute_pointing_game(cams_box[vindr_m], box_df.loc[vindr_m]) if vindr_m.any() else {}
        gradcam_results = {
            **be_all,
            "border_energy_normal_pct": be_norm["border_energy_pct"],
            "border_energy_pneu_pct": be_pneu["border_energy_pct"],
            "pointing_game_all": pg_all,
            "pointing_game_rsna": pg_rsna,
            "pointing_game_vindr": pg_vindr,
        }

    del model
    torch.cuda.empty_cache()
    return {
        "family": family,
        "seed": seed,
        "checkpoint_sha256": lock["checkpoint_sha256"],
        "temperature": temp,
        "threshold": th,
        "n_params": lock["n_params"],
        "best_epoch": lock["best_epoch"],
        "bn_stability_ratio": lock["bn_stability_ratio"],
        "subgroups": subgroups,
        "occlusion": occ_results,
        "stress": stress_results,
        "gradcam": gradcam_results,
        "test_logits": logits,
        "test_probs": probs,
    }


def _plot_roc_and_cal(best_res: dict[str, Any], test_df: pd.DataFrame, out_path: Path) -> None:
    y = test_df["label"].to_numpy(dtype=np.int64)
    p = best_res["test_probs"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)

    ax = axes[0]
    curves = [
        ("Pooled (n=6,580)", np.ones(len(y), dtype=bool), "#1f77b4"),
        ("Children (n=3,347)", (test_df["age_group"] == "Child").to_numpy(), "#2ca02c"),
        ("Adults (n=3,232)", (test_df["age_group"] == "Adult").to_numpy(), "#d62728"),
        ("RSNA AP", ((test_df["source"] == "RSNA") & (test_df["view_position"] == "AP")).to_numpy(), "#ff7f0e"),
        ("RSNA PA", ((test_df["source"] == "RSNA") & (test_df["view_position"] == "PA")).to_numpy(), "#9467bd"),
        ("Dhaka", (test_df["source"] == "Dhaka").to_numpy(), "#8c564b"),
        ("HWCMC", (test_df["source"] == "HWCMC").to_numpy(), "#17becf"),
    ]
    for label, m, col in curves:
        if m.any() and len(np.unique(y[m])) == 2:
            fpr, tpr, _ = roc_curve(y[m], p[m])
            auc_v = binary_metrics(y[m], p[m])["auroc"]
            ax.plot(fpr, tpr, lw=1.8, color=col, label=f"{label}: AUC={auc_v:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"ROC Curves — CXRNet-V10 Official Single Model (seed={best_res['seed']})")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    bins = np.linspace(0.0, 1.0, 11)
    confs, accs = [], []
    for i in range(10):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])
        if m.any():
            confs.append(float(p[m].mean()))
            accs.append(float(y[m].mean()))
    ax2.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax2.plot(confs, accs, "o-", color="#1f77b4", lw=2, label=f"CXRNet-V10 (ECE={best_res['subgroups']['pooled']['ece']:.4f})")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Empirical Pneumonia Fraction")
    ax2.set_title("Reliability Diagram (Temperature-Scaled on Validation)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_v10_vs_v9_subgroups(
    best_v10: dict[str, Any], loho_v10: dict[str, Any], v9_best: dict[str, Any], v9_loho: dict[str, Any], out_path: Path
) -> None:
    s10 = best_v10["subgroups"]
    s9 = v9_best["subgroups"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), dpi=150)

    names = ["Pooled", "Children", "Adults", "Guangzhou", "Dhaka", "HWCMC", "VinDr", "RSNA AP", "RSNA PA", "<1y", "65+y", "LOHO HWCMC"]
    v10_vals = [
        s10["pooled"]["auroc"],
        s10["age_groups"]["Child"]["auroc"],
        s10["age_groups"]["Adult"]["auroc"],
        s10["per_hospital"]["Guangzhou"]["auroc"],
        s10["per_hospital"]["Dhaka"]["auroc"],
        s10["per_hospital"]["HWCMC"]["auroc"],
        s10["per_hospital"]["VinDr"]["auroc"],
        s10["rsna_views"]["RSNA_AP"]["auroc"],
        s10["rsna_views"]["RSNA_PA"]["auroc"],
        s10["age_bins"]["<1y"]["auroc"],
        s10["age_bins"]["65+y"]["auroc"],
        loho_v10["subgroups"]["per_hospital"]["HWCMC"]["auroc"],
    ]
    v9_vals = [
        s9["pooled"]["auroc"],
        s9["age_groups"]["Child"]["auroc"],
        s9["age_groups"]["Adult"]["auroc"],
        s9["per_hospital"]["Guangzhou"]["auroc"],
        s9["per_hospital"]["Dhaka"]["auroc"],
        s9["per_hospital"]["HWCMC"]["auroc"],
        s9["per_hospital"]["VinDr"]["auroc"],
        s9["rsna_views"]["RSNA_AP"]["auroc"],
        s9["rsna_views"]["RSNA_PA"]["auroc"],
        s9["age_bins"]["<1y"]["auroc"],
        s9["age_bins"]["65+y"]["auroc"],
        v9_loho["subgroups"]["per_hospital"]["HWCMC"]["auroc"],
    ]

    ax = axes[0]
    y_pos = np.arange(len(names))
    h = 0.38
    ax.barh(y_pos - h / 2, v10_vals, h, label="CXRNet-V10 (14x14+CBAM+FullReg)", color="#1f77b4")
    ax.barh(y_pos + h / 2, v9_vals, h, label="CXRNet-V9 (frozen baseline)", color="#ff7f0e")
    ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0.65, 1.03)
    ax.invert_yaxis()
    ax.set_xlabel("AUROC")
    ax.set_title("AUROC Comparison: CXRNet-V10 vs CXRNet-V9")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    ax2 = axes[1]
    for idx, (lbl, m) in enumerate([("Child", s10["age_groups"]["Child"]), ("Adult", s10["age_groups"]["Adult"])]):
        pass
    cm_c = s10["age_groups"]["Child"]
    cm_a = s10["age_groups"]["Adult"]
    txt = (
        f"Official Single Model: CXRNet-V10 (seed={best_v10['seed']})\n"
        f"Params: {best_v10['n_params']:,} | th={best_v10['threshold']:.3f} | T={best_v10['temperature']:.3f}\n\n"
        f"Pooled (6,580):  AUC={s10['pooled']['auroc']:.4f} | BA={s10['pooled']['balanced_accuracy']*100:.2f}% | ECE={s10['pooled']['ece']:.4f}\n"
        f"Children (3,347): AUC={cm_c['auroc']:.4f} | BA={cm_c['balanced_accuracy']*100:.2f}% (Se={cm_c['sensitivity']*100:.1f}%, Sp={cm_c['specificity']*100:.1f}%)\n"
        f"Adults (3,232):   AUC={cm_a['auroc']:.4f} | BA={cm_a['balanced_accuracy']*100:.2f}% (Se={cm_a['sensitivity']*100:.1f}%, Sp={cm_a['specificity']*100:.1f}%)\n"
        f"65+y (423):       AUC={s10['age_bins']['65+y']['auroc']:.4f} | BA={s10['age_bins']['65+y']['balanced_accuracy']*100:.2f}%\n"
        f"Dhaka <1y (225):  AUC={s10['dhaka_lt1y']['auroc']:.4f} | Sp={s10['dhaka_lt1y']['specificity']*100:.1f}%\n\n"
        f"Pointing Game:   {best_v10['gradcam']['pointing_game_all']['pointing_game_hit_pct']:.2f}% (V9: {v9_best['gradcam']['pointing_game_all']['pointing_game_hit_pct']:.2f}%)\n"
        f"Grad-CAM Border: {best_v10['gradcam']['border_energy_pct']:.2f}% (Pneu: {best_v10['gradcam']['border_energy_pneu_pct']:.2f}%, V9: {v9_best['gradcam']['border_energy_pct']:.2f}%)\n"
        f"Noise 0.02 Flip: {best_v10['stress']['noise_002']['flip_rate']*100:.2f}% (V9: {v9_best['stress']['noise_002']['flip_rate']*100:.2f}%)\n"
        f"Black 8% dSp:    {best_v10['stress']['border_black_8pct']['delta_specificity']*100:+.2f} pts (V9: {v9_best['stress']['border_black_8pct']['delta_specificity']*100:+.2f} pts)\n"
        f"LOHO Unseen HW:  AUC={loho_v10['subgroups']['per_hospital']['HWCMC']['auroc']:.4f} (V9: {v9_loho['subgroups']['per_hospital']['HWCMC']['auroc']:.4f})"
    )
    ax2.axis("off")
    ax2.text(0.03, 0.95, txt, va="top", family="monospace", fontsize=9.5, bbox=dict(boxstyle="round", facecolor="#f4f6f9", edgecolor="#cbd5e1"))
    ax2.set_title("CXRNet-V10 Key Metrics vs V9")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_robustness_and_occlusion(best_v10: dict[str, Any], v9_best: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=150)

    ax = axes[0]
    keys = ["bright_plus_005", "bright_minus_005", "bright_plus_010", "gamma_080", "gamma_125", "contrast_120", "noise_002", "border_black_8pct", "border_black_15pct"]
    f10 = [best_v10["stress"][k]["flip_rate"] * 100.0 for k in keys]
    f9 = [v9_best["stress"][k]["flip_rate"] * 100.0 for k in keys]
    y_p = np.arange(len(keys))
    h = 0.38
    ax.barh(y_p - h / 2, f10, h, label="CXRNet-V10", color="#1f77b4")
    ax.barh(y_p + h / 2, f9, h, label="CXRNet-V9", color="#ff7f0e")
    ax.set_yticks(y_p); ax.set_yticklabels(keys, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Decision Flip Rate (%) on Test (Lower is Better)")
    ax.set_title("Stress Robustness: V10 vs V9")
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    ax2 = axes[1]
    labels_occ = ["Clean", "Border Masked 10%", "Center Masked 60%"]
    a10 = [
        best_v10["subgroups"]["pooled"]["auroc"],
        best_v10["occlusion"]["border_mask_10pct"]["auroc"],
        best_v10["occlusion"]["center_mask_60pct"]["auroc"],
    ]
    a9 = [
        v9_best["subgroups"]["pooled"]["auroc"],
        v9_best["occlusion"]["border_mask_10pct"]["auroc"],
        v9_best["occlusion"]["center_mask_60pct"]["auroc"],
    ]
    x = np.arange(3); w = 0.35
    ax2.bar(x - w / 2, a10, w, label="CXRNet-V10", color="#1f77b4")
    ax2.bar(x + w / 2, a9, w, label="CXRNet-V9", color="#ff7f0e")
    ax2.set_xticks(x); ax2.set_xticklabels(labels_occ, fontsize=9)
    ax2.set_ylim(0.45, 1.03)
    ax2.set_ylabel("AUROC")
    ax2.set_title("Occlusion Grounding Test: V10 vs V9")
    ax2.legend(fontsize=8.5)
    for i in range(3):
        ax2.text(x[i] - w/2, a10[i] + 0.01, f"{a10[i]:.3f}", ha="center", fontsize=8)
        ax2.text(x[i] + w/2, a9[i] + 0.01, f"{a9[i]:.3f}", ha="center", fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_gradcam_gallery(
    family: str, seed: int, test_df: pd.DataFrame, test_probs: np.ndarray, threshold: float, bank: np.ndarray, device: torch.device, out_path: Path
) -> None:
    model, ckpt, _ = _load_locked_model(family, seed, device)
    cfg = ckpt["config"]
    stats = ckpt["normalization"]
    y = test_df["label"].to_numpy(dtype=np.int64)
    pred = (test_probs >= threshold).astype(np.int64)

    selections = [
        ("Child TP (RSNA Box)", (test_df["age_group"] == "Child") & (test_df["has_pneu_boxes"]) & (y == 1) & (pred == 1)),
        ("Adult TP (RSNA PA Box)", (test_df["age_group"] == "Adult") & (test_df["view_position"] == "PA") & (test_df["has_pneu_boxes"]) & (y == 1) & (pred == 1)),
        ("Adult TP (RSNA AP Box)", (test_df["age_group"] == "Adult") & (test_df["view_position"] == "AP") & (test_df["has_pneu_boxes"]) & (y == 1) & (pred == 1)),
        ("Child TP (HWCMC/DH)", (test_df["source"].isin(["HWCMC", "Dhaka"])) & (y == 1) & (pred == 1)),
        ("Child TN (<1y DH)", (test_df["source"] == "Dhaka") & (test_df["age_bin"] == "<1y") & (y == 0) & (pred == 0)),
        ("Adult TN (65+y)", (test_df["age_bin"] == "65+y") & (y == 0) & (pred == 0)),
        ("Error FP (Normal->P)", (y == 0) & (pred == 1)),
        ("Error FN (P->Normal)", (y == 1) & (pred == 0)),
    ]
    rng = np.random.default_rng(20261208)
    chosen_idx, titles = [], []
    for title, m in selections:
        cand = np.flatnonzero(np.asarray(m, dtype=bool))
        if len(cand) == 0:
            cand = np.flatnonzero(np.asarray(y == 1, dtype=bool))
        picks = rng.choice(cand, size=min(3, len(cand)), replace=False)
        for pi in picks:
            chosen_idx.append(int(pi))
            titles.append(title)

    te_rows = test_df["row_v9"].to_numpy(dtype=np.int64)[chosen_idx]
    cams = _compute_cams_for_rows(model, te_rows, bank, cfg["preproc_mode"], stats, device, batch_size=8)

    fig, axes = plt.subplots(4, 6, figsize=(20, 13.5), dpi=140)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k >= len(chosen_idx):
            continue
        i = chosen_idx[k]
        rec = test_df.iloc[i]
        ax.imshow(bank[int(rec["row_v9"])], cmap="gray", vmin=0, vmax=255)
        ax.imshow(cams[k], cmap="jet", alpha=0.38, vmin=0.0, vmax=1.0)
        if bool(rec["has_pneu_boxes"]):
            for bx0, by0, bx1, by1 in _map_boxes(
                str(rec["pneu_boxes_json"]), int(rec["trim_x0"]), int(rec["trim_y0"]), int(rec["trim_x1"]), int(rec["trim_y1"]), out_size=IMG_SIZE
            ):
                ax.add_patch(patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, lw=1.4, edgecolor="#00ff66", facecolor="none", ls="--"))
        lbl_str = "P" if int(rec["label"]) == 1 else "N"
        ax.set_title(
            f"{titles[k]}\n{rec['source']} {rec['age_bin']} | y={lbl_str} p={test_probs[i]:.2f}",
            fontsize=7.8,
        )
    fig.suptitle(
        f"CXR V10 Internal Grad-CAM Audit (14x14 CBAM, seed={seed}; Dashed Green = GT Radiologist Boxes)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    device = configure_determinism(ABLATION_SEED)
    df = pd.read_csv(V9_MANIFESTS_DIR / "cohort_v9.csv", low_memory=False)
    bank = np.load(V9_MANIFESTS_DIR / "bank_full_224.npy", mmap_mode="r")
    test_df = df[df["partition"] == "test"].copy().reset_index(drop=True)

    fam_summary = read_json(MODELS_DIR / "cxrnet_v10" / "family_summary.json")
    best_seed = int(fam_summary["best_single_seed"])

    cxr_runs: dict[str, Any] = {}
    for seed in SEEDS:
        cxr_runs[str(seed)] = _eval_one_locked(
            "cxrnet_v10", seed, test_df, bank, device, run_full_cam_and_stress=True
        )
    loho_res = _eval_one_locked(
        "loho_no_hwcmc", ABLATION_SEED, test_df, bank, device, run_full_cam_and_stress=False
    )
    best_res = cxr_runs[str(best_seed)]

    def _ms(getter) -> dict[str, float]:
        vals = [float(getter(cxr_runs[str(s)])) for s in SEEDS]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "min": float(np.min(vals)), "max": float(np.max(vals))}

    seed_agg = {
        "pooled_auc": _ms(lambda r: r["subgroups"]["pooled"]["auroc"]),
        "pooled_ba": _ms(lambda r: r["subgroups"]["pooled"]["balanced_accuracy"]),
        "child_auc": _ms(lambda r: r["subgroups"]["age_groups"]["Child"]["auroc"]),
        "child_ba": _ms(lambda r: r["subgroups"]["age_groups"]["Child"]["balanced_accuracy"]),
        "adult_auc": _ms(lambda r: r["subgroups"]["age_groups"]["Adult"]["auroc"]),
        "adult_ba": _ms(lambda r: r["subgroups"]["age_groups"]["Adult"]["balanced_accuracy"]),
        "rsna_ap_auc": _ms(lambda r: r["subgroups"]["rsna_views"]["RSNA_AP"]["auroc"]),
        "rsna_pa_auc": _ms(lambda r: r["subgroups"]["rsna_views"]["RSNA_PA"]["auroc"]),
        "age_65_ba": _ms(lambda r: r["subgroups"]["age_bins"]["65+y"]["balanced_accuracy"]),
        "min_hosp_auc": _ms(lambda r: min(v["auroc"] for v in r["subgroups"]["per_hospital"].values())),
        "ece": _ms(lambda r: r["subgroups"]["pooled"]["ece"]),
        "center_mask_60_auc": _ms(lambda r: r["occlusion"]["center_mask_60pct"]["auroc"]),
        "border_mask_10_delta": _ms(lambda r: r["occlusion"]["border_mask_10pct"]["delta_auroc"]),
        "gradcam_border_pct": _ms(lambda r: r["gradcam"]["border_energy_pct"]),
        "gradcam_border_pneu_pct": _ms(lambda r: r["gradcam"]["border_energy_pneu_pct"]),
        "pointing_game_pct": _ms(lambda r: r["gradcam"]["pointing_game_all"]["pointing_game_hit_pct"]),
        "flip_bright005": _ms(lambda r: max(r["stress"]["bright_plus_005"]["flip_rate"], r["stress"]["bright_minus_005"]["flip_rate"])),
        "flip_bright010": _ms(lambda r: max(r["stress"]["bright_plus_010"]["flip_rate"], r["stress"]["bright_minus_010"]["flip_rate"])),
        "flip_noise002": _ms(lambda r: r["stress"]["noise_002"]["flip_rate"]),
        "black8_dsp": _ms(lambda r: r["stress"]["border_black_8pct"]["delta_specificity"]),
    }

    v9_ev = read_json(V9_EVAL_JSON)
    v9_best = v9_ev["cxrnet_v9_seeds"][str(v9_ev["best_single_seed"])]
    v9_loho = v9_ev["loho_no_hwcmc"]

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    _plot_roc_and_cal(best_res, test_df, EVAL_DIR / "roc_and_calibration_v10.png")
    _plot_v10_vs_v9_subgroups(best_res, loho_res, v9_best, v9_loho, EVAL_DIR / "v10_vs_v9_subgroups.png")
    _plot_robustness_and_occlusion(best_res, v9_best, EVAL_DIR / "robustness_and_occlusion_v10.png")
    _render_gradcam_gallery(
        "cxrnet_v10",
        best_seed,
        test_df,
        best_res["test_probs"],
        best_res["threshold"],
        bank,
        device,
        GALLERIES_DIR / "gradcam_gallery_v10.png",
    )

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("test_logits", "test_probs")}

    out_payload = {
        "best_single_seed": best_seed,
        "test_count": int(len(test_df)),
        "cxrnet_v10_3seed_summary": seed_agg,
        "cxrnet_v10_seeds": {k: _strip(v) for k, v in cxr_runs.items()},
        "loho_no_hwcmc": _strip(loho_res),
        "frozen_v9_comparison": {
            "v9_best_single_seed": v9_ev["best_single_seed"],
            "v9_3seed_summary": v9_ev["cxrnet_v9_3seed_summary"],
            "v9_loho_hwcmc_auc": v9_loho["subgroups"]["per_hospital"]["HWCMC"]["auroc"],
            "v9_loho_hwcmc_ba": v9_loho["subgroups"]["per_hospital"]["HWCMC"]["balanced_accuracy"],
        },
    }
    atomic_json(EVAL_DIR / "locked_eval_v10.json", out_payload)

    rows_csv = []
    for label, r in [
        (f"CXRNet-V10_Best({best_seed})", best_res),
        (f"CXRNet-V9_Best({v9_ev['best_single_seed']})", v9_best),
        ("LOHO_V10_no_HWCMC", loho_res),
        ("LOHO_V9_no_HWCMC", v9_loho),
    ]:
        sg = r["subgroups"]
        st = r.get("stress") or {}
        gc = r.get("gradcam") or {}
        rows_csv.append({
            "model": label,
            "n_params": r["n_params"],
            "pooled_auc": round(sg["pooled"]["auroc"] or 0, 4),
            "pooled_ba": round((sg["pooled"]["balanced_accuracy"] or 0) * 100, 2),
            "child_auc": round(sg["age_groups"]["Child"]["auroc"] or 0, 4),
            "child_ba": round((sg["age_groups"]["Child"]["balanced_accuracy"] or 0) * 100, 2),
            "adult_auc": round(sg["age_groups"]["Adult"]["auroc"] or 0, 4),
            "adult_ba": round((sg["age_groups"]["Adult"]["balanced_accuracy"] or 0) * 100, 2),
            "dhaka_auc": round(sg["per_hospital"]["Dhaka"]["auroc"] or 0, 4),
            "hwcmc_auc": round(sg["per_hospital"]["HWCMC"]["auroc"] or 0, 4),
            "vindr_auc": round(sg["per_hospital"]["VinDr"]["auroc"] or 0, 4),
            "rsna_ap_auc": round(sg["rsna_views"]["RSNA_AP"]["auroc"] or 0, 4),
            "rsna_pa_auc": round(sg["rsna_views"]["RSNA_PA"]["auroc"] or 0, 4),
            "age_65_ba": round((sg["age_bins"]["65+y"]["balanced_accuracy"] or 0) * 100, 2),
            "ece": round(sg["pooled"]["ece"] or 0, 4),
            "noise_002_flip_pct": round(st["noise_002"]["flip_rate"] * 100, 2) if "noise_002" in st else "",
            "black8_dsp": round(st["border_black_8pct"]["delta_specificity"] * 100, 2) if "border_black_8pct" in st else "",
            "center60_auc": round(r["occlusion"]["center_mask_60pct"]["auroc"] or 0, 4),
            "cam_border_pct": round(gc.get("border_energy_pct", float("nan")), 2) if gc else "",
            "pointing_pct": round(gc["pointing_game_all"]["pointing_game_hit_pct"], 2) if gc else "",
        })
    with (EVAL_DIR / "v10_vs_v9_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    print("V10 evaluation & V9 comparison saved successfully.", flush=True)


if __name__ == "__main__":
    main()
