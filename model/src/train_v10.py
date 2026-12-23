"""Train 3-seed CXRNet-V10 + LOHO_no_HWCMC unseen-hospital control on V9 binary bank."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ABLATION_SEED,
    MODELS_DIR,
    SEEDS,
    V9_MANIFESTS_DIR,
    atomic_json,
    atomic_torch_save,
    read_json,
    sha256_file,
)
from trainer import TrainConfigV10, train_v10_model


def save_locked_seed(
    out_root: Path, family: str, seed: int, res: dict[str, Any]
) -> dict[str, Any]:
    sdir = out_root / family / f"seed_{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = sdir / "checkpoint.pth"
    payload = {
        "model_state_dict": res["state_dict"],
        "config": res["config"],
        "normalization": res["normalization"],
        "temperature": res["temperature"],
        "threshold": res["threshold"],
        "n_params": res["n_params"],
        "initial_digest": res["initial_digest"],
        "trained_digest": res["trained_digest"],
        "best_epoch": res["best_epoch"],
        "bn_stability_ratio": res["bn_stability_ratio"],
    }
    atomic_torch_save(ckpt_path, payload)
    best_val_hist = res["history"][res["best_epoch"] - 1]["val"]
    lock = {
        "family": family,
        "seed": seed,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "n_params": res["n_params"],
        "initial_digest": res["initial_digest"],
        "trained_digest": res["trained_digest"],
        "config": res["config"],
        "normalization": res["normalization"],
        "temperature": res["temperature"],
        "threshold": res["threshold"],
        "best_epoch": res["best_epoch"],
        "epochs_run": res["epochs_run"],
        "bn_stability_ratio": res["bn_stability_ratio"],
        "val_sel_score": float(best_val_hist["sel_score"]),
        "val_mean_6slice_auc": float(best_val_hist["mean_6slice_auc"]),
        "val_min_6slice_auc": float(best_val_hist["min_6slice_auc"]),
        "val_metrics_cal": res["val_metrics_cal"],
        "training_seconds": res["training_seconds"],
        "peak_allocated_mib": res["peak_allocated_mib"],
        "history": res["history"],
    }
    atomic_json(sdir / "lock.json", lock)
    return lock


def main() -> None:
    df = pd.read_csv(V9_MANIFESTS_DIR / "cohort_v9.csv", low_memory=False)
    bank = np.load(V9_MANIFESTS_DIR / "bank_full_224.npy", mmap_mode="r")
    tr = df[df["partition"] == "train"].copy().reset_index(drop=True)
    va = df[df["partition"] == "validation"].copy().reset_index(drop=True)

    # 1. Official 3-seed CXRNet-V10-Base
    seed_locks: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        lock_file = MODELS_DIR / "cxrnet_v10" / f"seed_{seed}" / "lock.json"
        if lock_file.exists():
            print(f"[V10] Reusing completed cxrnet_v10 seed {seed}", flush=True)
            seed_locks[seed] = read_json(lock_file)
            continue
        print(f"\n=== [V10] Training cxrnet_v10 seed={seed} ===", flush=True)
        cfg = TrainConfigV10(seed=seed, max_epochs=42, min_epochs=22, patience=6)
        resume_p = MODELS_DIR / "cxrnet_v10" / f"seed_{seed}" / "resume.pth"
        res = train_v10_model(tr, va, bank, cfg, resume_path=resume_p, verbose=True)
        seed_locks[seed] = save_locked_seed(MODELS_DIR, "cxrnet_v10", seed, res)

    best_seed = max(SEEDS, key=lambda s: seed_locks[s]["val_sel_score"])
    atomic_json(
        MODELS_DIR / "cxrnet_v10" / "family_summary.json",
        {
            "seeds": list(SEEDS),
            "best_single_seed": int(best_seed),
            "seed_val_sel_scores": {str(s): seed_locks[s]["val_sel_score"] for s in SEEDS},
        },
    )
    print(f">>> Official V10 best single seed (validation): {best_seed}", flush=True)

    # 2. LOHO Unseen-Hospital Control (exclude ALL HWCMC from train & validation)
    loho_lock = MODELS_DIR / "loho_no_hwcmc" / f"seed_{ABLATION_SEED}" / "lock.json"
    if not loho_lock.exists():
        print(f"\n=== [V10 LOHO] Training loho_no_hwcmc seed={ABLATION_SEED} ===", flush=True)
        tr_nohw = tr[tr["source"] != "HWCMC"].copy().reset_index(drop=True)
        va_nohw = va[va["source"] != "HWCMC"].copy().reset_index(drop=True)
        cfg_loho = TrainConfigV10(
            exclude_source="HWCMC",
            max_epochs=32,
            min_epochs=16,
            patience=5,
            seed=ABLATION_SEED,
        )
        res_loho = train_v10_model(
            tr_nohw,
            va_nohw,
            bank,
            cfg_loho,
            resume_path=MODELS_DIR / "loho_no_hwcmc" / f"seed_{ABLATION_SEED}" / "resume.pth",
            verbose=True,
        )
        save_locked_seed(MODELS_DIR, "loho_no_hwcmc", ABLATION_SEED, res_loho)


if __name__ == "__main__":
    main()
