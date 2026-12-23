"""Standalone strict binary inference CLI (Normal vs Pneumonia ONLY, zero localization)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

MODEL_DIR = Path(__file__).resolve().parent
SRC_DIR = MODEL_DIR / "src"
DEFAULT_CKPT = MODEL_DIR / "checkpoint.pth"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import IMG_SIZE  # noqa: E402
from decoders import decode_any_radiograph, resize_unit_antialiased, trim_constant_borders  # noqa: E402
from models import build_model_v10  # noqa: E402
from preprocessing import normalize_unit_tensor  # noqa: E402


@torch.inference_mode()
def predict_single_image(
    image_path: str | Path, checkpoint_path: str | Path = DEFAULT_CKPT
) -> dict[str, object]:
    ckpt_p = Path(checkpoint_path)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    stats = ckpt["normalization"]
    temp = float(ckpt["temperature"])
    th = float(ckpt["threshold"])
    seed = int(cfg.get("seed", 20261207))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_v10(
        head_dropout=float(cfg.get("head_dropout", 0.35)),
        spatial_dropout=float(cfg.get("spatial_dropout", 0.10)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    arr = decode_any_radiograph(image_path)
    trimmed, *_ = trim_constant_borders(arr)
    u8 = np.round(resize_unit_antialiased(trimmed, IMG_SIZE) * 255.0).clip(0, 255).astype(np.uint8)
    xu = torch.from_numpy(u8).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 255.0
    xn = normalize_unit_tensor(xu, cfg["preproc_mode"], stats)

    logit = float(model(xn).item())
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit / temp, -40.0, 40.0))))
    pred_label = "Pneumonia" if prob >= th else "Normal"
    return {
        "image": str(image_path),
        "model_seed": seed,
        "prediction": pred_label,
        "label_id": 1 if pred_label == "Pneumonia" else 0,
        "probability_pneumonia": round(prob, 4),
        "threshold": round(th, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CXRNet-V10 standalone binary classifier (Normal vs Pneumonia).")
    ap.add_argument("--image", required=True, help="Path to PNG, JPEG, or single-frame DICOM CXR.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT), help="Optional path to model checkpoint.pth.")
    ap.add_argument("--json", action="store_true", help="Output result as JSON.")
    args = ap.parse_args()

    out = predict_single_image(args.image, checkpoint_path=args.checkpoint)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Prediction: {out['prediction']} (Probability: {out['probability_pneumonia']*100:.1f}%, Threshold: {out['threshold']:.3f})")


if __name__ == "__main__":
    main()
